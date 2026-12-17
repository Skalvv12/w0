"""Independent minimal local verifier for W0 via stock OGBench 1.2.2 + remote action API.

Auditability guarantees:
  - Client-side -oraclerep- goal masking: zeros robot proprioception ([0:19]) and
    non-oraclerep entity channels (cube orientations [3:9]; button pos/vel [2:4])
    BEFORE JSON serialization so external verifiers can inspect every byte sent over HTTPS.
  - Checkpoint provenance checks: verifies X-W0-Checkpoint-Id and X-W0-Checkpoint-Sha
    response headers (and matching JSON fields) on every /v1/reset and /v1/act call.
  - Explicit checkpoint pinning: supports --checkpoint / --pin-checkpoint (e.g., pinning
    w0-8cube across zero-shot N = 2, 4, 12, 16 cube environments) and fails closed on mismatch.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

ENV_SPECS: Dict[str, Dict[str, Any]] = {
    "cube-double-play-v0": {
        "model": "8cube",
        "checkpoint": "w0-8cube",
        "cap": 500,
        "is_puzzle": False,
        "n_cubes": 2,
        "stock_ogbench": True,
    },
    "cube-quadruple-play-v0": {
        "model": "4cube",
        "checkpoint": "w0-4cube",
        "cap": 1000,
        "is_puzzle": False,
        "n_cubes": 4,
        "stock_ogbench": True,
    },
    "cube-octuple-play-v0": {
        "model": "8cube",
        "checkpoint": "w0-8cube",
        "cap": 1500,
        "is_puzzle": False,
        "n_cubes": 8,
        "stock_ogbench": True,
    },
    "cube-duodecuple-play-v0": {
        "model": "8cube",
        "checkpoint": "w0-8cube",
        "cap": 2500,
        "is_puzzle": False,
        "n_cubes": 12,
        "stock_ogbench": False,
    },
    "cube-hexadecuple-play-v0": {
        "model": "8cube",
        "checkpoint": "w0-8cube",
        "cap": 3000,
        "is_puzzle": False,
        "n_cubes": 16,
        "stock_ogbench": False,
    },
    "puzzle-4x6-play-v0": {
        "model": "puzzle4x6",
        "checkpoint": "w0-puzzle4x6",
        "cap": 1000,
        "is_puzzle": True,
        "n_cubes": 0,
        "stock_ogbench": True,
    },
}

MODELS: Dict[str, str] = {k: str(v["model"]) for k, v in ENV_SPECS.items()}
CAPS: Dict[str, int] = {k: int(v["cap"]) for k, v in ENV_SPECS.items()}

CHECKPOINT_ALIASES: Dict[str, Tuple[str, str]] = {
    "4cube": ("4cube", "w0-4cube"),
    "w0-4cube": ("4cube", "w0-4cube"),
    "8cube": ("8cube", "w0-8cube"),
    "w0-8cube": ("8cube", "w0-8cube"),
    "puzzle4x6": ("puzzle4x6", "w0-puzzle4x6"),
    "w0-puzzle4x6": ("puzzle4x6", "w0-puzzle4x6"),
}

_EXTENDED_CUBE_COLORS = np.array(
    [
        [0.80, 0.20, 0.20, 1.0],
        [0.20, 0.40, 0.85, 1.0],
        [0.95, 0.55, 0.15, 1.0],
        [0.20, 0.72, 0.30, 1.0],
        [0.60, 0.25, 0.78, 1.0],
        [0.92, 0.82, 0.15, 1.0],
        [0.85, 0.25, 0.65, 1.0],
        [0.52, 0.55, 0.58, 1.0],
        [0.10, 0.78, 0.85, 1.0],
        [0.12, 0.52, 0.52, 1.0],
        [0.95, 0.45, 0.45, 1.0],
        [0.78, 0.64, 0.12, 1.0],
        [0.32, 0.28, 0.75, 1.0],
        [0.58, 0.86, 0.20, 1.0],
        [0.72, 0.38, 0.22, 1.0],
        [0.32, 0.42, 0.55, 1.0],
    ],
    dtype=np.float64,
)
_EXTENDED_SUCCESS_COLORS = np.clip(_EXTENDED_CUBE_COLORS * 0.55 + 0.45, 0.0, 1.0)
_EXTENDED_SUCCESS_COLORS[:, 3] = 1.0


def mask_goal_oraclerep(goal: Any, *, is_puzzle: bool) -> List[float]:
    """Keep strictly OGBench -oraclerep- goal channels before HTTPS transmission.

    Zeros robot proprioception ([0:19]) and unactuated entity channels:
      - Cube envs (19 + 9*N): keeps only target XYZ ([0:3]) per cube; zeros orientation/yaw ([3:9]).
      - Puzzle 4x6 (19 + 4*24): keeps only binary target light one-hot ([0:2]) per button; zeros pos/vel ([2:4]).
    """
    vals = [float(x) for x in goal]
    n = len(vals)
    proprio_dim = 19
    entity_dim = 4 if is_puzzle else 9
    keep_dim = 2 if is_puzzle else 3
    if n <= proprio_dim or (n - proprio_dim) % entity_dim != 0:
        raise ValueError(f"Unexpected goal length {n} for is_puzzle={is_puzzle}.")
    masked = [0.0] * n
    n_ent = (n - proprio_dim) // entity_dim
    for i in range(n_ent):
        s = proprio_dim + i * entity_dim
        for j in range(keep_dim):
            masked[s + j] = vals[s + j]
    return masked


def resolve_checkpoint_pin(env_name: str, raw_checkpoint: Optional[str]) -> Tuple[str, str]:
    """Resolve `(model_id, canonical_checkpoint_id)` and validate env/checkpoint compatibility."""
    if env_name not in ENV_SPECS:
        raise ValueError(f"Unsupported environment: {env_name}")
    spec = ENV_SPECS[env_name]
    if raw_checkpoint is None or not str(raw_checkpoint).strip():
        return str(spec["model"]), str(spec["checkpoint"])
    key = str(raw_checkpoint).strip()
    if key not in CHECKPOINT_ALIASES:
        valid = ", ".join(sorted(CHECKPOINT_ALIASES))
        raise ValueError(f"Invalid checkpoint {key!r}. Valid choices: {valid}.")
    model_id, ckpt_id = CHECKPOINT_ALIASES[key]
    if bool(spec["is_puzzle"]):
        if model_id != "puzzle4x6":
            raise ValueError(f"Checkpoint {ckpt_id!r} cannot be pinned on puzzle environment {env_name!r}.")
    else:
        n_cubes = int(spec["n_cubes"])
        if model_id == "puzzle4x6":
            raise ValueError(f"Checkpoint {ckpt_id!r} cannot be pinned on cube environment {env_name!r}.")
        if model_id == "4cube" and n_cubes != 4:
            raise ValueError(
                f"Checkpoint {ckpt_id!r} only supports N=4 cubes; pin 'w0-8cube' for zero-shot N={n_cubes}."
            )
    return model_id, ckpt_id


def _assign_far_derangement(init_xyzs: np.ndarray, goal_xyzs: np.ndarray, min_disp: float = 0.08) -> np.ndarray:
    n = len(init_xyzs)
    best_g = goal_xyzs[::-1].copy()
    for shift in range(n):
        cand = np.roll(goal_xyzs, shift, axis=0)
        if float(np.linalg.norm(init_xyzs - cand, axis=1).min()) >= min_disp:
            return cand.copy()
    g = best_g.copy()
    for _ in range(8):
        changed = False
        for i in range(n):
            if float(np.linalg.norm(init_xyzs[i] - g[i])) < min_disp:
                for j in range(n):
                    if (
                        i != j
                        and float(np.linalg.norm(init_xyzs[i] - g[j])) >= min_disp
                        and float(np.linalg.norm(init_xyzs[j] - g[i])) >= min_disp
                    ):
                        g[[i, j]] = g[[j, i]]
                        changed = True
                        break
        if not changed:
            break
    return g


def _grid_xy(nx: int, ny: int, x0: float, x1: float, y0: float, y1: float, z: float = 0.02) -> np.ndarray:
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    return np.asarray([[float(x), float(y), float(z)] for x in xs for y in ys], dtype=np.float64)


def _deterministic_scatter(n: int, seed: int, x_bounds: Tuple[float, float], y_bounds: Tuple[float, float], min_dist: float) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    pts: List[np.ndarray] = []
    while len(pts) < n:
        cand = np.array([rng.uniform(*x_bounds), rng.uniform(*y_bounds), 0.02], dtype=np.float64)
        if all(float(np.linalg.norm(cand[:2] - p[:2])) >= float(min_dist) for p in pts):
            pts.append(cand)
    return np.asarray(pts, dtype=np.float64)


def _build_cube12_tasks() -> List[Dict[str, Any]]:
    g_std = _grid_xy(3, 4, 0.335, 0.515, -0.195, 0.195)
    xs_t1 = np.linspace(0.325, 0.525, 4)
    static_8 = np.asarray([[float(x), float(y), 0.02] for x in xs_t1 for y in (-0.085, 0.085)], dtype=np.float64)
    left_4 = np.asarray([[float(x), -0.215, 0.02] for x in xs_t1], dtype=np.float64)
    right_4 = np.asarray([[float(x), 0.215, 0.02] for x in xs_t1], dtype=np.float64)
    t1_init, t1_goal = np.vstack([static_8, left_4]), np.vstack([static_8, right_4])

    t2_init = _deterministic_scatter(12, 1202, (0.320, 0.530), (-0.240, 0.240), 0.068)
    t2_goal = _assign_far_derangement(t2_init, g_std, min_disp=0.095)

    g_tight = _grid_xy(3, 4, 0.355, 0.495, -0.150, 0.150)
    perm_t3 = [((r + 1) % 3) * 4 + ((c + 2) % 4) for r in range(3) for c in range(4)]
    t3_init, t3_goal = g_tight.copy(), g_tight[perm_t3].copy()

    t4_init = _deterministic_scatter(12, 1204, (0.320, 0.530), (-0.240, 0.240), 0.068)
    tower_xy = np.array([[0.345, -0.180], [0.425, 0.000], [0.505, 0.180]], dtype=np.float64)
    flat_xy = np.array(
        [[0.345, 0.000], [0.345, 0.180], [0.425, -0.180], [0.425, 0.180], [0.505, -0.180], [0.505, 0.000]],
        dtype=np.float64,
    )
    t4_raw = np.vstack(
        [
            np.array([[x, y, z] for x, y in tower_xy for z in (0.02, 0.06)], dtype=np.float64),
            np.array([[x, y, 0.02] for x, y in flat_xy], dtype=np.float64),
        ]
    )
    t4_goal = _assign_far_derangement(t4_init, t4_raw, min_disp=0.095)

    st6_xy = np.array([[x, y] for x in (0.355, 0.500) for y in (-0.180, 0.000, 0.180)], dtype=np.float64)
    st6_raw = np.array([[x, y, z] for x, y in st6_xy for z in (0.02, 0.06)], dtype=np.float64)
    t5_init, t5_goal = g_std.copy(), _assign_far_derangement(g_std, st6_raw, min_disp=0.095)

    return [
        {"task_name": "task1_quad_pnp_12c", "init_xyzs": t1_init, "goal_xyzs": t1_goal},
        {"task_name": "task2_full_scramble_12c", "init_xyzs": t2_init, "goal_xyzs": t2_goal},
        {"task_name": "task3_tight_3x4_rearrange_12c", "init_xyzs": t3_init, "goal_xyzs": t3_goal},
        {"task_name": "task4_mixed_stacks_12c", "init_xyzs": t4_init, "goal_xyzs": t4_goal},
        {"task_name": "task5_full_scramble_stacks_12c", "init_xyzs": t5_init, "goal_xyzs": t5_goal},
    ]


def _build_cube16_tasks() -> List[Dict[str, Any]]:
    g_std = _grid_xy(4, 4, 0.320, 0.530, -0.195, 0.195)
    xs_t1 = np.linspace(0.320, 0.530, 4)
    static_12 = np.asarray([[float(x), float(y), 0.02] for x in xs_t1 for y in (-0.125, 0.0, 0.125)], dtype=np.float64)
    left_4 = np.asarray([[float(x), -0.235, 0.02] for x in xs_t1], dtype=np.float64)
    right_4 = np.asarray([[float(x), 0.235, 0.02] for x in xs_t1], dtype=np.float64)
    t1_init, t1_goal = np.vstack([static_12, left_4]), np.vstack([static_12, right_4])

    t2_init = _deterministic_scatter(16, 1602, (0.315, 0.535), (-0.245, 0.245), 0.062)
    t2_goal = _assign_far_derangement(t2_init, g_std, min_disp=0.08)

    g_tight = _grid_xy(4, 4, 0.330, 0.519, -0.150, 0.150)
    perm_t3 = [((r + 2) % 4) * 4 + ((c + 1) % 4) for r in range(4) for c in range(4)]
    t3_init, t3_goal = g_tight.copy(), g_tight[perm_t3].copy()

    tower_xy_init = np.array([[0.345, -0.195], [0.345, -0.065], [0.505, 0.065], [0.505, 0.195]], dtype=np.float64)
    flat_xy_init = np.array(
        [
            [0.345, 0.065], [0.345, 0.195], [0.425, -0.195], [0.425, -0.065],
            [0.425, 0.065], [0.425, 0.195], [0.505, -0.195], [0.505, -0.065],
        ],
        dtype=np.float64,
    )
    t4_init = np.vstack(
        [
            np.array([[x, y, z] for x, y in tower_xy_init for z in (0.02, 0.06)], dtype=np.float64),
            np.array([[x, y, 0.02] for x, y in flat_xy_init], dtype=np.float64),
        ]
    )
    tower_xy_goal = np.array([[0.505, -0.195], [0.505, -0.065], [0.345, 0.065], [0.345, 0.195]], dtype=np.float64)
    flat_xy_goal = np.array(
        [
            [0.505, 0.065], [0.505, 0.195], [0.425, 0.195], [0.425, 0.065],
            [0.425, -0.065], [0.425, -0.195], [0.345, -0.195], [0.345, -0.065],
        ],
        dtype=np.float64,
    )
    t4_goal = np.vstack(
        [
            np.array([[x, y, z] for x, y in tower_xy_goal for z in (0.02, 0.06)], dtype=np.float64),
            np.array([[x, y, 0.02] for x, y in flat_xy_goal], dtype=np.float64),
        ]
    )

    st8_xy = np.array([[x, y] for x in (0.355, 0.500) for y in (-0.210, -0.070, 0.070, 0.210)], dtype=np.float64)
    st8_raw = np.array([[x, y, z] for x, y in st8_xy for z in (0.02, 0.06)], dtype=np.float64)
    t5_init, t5_goal = g_std.copy(), np.roll(st8_raw, 8, axis=0)

    return [
        {"task_name": "task1_quad_pnp_16c", "init_xyzs": t1_init, "goal_xyzs": t1_goal},
        {"task_name": "task2_full_scramble_16c", "init_xyzs": t2_init, "goal_xyzs": t2_goal},
        {"task_name": "task3_tight_4x4_rearrange_16c", "init_xyzs": t3_init, "goal_xyzs": t3_goal},
        {"task_name": "task4_stacks_amid_16c", "init_xyzs": t4_init, "goal_xyzs": t4_goal},
        {"task_name": "task5_full_scramble_stacks_16c", "init_xyzs": t5_init, "goal_xyzs": t5_goal},
    ]


def make_verification_env(env_name: str, max_steps: Optional[int] = None) -> Any:
    """Create a stock OGBench 1.2.2 environment (or exact CubeEnv subclass for N=12, 16)."""
    if env_name not in ENV_SPECS:
        raise ValueError(f"Unsupported environment: {env_name}")
    spec = ENV_SPECS[env_name]
    if bool(spec["stock_ogbench"]):
        import ogbench

        return ogbench.make_env_and_datasets(env_name, env_only=True)

    import gymnasium as gym
    from ogbench.manipspace.envs.cube_env import CubeEnv
    from ogbench.manipspace.envs.manipspace_env import ManipSpaceEnv

    n_cubes = int(spec["n_cubes"])
    tasks = _build_cube12_tasks() if n_cubes == 12 else _build_cube16_tasks()
    cap = int(max_steps if max_steps is not None else spec["cap"])

    class _ExtendedCubeEnv(CubeEnv):
        def __init__(self) -> None:
            self._env_type = "duodecuple" if n_cubes == 12 else "hexadecuple"
            self._permute_blocks = True
            self._num_cubes = n_cubes
            ManipSpaceEnv.__init__(self, ob_type="states", mode="task")
            self._cube_colors = _EXTENDED_CUBE_COLORS[:n_cubes].copy()
            self._cube_success_colors = _EXTENDED_SUCCESS_COLORS[:n_cubes].copy()
            self._target_task = "cube"
            self._target_block = 0

        def set_tasks(self) -> None:
            self.task_infos = [
                {
                    "task_name": str(t["task_name"]),
                    "init_xyzs": np.asarray(t["init_xyzs"], dtype=np.float64).copy(),
                    "goal_xyzs": np.asarray(t["goal_xyzs"], dtype=np.float64).copy(),
                }
                for t in tasks
            ]
            if self._reward_task_id == 0:
                self._reward_task_id = 1

    return gym.wrappers.TimeLimit(_ExtendedCubeEnv(), max_episode_steps=cap)


def post_with_headers(api_url: str, token: str, path: str, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """POST JSON payload and return `(response_json, lowercased_response_headers)`."""
    hdr = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    req = urllib.request.Request(f"{api_url}{path}", data=json.dumps(payload).encode("utf-8"), headers=hdr)
    with urllib.request.urlopen(req, timeout=45) as r:
        body = json.loads(r.read().decode("utf-8"))
        resp_hdrs = {k.lower(): str(v) for k, v in r.headers.items()}
        return body, resp_hdrs


def post(api_url: str, token: str, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Backward-compatible helper returning only the decoded JSON response body."""
    body, _ = post_with_headers(api_url, token, path, payload)
    return body


def verify_provenance(
    body: Dict[str, Any],
    headers: Dict[str, str],
    *,
    expected_checkpoint_id: str,
    expected_sha: Optional[str] = None,
    seen_sha: Optional[str] = None,
) -> Tuple[str, str]:
    """Verify checkpoint ID and SHA prefix across HTTP response headers and JSON body."""
    hdr_id = (headers.get("x-w0-checkpoint-id") or "").strip()
    hdr_sha = (headers.get("x-w0-checkpoint-sha") or "").strip().lower()
    body_id = str(body.get("checkpoint_id") or "").strip()
    body_sha = str(body.get("checkpoint_sha") or "").strip().lower()

    if not hdr_id or not hdr_sha:
        raise RuntimeError(
            "Server response omitted required X-W0-Checkpoint-Id / X-W0-Checkpoint-Sha provenance headers."
        )
    if body_id and body_id != hdr_id:
        raise RuntimeError(f"Provenance mismatch between header ({hdr_id}) and body ({body_id}).")
    if body_sha and body_sha != hdr_sha:
        raise RuntimeError(f"SHA mismatch between header ({hdr_sha}) and body ({body_sha}).")
    if hdr_id != expected_checkpoint_id:
        raise RuntimeError(
            f"Pinned checkpoint mismatch: expected {expected_checkpoint_id!r}, server returned {hdr_id!r}."
        )
    if expected_sha:
        exp = expected_sha.strip().lower()
        if not hdr_sha.startswith(exp):
            raise RuntimeError(f"Checkpoint SHA mismatch: expected prefix {exp!r}, server returned {hdr_sha!r}.")
    if seen_sha is not None and hdr_sha != seen_sha:
        raise RuntimeError(f"Checkpoint SHA drifted mid-episode: {seen_sha!r} -> {hdr_sha!r}.")
    return hdr_id, hdr_sha


def run_episode(
    *,
    env_name: str,
    task_id: int,
    seed: int,
    api_url: str,
    token: str,
    checkpoint: Optional[str] = None,
    expect_sha: Optional[str] = None,
    max_steps: Optional[int] = None,
    env: Optional[Any] = None,
    post_fn: Callable[[str, str, str, Dict[str, Any]], Tuple[Dict[str, Any], Dict[str, str]]] = post_with_headers,
) -> Dict[str, Any]:
    """Execute one locally-simulated verification episode against the remote action-only API."""
    model_id, pinned_ckpt = resolve_checkpoint_pin(env_name, checkpoint)
    spec = ENV_SPECS[env_name]
    is_puzzle = bool(spec["is_puzzle"])
    step_cap = int(max_steps if max_steps is not None else spec["cap"])
    sid = str(uuid.uuid4())

    owns_env = env is None
    if env is None:
        env = make_verification_env(env_name, max_steps=step_cap)
    try:
        obs, info = env.reset(seed=int(seed), options={"task_id": int(task_id)})
        masked_goal = mask_goal_oraclerep(info["goal"], is_puzzle=is_puzzle)
        step, solved, ended, lats = 0, False, False, []

        rst_body, rst_hdrs = post_fn(
            api_url,
            token,
            "/v1/reset",
            {"session_id": sid, "model": model_id, "checkpoint": pinned_ckpt},
        )
        ckpt_id, ckpt_sha = verify_provenance(
            rst_body,
            rst_hdrs,
            expected_checkpoint_id=pinned_ckpt,
            expected_sha=expect_sha,
        )

        while step < step_cap and not solved and not ended:
            t0 = time.perf_counter()
            res, act_hdrs = post_fn(
                api_url,
                token,
                "/v1/act",
                {
                    "session_id": sid,
                    "model": model_id,
                    "checkpoint": pinned_ckpt,
                    "obs": [float(x) for x in obs],
                    "goal": masked_goal,
                    "step": step,
                },
            )
            ckpt_id, ckpt_sha = verify_provenance(
                res,
                act_hdrs,
                expected_checkpoint_id=pinned_ckpt,
                expected_sha=expect_sha,
                seen_sha=ckpt_sha,
            )
            lats.append(float(res.get("latency_ms", (time.perf_counter() - t0) * 1000.0)))
            for act in res["action_chunk"]:
                clipped_act = [max(-1.0, min(1.0, float(x))) for x in act]
                obs, _, term, trunc, info = env.step(clipped_act)
                step += 1
                if float(info.get("success", 0.0)) > 0.5:
                    solved = True
                    ended = True
                    break
                if term or trunc or step >= step_cap:
                    ended = True
                    break
    finally:
        if owns_env and hasattr(env, "close"):
            env.close()

    return {
        "env": env_name,
        "task_id": int(task_id),
        "seed": int(seed),
        "model": model_id,
        "pinned_checkpoint": pinned_ckpt,
        "checkpoint_id": ckpt_id,
        "checkpoint_sha": ckpt_sha,
        "goal_masking": "client_oraclerep",
        "solved": bool(solved),
        "steps": int(step),
        "mean_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify W0 against unmodified OGBench 1.2.2 locally.")
    ap.add_argument("env_name", nargs="?", default="cube-quadruple-play-v0", choices=list(ENV_SPECS))
    ap.add_argument("task_id", nargs="?", type=int, default=1)
    ap.add_argument("seed", nargs="?", type=int, default=42)
    ap.add_argument("--url", default=os.environ.get("POLICY_API_URL", ""), help="W0 verifier URL (or POLICY_API_URL)")
    ap.add_argument("--token", default=os.environ.get("POLICY_API_KEY", ""), help="Reviewer token (or POLICY_API_KEY)")
    ap.add_argument(
        "--checkpoint",
        "--pin-checkpoint",
        dest="checkpoint",
        default=None,
        help="Explicitly pin a checkpoint (4cube, w0-4cube, 8cube, w0-8cube, puzzle4x6, w0-puzzle4x6).",
    )
    ap.add_argument(
        "--expect-sha",
        default=None,
        help="Optional expected SHA-256 prefix for X-W0-Checkpoint-Sha provenance check.",
    )
    ap.add_argument("--max-steps", type=int, default=None, help="Optional step cap override.")
    args = ap.parse_args()
    api_url = args.url.strip().rstrip("/")
    token = args.token.strip()
    if not api_url or not token:
        raise SystemExit("Provide --url and --token (or set POLICY_API_URL and POLICY_API_KEY).")
    try:
        resolve_checkpoint_pin(args.env_name, args.checkpoint)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    result = run_episode(
        env_name=args.env_name,
        task_id=args.task_id,
        seed=args.seed,
        api_url=api_url,
        token=token,
        checkpoint=args.checkpoint,
        expect_sha=args.expect_sha,
        max_steps=args.max_steps,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
