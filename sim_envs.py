"""Stock OGBench 1.2.2 simulation helpers for the W0 public interactive Space.

100% public client code:
  - Uses strictly unmodified stock `ogbench==1.2.2` physics & `info["success"]`.
  - Zero private model imports, zero weights, zero privileged policy inputs.
  - Supports CPU offscreen rendering (`MUJOCO_GL=osmesa`) plus a lightweight
    `W0_DEMO_MOCK=1` preview simulator for pure-CPU UI verification.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("MUJOCO_GL", "osmesa")
if os.environ.get("MUJOCO_GL") == "osmesa":
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

# Official OGBench tabletop sampling & safe placement bounds (meters)
TABLE_X_MIN, TABLE_X_MAX = 0.300, 0.545
TABLE_Y_MIN, TABLE_Y_MAX = -0.250, 0.250
CUBE_Z_LEVELS = (0.02, 0.06, 0.10)  # 1-high, 2-high, 3-high stacks
ALLOWED_SANDBOX_N = (2, 4, 6, 8, 10, 11, 12)

OFFICIAL_ENVS: Dict[str, Dict[str, Any]] = {
    "cube-quadruple-play-v0": {
        "label": "4-Cube Manipulation",
        "model": "4cube",
        "max_steps": 1000,
        "num_tasks": 5,
        "kind": "cube",
        "num_entities": 4,
    },
    "cube-octuple-play-v0": {
        "label": "8-Cube Manipulation",
        "model": "8cube",
        "max_steps": 1500,
        "num_tasks": 5,
        "kind": "cube",
        "num_entities": 8,
    },
    "puzzle-4x6-play-v0": {
        "label": "4x6 Lights-Out Puzzle",
        "model": "puzzle4x6",
        "max_steps": 1000,
        "num_tasks": 5,
        "kind": "puzzle",
        "num_entities": 24,
    },
}

# Crisp high-contrast palette for up to 12 cubes (matching OGBench RGB tones)
CUBE_HEX_COLORS: List[str] = [
    "#EF4444",  # red
    "#3B82F6",  # blue
    "#F59E0B",  # orange
    "#10B981",  # green
    "#8B5CF6",  # purple
    "#EAB308",  # yellow
    "#EC4899",  # magenta
    "#64748B",  # slate gray
    "#06B6D4",  # cyan
    "#14B8A6",  # teal
    "#F97316",  # coral
    "#84CC16",  # lime
]

CUBE_RGBA_COLORS = np.array(
    [
        [0.94, 0.27, 0.27, 1.0],
        [0.23, 0.51, 0.96, 1.0],
        [0.96, 0.62, 0.04, 1.0],
        [0.06, 0.73, 0.51, 1.0],
        [0.55, 0.36, 0.96, 1.0],
        [0.92, 0.70, 0.03, 1.0],
        [0.93, 0.29, 0.60, 1.0],
        [0.45, 0.50, 0.56, 1.0],
        [0.02, 0.71, 0.83, 1.0],
        [0.08, 0.72, 0.65, 1.0],
        [0.98, 0.45, 0.09, 1.0],
        [0.52, 0.80, 0.09, 1.0],
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Pure GF(2) math for the 4x6 Lights-Out UI readout ONLY (never sent to API)
# ---------------------------------------------------------------------------
def _build_lights_out_matrix(rows: int = 4, cols: int = 6) -> np.ndarray:
    n = rows * cols
    mat = np.zeros((n, n), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    mat[nr * cols + nc, idx] = 1
    return mat


_LIGHTS_A = _build_lights_out_matrix(4, 6)


def _invert_gf2(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    aug = np.concatenate([mat.copy() & 1, np.eye(n, dtype=np.uint8)], axis=1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r, col]:
                piv = r
                break
        if piv is None:
            raise ValueError("Matrix is singular over GF(2)")
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return aug[:, n:]


_LIGHTS_A_INV = _invert_gf2(_LIGHTS_A)


def gf2_min_presses(init_bits: Sequence[int], goal_bits: Sequence[int]) -> int:
    """Exact minimal button presses over GF(2) for 4x6 Lights-Out (UI display only)."""
    diff = (np.asarray(init_bits, dtype=np.uint8).reshape(24) ^ np.asarray(goal_bits, dtype=np.uint8).reshape(24)) & 1
    sol = (_LIGHTS_A_INV @ diff) & 1
    return int(sol.sum())


def toggle_lights_out(cur_bits: Sequence[int], btn_idx: int) -> List[int]:
    """Apply one Lights-Out button press (toggles button + 4-neighbors modulo 2)."""
    arr = np.asarray(cur_bits, dtype=np.uint8).reshape(24) & 1
    b = int(btn_idx)
    if 0 <= b < 24:
        arr = (arr ^ _LIGHTS_A[:, b]) & 1
    return [int(v) for v in arr.tolist()]


def mock_puzzle_hint(cur_bits: Sequence[int], goal_bits: Sequence[int]) -> Dict[str, Any]:
    """Lightweight mock response for POST /api/puzzle_hint ONLY under W0_DEMO_MOCK=1."""
    cur = np.asarray(cur_bits, dtype=np.uint8).reshape(24) & 1
    goal = np.asarray(goal_bits, dtype=np.uint8).reshape(24) & 1
    diff = (cur ^ goal) & 1
    sol = (_LIGHTS_A_INV @ diff) & 1
    if int(sol.sum()) == 0:
        return {"best_button": 0, "rankings": [0.0] * 24}
    # Score every button by remaining distance after pressing it, normalized to [0.0, 1.0]
    raw_scores = np.zeros(24, dtype=np.float64)
    for b in range(24):
        nxt = (cur ^ _LIGHTS_A[:, b]) & 1
        rem = int(((_LIGHTS_A_INV @ ((nxt ^ goal) & 1)) & 1).sum())
        # Smooth preference peak on optimal moves (lower remaining presses = higher score)
        raw_scores[b] = -float(rem) + (0.015 if sol[b] else 0.0)
    lo, hi = float(raw_scores.min()), float(raw_scores.max())
    norm = ((raw_scores - lo) / (hi - lo)) if (hi - lo) > 1e-9 else np.zeros(24)
    best_btn = int(np.argmax(norm))
    return {"best_button": best_btn, "rankings": [round(float(x), 4) for x in norm.tolist()]}


def get_puzzle_preset(name: str, seed: int = 42) -> Dict[str, Any]:
    """Return a 4x6 Lights-Out preset (init_bits=all-off, goal_bits=24 binary flags)."""
    init_bits = [0] * 24
    if name == "smiley":
        grid = [
            [0, 1, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 1],
            [0, 1, 1, 1, 1, 0],
        ]
        goal_bits = [int(v) for row in grid for v in row]
    elif name == "all_on":
        # Exact 24-press unique GF(2) state: A @ ones(24) mod 2
        goal_bits = [int(v) for v in ((_LIGHTS_A @ np.ones(24, dtype=np.uint8)) & 1).tolist()]
    elif name == "random":
        rng = np.random.default_rng(int(seed))
        goal_bits = [int(v) for v in rng.integers(0, 2, size=24).tolist()]
        if sum(goal_bits) == 0:
            goal_bits[0] = 1
    elif name == "clear":
        goal_bits = [0] * 24
    else:
        goal_bits = [0] * 24
    return {
        "name": name,
        "init_bits": init_bits,
        "goal_bits": goal_bits,
        "gf2_presses": gf2_min_presses(init_bits, goal_bits),
    }


# ---------------------------------------------------------------------------
# Cube Sandbox Presets & Validation (N in {2, 4, 6, 8, 10, 12})
# ---------------------------------------------------------------------------
def _scatter_cubes(n_cubes: int, seed: int = 42, min_dist: float = 0.065) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    pts: List[np.ndarray] = []
    for _ in range(4000):
        if len(pts) >= n_cubes:
            break
        cand = np.array([rng.uniform(TABLE_X_MIN + 0.01, TABLE_X_MAX - 0.01), rng.uniform(TABLE_Y_MIN + 0.01, TABLE_Y_MAX - 0.01), 0.02])
        if all(float(np.linalg.norm(cand[:2] - p[:2])) >= min_dist for p in pts):
            pts.append(cand)
    while len(pts) < n_cubes:
        idx = len(pts)
        r, c = divmod(idx, 4)
        pts.append(np.array([0.34 + 0.065 * r, -0.18 + 0.12 * c, 0.02]))
    return np.asarray(pts, dtype=np.float64)


def _derange_goals(init_xyzs: np.ndarray, goal_xyzs: np.ndarray) -> np.ndarray:
    """Assign goals so cubes start well-separated from their own target spots."""
    n = len(init_xyzs)
    best = goal_xyzs.copy()
    best_min = -1.0
    for shift in range(n):
        cand = np.roll(goal_xyzs, shift, axis=0)
        dmin = float(np.linalg.norm(init_xyzs[:, :2] - cand[:, :2], axis=1).min())
        if dmin > best_min:
            best_min = dmin
            best = cand.copy()
    return best


def get_cube_preset(name: str, n_cubes: int = 8, seed: int = 42) -> Dict[str, Any]:
    """Return collision-free init/goal cube positions inside official reach bounds."""
    # Fixed-count showcase presets override n_cubes to their exact canonical geometry
    fixed_counts = {
        "stonehenge": 8,
        "brick_pyramid": 8,
        "heart": 10,
        "waving_human": 11,
        "joyful_face": 12,
    }
    n = int(fixed_counts.get(name, n_cubes))
    if n not in ALLOWED_SANDBOX_N:
        n = 8
    init_xyzs = _scatter_cubes(n, seed=seed)

    if name == "stonehenge":
        goals = np.array(
            [
                [0.425, -0.058, 0.02], [0.425, -0.058, 0.06],
                [0.425, 0.000, 0.02], [0.425, 0.000, 0.06],
                [0.425, 0.058, 0.02], [0.425, 0.058, 0.06],
                [0.425, -0.029, 0.10], [0.425, 0.029, 0.10],
            ],
            dtype=np.float64,
        )
    elif name == "brick_pyramid":
        goals = np.array(
            [
                [0.425, -0.056, 0.02], [0.425, 0.000, 0.02], [0.425, 0.056, 0.02],
                [0.425, -0.028, 0.06], [0.425, 0.028, 0.06],
                [0.425, 0.000, 0.10],
                [0.425, -0.155, 0.02], [0.425, 0.155, 0.02],
            ],
            dtype=np.float64,
        )
    elif name == "heart":
        # 10-cube upright Heart (min_dist >= 6.85 cm, strictly inside [0.30..0.55, -0.22..0.22])
        goals = np.array(
            [
                [0.315, -0.095, 0.02], [0.315, 0.095, 0.02],
                [0.360, 0.000, 0.02],
                [0.362, -0.165, 0.02], [0.362, 0.165, 0.02],
                [0.422, -0.132, 0.02], [0.422, 0.132, 0.02],
                [0.480, -0.070, 0.02], [0.480, 0.070, 0.02],
                [0.538, 0.000, 0.02],
            ],
            dtype=np.float64,
        )
    elif name == "waving_human":
        goals = np.array(
            [
                [0.304, 0.000, 0.02],
                [0.315, -0.118, 0.02], [0.366, -0.062, 0.02], [0.366, 0.000, 0.02],
                [0.366, 0.062, 0.02], [0.315, 0.118, 0.02],
                [0.426, 0.000, 0.02],
                [0.484, -0.046, 0.02], [0.484, 0.046, 0.02],
                [0.540, -0.074, 0.02], [0.540, 0.074, 0.02],
            ],
            dtype=np.float64,
        )
    elif name == "joyful_face":
        goals = np.array(
            [
                [0.358, -0.135, 0.02], [0.308, -0.090, 0.02], [0.358, -0.045, 0.02],
                [0.358, 0.045, 0.02], [0.308, 0.090, 0.02], [0.358, 0.135, 0.02],
                [0.440, -0.142, 0.02], [0.494, -0.098, 0.02], [0.534, -0.035, 0.02],
                [0.534, 0.035, 0.02], [0.494, 0.098, 0.02], [0.440, 0.142, 0.02],
            ],
            dtype=np.float64,
        )
    elif name == "smiley":
        if n == 2:
            goals = np.array([[0.365, -0.11, 0.02], [0.365, 0.11, 0.02]])
        elif n == 4:
            goals = np.array([[0.355, -0.11, 0.02], [0.355, 0.11, 0.02], [0.495, -0.075, 0.02], [0.495, 0.075, 0.02]])
        elif n == 6:
            goals = np.array([
                [0.345, -0.11, 0.02], [0.345, 0.11, 0.02],
                [0.455, -0.15, 0.02], [0.510, -0.055, 0.02], [0.510, 0.055, 0.02], [0.455, 0.15, 0.02],
            ])
        elif n == 8:
            goals = np.array([
                [0.340, -0.110, 0.02], [0.340, 0.110, 0.02],
                [0.435, -0.185, 0.02], [0.485, -0.120, 0.02], [0.515, -0.042, 0.02],
                [0.515, 0.042, 0.02], [0.485, 0.120, 0.02], [0.435, 0.185, 0.02],
            ])
        elif n == 10:
            goals = np.array([
                [0.335, -0.115, 0.02], [0.335, 0.115, 0.02],
                [0.410, -0.215, 0.02], [0.458, -0.165, 0.02], [0.495, -0.105, 0.02], [0.518, -0.036, 0.02],
                [0.518, 0.036, 0.02], [0.495, 0.105, 0.02], [0.458, 0.165, 0.02], [0.410, 0.215, 0.02],
            ])
        elif n == 11:
            goals = np.array([
                [0.335, -0.115, 0.02], [0.335, 0.115, 0.02], [0.415, 0.000, 0.02],
                [0.415, -0.210, 0.02], [0.462, -0.160, 0.02], [0.498, -0.098, 0.02], [0.520, -0.034, 0.02],
                [0.520, 0.034, 0.02], [0.498, 0.098, 0.02], [0.462, 0.160, 0.02], [0.415, 0.210, 0.02],
            ])
        else:  # n == 12 (2x2 bold vertical eyes + 8-cube smooth smile)
            goals = np.array([
                [0.325, -0.115, 0.02], [0.388, -0.115, 0.02],
                [0.325, 0.115, 0.02], [0.388, 0.115, 0.02],
                [0.425, -0.220, 0.02], [0.468, -0.168, 0.02], [0.502, -0.105, 0.02], [0.522, -0.036, 0.02],
                [0.522, 0.036, 0.02], [0.502, 0.105, 0.02], [0.468, 0.168, 0.02], [0.425, 0.220, 0.02],
            ])
    elif name == "twin_towers":
        # Stack cubes into crisp twin towers (up to 3 high) + flanking towers
        slots: List[List[float]] = []
        tower_xy = [(0.425, -0.12), (0.425, 0.12), (0.355, -0.18), (0.355, 0.18)]
        rem = n
        for tx, ty in tower_xy:
            h = min(3, rem) if n >= 6 else min(2, rem)
            for lvl in range(h):
                slots.append([tx, ty, CUBE_Z_LEVELS[lvl]])
            rem -= h
            if rem <= 0:
                break
        goals = np.asarray(slots, dtype=np.float64)
    elif name == "pyramid":
        # Stepped staircase stacks: height 1 -> height 2 -> height 3 -> height 2 -> height 1
        cols_xy = [(0.425, -0.20), (0.425, -0.10), (0.425, 0.0), (0.425, 0.10), (0.425, 0.20)]
        heights_map = {
            2: [1, 0, 1, 0, 0],
            4: [0, 1, 2, 1, 0],
            6: [0, 2, 2, 2, 0],
            8: [1, 2, 3, 2, 0],
            10: [1, 2, 3, 2, 2],
            11: [1, 2, 3, 3, 2],
            12: [2, 2, 3, 3, 2],
        }
        hs = heights_map[n]
        slots = []
        for (tx, ty), h in zip(cols_xy, hs):
            for lvl in range(h):
                slots.append([tx, ty, CUBE_Z_LEVELS[lvl]])
        goals = np.asarray(slots[:n], dtype=np.float64)
    else:  # random
        goals = _scatter_cubes(n, seed=seed + 7919)

    goals = _derange_goals(init_xyzs, goals)
    return {
        "name": name,
        "n_cubes": n,
        "init_xyzs": np.round(init_xyzs, 4).tolist(),
        "goal_xyzs": np.round(goals, 4).tolist(),
        "colors": CUBE_HEX_COLORS[:n],
    }


def sanitize_goal_xyzs(raw_goals: Sequence[Sequence[float]], n_cubes: int) -> np.ndarray:
    """Clamp user-painted goals into official tabletop bounds and valid z stack tiers."""
    arr = np.asarray(raw_goals, dtype=np.float64).reshape(n_cubes, 3).copy()
    arr[:, 0] = np.clip(arr[:, 0], TABLE_X_MIN, TABLE_X_MAX)
    arr[:, 1] = np.clip(arr[:, 1], TABLE_Y_MIN, TABLE_Y_MAX)
    for i in range(n_cubes):
        # Snap z to nearest valid cube stack level (0.02, 0.06, 0.10)
        z_idx = int(np.argmin([abs(arr[i, 2] - zv) for zv in CUBE_Z_LEVELS]))
        arr[i, 2] = CUBE_Z_LEVELS[z_idx]
    return arr


def apply_pose_jitter(obs: np.ndarray, n_cubes: int, sigma_cm: float, rng: np.random.Generator) -> np.ndarray:
    """Add isotropic 3D Gaussian noise (cm/axis) ONLY to observed cube XYZ before API call.

    Stock OGBench scales cube positions by `xyz_scaler = 10.0` (decimeters), so 1 cm = 0.1 obs units.
    """
    out = np.asarray(obs, dtype=np.float32).copy()
    sig_obs = float(max(0.0, min(5.0, sigma_cm))) / 10.0
    if sig_obs <= 0.0:
        return out
    for i in range(int(n_cubes)):
        s = 19 + i * 9
        if s + 3 <= out.shape[0]:
            out[s : s + 3] += rng.normal(0.0, sig_obs, size=3).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Stock OGBench 1.2.2 Dynamic-N Cube & Custom 4x6 Lights-Out Environments
# ---------------------------------------------------------------------------
def _default_msaa_samples() -> int:
    raw = os.environ.get("W0_MSAA_SAMPLES", "").strip()
    if raw:
        try:
            return max(0, min(16, int(raw)))
        except ValueError:
            pass
    return 4 if os.environ.get("MUJOCO_GL", "").strip().lower() == "egl" else 0


def configure_env_render_quality(
    env: Any,
    *,
    width: int,
    height: int,
    msaa_samples: int = 4,
) -> None:
    """Enforce MuJoCo offscreen framebuffer dimensions and MSAA sample count without altering physics."""
    base = getattr(env, "unwrapped", env)
    model = getattr(base, "_model", None)
    if model is None:
        return
    changed = False
    try:
        if int(model.vis.global_.offwidth) < int(width):
            model.vis.global_.offwidth = int(width)
            changed = True
        if int(model.vis.global_.offheight) < int(height):
            model.vis.global_.offheight = int(height)
            changed = True
        if int(msaa_samples) > 0 and int(model.vis.quality.offsamples) != int(msaa_samples):
            model.vis.quality.offsamples = int(msaa_samples)
            changed = True
    except Exception:
        return
    if changed and getattr(base, "_renderer", None) is not None:
        try:
            base._renderer.close()
        except Exception:
            pass
        base._renderer = None


def _wrap_render_quality(env: Any, width: int, height: int, msaa_samples: Optional[int] = None) -> Any:
    """Wrap an OGBench env so `model.vis.quality.offsamples` & offscreen bounds are applied right after `reset()`."""
    import gymnasium as gym

    samples = _default_msaa_samples() if msaa_samples is None else max(0, min(16, int(msaa_samples)))

    class _RenderQualityWrapper(gym.Wrapper):
        def reset(self, *args: Any, **kwargs: Any) -> Any:
            obs, info = self.env.reset(*args, **kwargs)
            configure_env_render_quality(self.env, width=int(width), height=int(height), msaa_samples=samples)
            return obs, info

    configure_env_render_quality(env, width=int(width), height=int(height), msaa_samples=samples)
    return _RenderQualityWrapper(env)


def make_official_env(
    env_name: str,
    width: int = 448,
    height: int = 336,
    msaa_samples: Optional[int] = None,
) -> Any:
    """Instantiate strictly unmodified stock OGBench 1.2.2 environment (clean view, zero ghost cubes)."""
    import ogbench

    env = ogbench.make_env_and_datasets(
        env_name,
        env_only=True,
        visualize_info=False,
        width=int(width),
        height=int(height),
    )
    return _wrap_render_quality(env, width=int(width), height=int(height), msaa_samples=msaa_samples)


def make_dynamic_cube_env(
    n_cubes: int,
    init_xyzs: np.ndarray,
    goal_xyzs: np.ndarray,
    max_episode_steps: int = 1800,
    width: int = 448,
    height: int = 336,
    msaa_samples: Optional[int] = None,
) -> Any:
    """Subclass stock OGBench CubeEnv for arbitrary N in {2..12} and custom painted goals."""
    import gymnasium as gym
    from ogbench.manipspace.envs.cube_env import CubeEnv
    from ogbench.manipspace.envs.manipspace_env import ManipSpaceEnv

    init_arr = np.asarray(init_xyzs, dtype=np.float64).reshape(n_cubes, 3)
    goal_arr = sanitize_goal_xyzs(goal_xyzs, n_cubes)

    class _DynamicCubeEnv(CubeEnv):
        def __init__(self) -> None:
            self._env_type = f"custom_{n_cubes}"
            self._permute_blocks = False
            self._num_cubes = int(n_cubes)
            ManipSpaceEnv.__init__(
                self,
                ob_type="states",
                mode="task",
                visualize_info=False,
                width=int(width),
                height=int(height),
            )
            self._cube_colors = CUBE_RGBA_COLORS[:n_cubes].copy()
            self._cube_success_colors = np.clip(self._cube_colors * 0.55 + 0.45, 0.0, 1.0)
            self._cube_success_colors[:, 3] = 1.0
            self._target_task = "cube"
            self._target_block = 0

        def set_tasks(self) -> None:
            self.task_infos = [
                {
                    "task_name": f"custom_sandbox_{n_cubes}c",
                    "init_xyzs": init_arr.copy(),
                    "goal_xyzs": goal_arr.copy(),
                }
            ]
            if self._reward_task_id == 0:
                self._reward_task_id = 1

    env = gym.wrappers.TimeLimit(_DynamicCubeEnv(), max_episode_steps=int(max_episode_steps))
    return _wrap_render_quality(env, width=int(width), height=int(height), msaa_samples=msaa_samples)


def make_custom_puzzle_env(
    init_bits: Sequence[int],
    goal_bits: Sequence[int],
    max_episode_steps: int = 1000,
    width: int = 448,
    height: int = 336,
    msaa_samples: Optional[int] = None,
) -> Any:
    """Subclass stock OGBench PuzzleEnv(4x6) for arbitrary user-painted target patterns."""
    import gymnasium as gym
    from ogbench.manipspace.envs.puzzle_env import PuzzleEnv

    init_arr = np.asarray(init_bits, dtype=np.int64).reshape(24)
    goal_arr = np.asarray(goal_bits, dtype=np.int64).reshape(24)

    class _CustomPuzzle4x6(PuzzleEnv):
        def __init__(self) -> None:
            super().__init__(
                env_type="4x6",
                ob_type="states",
                mode="task",
                visualize_info=False,
                width=int(width),
                height=int(height),
            )

        def set_tasks(self) -> None:
            self.task_infos = [
                {
                    "task_name": "custom_4x6_pattern",
                    "init_button_states": init_arr.copy(),
                    "goal_button_states": goal_arr.copy(),
                }
            ]
            if self._reward_task_id == 0:
                self._reward_task_id = 1

    env = gym.wrappers.TimeLimit(_CustomPuzzle4x6(), max_episode_steps=int(max_episode_steps))
    return _wrap_render_quality(env, width=int(width), height=int(height), msaa_samples=msaa_samples)


def poke_cube_in_env(env: Any, n_cubes: int, rng: np.random.Generator, dist_m: float = 0.15) -> Tuple[int, np.ndarray, Dict[str, Any]]:
    """Displace one cube by +15 cm inside tabletop reach bounds for live perturbation recovery."""
    import mujoco

    base = env.unwrapped
    pos_list = np.asarray([base._data.joint(f"object_joint_{i}").qpos[:3].copy() for i in range(n_cubes)])
    task_info = getattr(base, "cur_task_info", None) or (base.task_infos[0] if getattr(base, "task_infos", None) else None)
    goal_pos = np.asarray(task_info["goal_xyzs"], dtype=np.float64) if isinstance(task_info, dict) and "goal_xyzs" in task_info else pos_list
    # Prefer poking a currently solved cube so the disturbance is unmistakable
    dists = np.linalg.norm(pos_list - goal_pos[:n_cubes], axis=1)
    solved_idxs = [i for i in range(n_cubes) if dists[i] <= 0.045]
    chosen = int(rng.choice(solved_idxs)) if solved_idxs else int(np.argmin(dists))

    cur_xy = pos_list[chosen, :2]
    best_xy = cur_xy.copy()
    best_clear = -1.0
    for angle in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
        cand = np.array([
            cur_xy[0] + dist_m * math.cos(float(angle)),
            cur_xy[1] + dist_m * math.sin(float(angle)),
        ])
        cand[0] = float(np.clip(cand[0], TABLE_X_MIN + 0.01, TABLE_X_MAX - 0.01))
        cand[1] = float(np.clip(cand[1], TABLE_Y_MIN + 0.01, TABLE_Y_MAX - 0.01))
        if float(np.linalg.norm(cand - cur_xy)) < 0.08:
            continue
        other = [float(np.linalg.norm(cand - pos_list[j, :2])) for j in range(n_cubes) if j != chosen]
        clear = min(other) if other else 1.0
        if clear > best_clear:
            best_clear = clear
            best_xy = cand

    base._data.joint(f"object_joint_{chosen}").qpos[:3] = [float(best_xy[0]), float(best_xy[1]), 0.02]
    base._data.joint(f"object_joint_{chosen}").qvel[:] = 0.0
    mujoco.mj_forward(base._model, base._data)
    base.post_step()
    obs = np.asarray(base.compute_observation(), dtype=np.float32)
    info = base.get_info() if hasattr(base, "get_info") else {"success": float(getattr(base, "_success", 0.0))}
    return chosen, obs, info


def render_clean_goal_thumbnail(
    env: Any,
    kind: str,
    n_entities: int,
    thumb_size: Tuple[int, int] = (200, 130),
) -> Optional[np.ndarray]:
    """Render a clean, arm-free, ghost-free static target thumbnail once at env.reset() without mutating physics."""
    if isinstance(env, MockSimEnv):
        rgb = env.render_goal_pip()
        return np.asarray(Image.fromarray(rgb).resize(thumb_size, Image.Resampling.LANCZOS), dtype=np.uint8)

    import mujoco

    base = env.unwrapped
    model = getattr(base, "_model", None)
    data = getattr(base, "_data", None)
    if model is None or data is None:
        return None

    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()
    saved_rgba = model.geom_rgba.copy()
    saved_btn_states = (
        base._cur_button_states.copy()
        if hasattr(base, "_cur_button_states") and base._cur_button_states is not None
        else None
    )

    try:
        # Hide robot arm + gripper geoms (`ur5e/*`) and any ghost target overlays (`object_target_*`)
        for gid in range(int(model.ngeom)):
            bname = str(model.body(int(model.geom_bodyid[gid])).name or "")
            if bname.startswith("ur5e/") or bname.startswith("object_target_"):
                model.geom_rgba[gid, 3] = 0.0

        if kind == "cube":
            n_c = int(getattr(base, "_num_cubes", n_entities))
            mocap_ids = getattr(base, "_cube_target_mocap_ids", None)
            cube_colors = getattr(base, "_cube_colors", None)
            cube_geom_lists = getattr(base, "_cube_geom_ids_list", None)
            for i in range(n_c):
                if mocap_ids is not None:
                    tar_pos = data.mocap_pos[mocap_ids[i]].copy()
                    data.joint(f"object_joint_{i}").qpos[:3] = tar_pos
                    data.joint(f"object_joint_{i}").qpos[3:] = [1.0, 0.0, 0.0, 0.0]
                if cube_colors is not None and cube_geom_lists is not None:
                    for gid in cube_geom_lists[i]:
                        model.geom_rgba[gid, :3] = cube_colors[i, :3]
                        model.geom_rgba[gid, 3] = 1.0
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
        else:
            tar_btns = getattr(base, "_target_button_states", None)
            if tar_btns is not None and hasattr(base, "_apply_button_states"):
                base._cur_button_states = tar_btns.copy()
                base._apply_button_states()
            else:
                mujoco.mj_forward(model, data)

        rgb = env.render()
        if rgb is None:
            return None
        arr = np.asarray(rgb, dtype=np.uint8)
        # Crop upper empty starfield (top 22%) so cubes & 4x6 board fill the corner Target PiP crisply.
        h_px = int(arr.shape[0])
        y0 = int(h_px * 0.22)
        if h_px - y0 >= 64:
            arr = arr[y0:, :, :]
        return np.asarray(Image.fromarray(arr).resize(thumb_size, Image.Resampling.LANCZOS), dtype=np.uint8)
    finally:
        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel
        model.geom_rgba[:] = saved_rgba
        if saved_btn_states is not None:
            base._cur_button_states = saved_btn_states
            if hasattr(base, "_apply_button_states"):
                base._apply_button_states()
        mujoco.mj_forward(model, data)


def count_matched_entities(kind: str, obs: np.ndarray, goal: np.ndarray, n_entities: int) -> int:
    """Count solved cubes (<= 4.0 cm = 0.40 dm L2) or matched Lights-Out buttons from official (obs, goal)."""
    if kind == "cube":
        matched = 0
        for i in range(n_entities):
            s = 19 + i * 9
            if s + 3 <= len(obs) and s + 3 <= len(goal):
                if float(np.linalg.norm(obs[s : s + 3] - goal[s : s + 3])) <= 0.40:
                    matched += 1
        return matched
    # Stock OGBench PuzzleEnv 4x6: 19 proprio + 24 * 4 dims (2-dim one-hot button state, pos, vel)
    matched = 0
    for i in range(min(n_entities, 24)):
        s = 19 + i * 4
        if s + 2 <= len(obs) and s + 2 <= len(goal):
            if int(np.argmax(obs[s : s + 2])) == int(np.argmax(goal[s : s + 2])):
                matched += 1
    return matched


# ---------------------------------------------------------------------------
# Pure-CPU Mock Simulator (ONLY when W0_DEMO_MOCK=1 for Playwright UI QA)
# ---------------------------------------------------------------------------
class MockSimEnv:
    """Lightweight animated tabletop renderer for local CPU UI verification (zero GPU)."""

    def __init__(
        self,
        kind: str,
        n_entities: int,
        init_xyzs: Optional[np.ndarray] = None,
        goal_xyzs: Optional[np.ndarray] = None,
        init_bits: Optional[Sequence[int]] = None,
        goal_bits: Optional[Sequence[int]] = None,
        max_steps: int = 1000,
        width: int = 448,
        height: int = 336,
    ) -> None:
        self.kind = kind
        self.n_entities = int(n_entities)
        self.max_steps = int(max_steps)
        self.width = int(width)
        self.height = int(height)
        self.step_idx = 0
        self.rng = np.random.default_rng(42)
        self._ee = np.array([0.425, 0.0, 0.16], dtype=np.float64)
        self._active_idx = 0
        self._poke_flash = 0

        if kind == "cube":
            preset = get_cube_preset("smiley", n_cubes=n_entities, seed=42)
            self.cur_xyzs = np.asarray(init_xyzs if init_xyzs is not None else preset["init_xyzs"], dtype=np.float64).copy()
            self.goal_xyzs = np.asarray(goal_xyzs if goal_xyzs is not None else preset["goal_xyzs"], dtype=np.float64).copy()
            self.cur_bits = np.zeros(24, dtype=np.int64)
            self.goal_bits = np.zeros(24, dtype=np.int64)
        else:
            preset = get_puzzle_preset("smiley", seed=42)
            self.cur_xyzs = np.zeros((1, 3), dtype=np.float64)
            self.goal_xyzs = np.zeros((1, 3), dtype=np.float64)
            self.cur_bits = np.asarray(init_bits if init_bits is not None else preset["init_bits"], dtype=np.int64).copy()
            self.goal_bits = np.asarray(goal_bits if goal_bits is not None else preset["goal_bits"], dtype=np.int64).copy()

    def _obs(self) -> np.ndarray:
        xyz_center = np.array([0.425, 0.0, 0.0], dtype=np.float64)
        if self.kind == "cube":
            v = np.zeros(19 + self.n_entities * 9, dtype=np.float32)
            v[12:15] = ((self._ee - xyz_center) * 10.0).astype(np.float32)
            for i in range(self.n_entities):
                v[19 + i * 9 : 19 + i * 9 + 3] = ((self.cur_xyzs[i] - xyz_center) * 10.0).astype(np.float32)
            return v
        v = np.zeros(19 + 24 * 4, dtype=np.float32)
        v[12:15] = ((self._ee - xyz_center) * 10.0).astype(np.float32)
        for i in range(24):
            v[19 + i * 4 + int(self.cur_bits[i])] = 1.0
        return v

    def _goal(self) -> np.ndarray:
        xyz_center = np.array([0.425, 0.0, 0.0], dtype=np.float64)
        if self.kind == "cube":
            v = np.zeros(19 + self.n_entities * 9, dtype=np.float32)
            for i in range(self.n_entities):
                v[19 + i * 9 : 19 + i * 9 + 3] = ((self.goal_xyzs[i] - xyz_center) * 10.0).astype(np.float32)
            return v
        v = np.zeros(19 + 24 * 4, dtype=np.float32)
        for i in range(24):
            v[19 + i * 4 + int(self.goal_bits[i])] = 1.0
        return v

    def reset(self, seed: int = 42, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.rng = np.random.default_rng(int(seed))
        self.step_idx = 0
        self._poke_flash = 0
        return self._obs(), {"goal": self._goal(), "success": float(self._is_solved())}

    def _is_solved(self) -> bool:
        if self.kind == "cube":
            return bool(np.all(np.linalg.norm(self.cur_xyzs - self.goal_xyzs, axis=1) <= 0.04))
        return bool(np.array_equal(self.cur_bits, self.goal_bits))

    def poke(self, dist_m: float = 0.15) -> int:
        if self.kind != "cube":
            return -1
        dists = np.linalg.norm(self.cur_xyzs - self.goal_xyzs, axis=1)
        idx = int(np.argmin(dists))
        angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
        nx = float(np.clip(self.cur_xyzs[idx, 0] + dist_m * math.cos(angle), TABLE_X_MIN + 0.01, TABLE_X_MAX - 0.01))
        ny = float(np.clip(self.cur_xyzs[idx, 1] + dist_m * math.sin(angle), TABLE_Y_MIN + 0.01, TABLE_Y_MAX - 0.01))
        self.cur_xyzs[idx] = [nx, ny, 0.02]
        self._poke_flash = 20
        return idx

    def step(self, action: Sequence[float]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_idx += 1
        if self._poke_flash > 0:
            self._poke_flash -= 1
        if self.kind == "cube":
            dists = np.linalg.norm(self.cur_xyzs - self.goal_xyzs, axis=1)
            unsolved = [i for i in range(self.n_entities) if dists[i] > 0.012]
            if unsolved:
                idx = unsolved[0]
                self._active_idx = idx
                delta = self.goal_xyzs[idx] - self.cur_xyzs[idx]
                step_d = min(0.018, float(np.linalg.norm(delta)))
                if step_d > 1e-6:
                    self.cur_xyzs[idx] += delta / float(np.linalg.norm(delta)) * step_d
                self._ee = self.cur_xyzs[idx] + np.array([0.0, 0.0, 0.05])
        else:
            if self.step_idx % 12 == 0 and not np.array_equal(self.cur_bits, self.goal_bits):
                diff = (self.cur_bits ^ self.goal_bits) & 1
                sol = (_LIGHTS_A_INV @ diff) & 1
                presses = np.where(sol == 1)[0]
                if len(presses) > 0:
                    b = int(presses[0])
                    r, c = divmod(b, 6)
                    self._ee = np.array([0.275 + 0.10 * r, -0.25 + 0.10 * c, 0.08])
                    self.cur_bits = (self.cur_bits ^ _LIGHTS_A[:, b]) & 1
        solved = self._is_solved()
        trunc = self.step_idx >= self.max_steps
        return self._obs(), float(solved), solved, trunc, {"success": float(solved)}

    def render(self) -> np.ndarray:
        img = Image.new("RGB", (self.width, self.height), "#1E293B")
        draw = ImageDraw.Draw(img)
        # Subtle MuJoCo-inspired tabletop plane + center divider
        draw.rectangle([24, 24, self.width - 24, self.height - 24], fill="#263348", outline="#334155", width=2)
        draw.line([(self.width // 2, 24), (self.width // 2, self.height - 24)], fill="#E2E8F0", width=3)

        def to_px(x_m: float, y_m: float) -> Tuple[int, int]:
            u = int(48 + (y_m - TABLE_Y_MIN) / (TABLE_Y_MAX - TABLE_Y_MIN) * (self.width - 96))
            v = int(52 + (x_m - TABLE_X_MIN) / (TABLE_X_MAX - TABLE_X_MIN) * (self.height - 104))
            return u, v

        if self.kind == "cube":
            # Cubes sorted by z so stacks render cleanly (no ghost outlines in main view)
            order = sorted(range(self.n_entities), key=lambda k: float(self.cur_xyzs[k, 2]))
            for i in order:
                cx, cy = to_px(float(self.cur_xyzs[i, 0]), float(self.cur_xyzs[i, 1]))
                tier = int(round((float(self.cur_xyzs[i, 2]) - 0.02) / 0.04))
                cy_draw = cy - tier * 7
                draw.rectangle([cx - 12, cy_draw - 10, cx + 14, cy_draw + 16], fill="#0F172A")
                draw.rectangle([cx - 13, cy_draw - 13, cx + 13, cy_draw + 13], fill=CUBE_HEX_COLORS[i], outline="#FFFFFF", width=2)
            # Subtle robotic end-effector silhouette
            ex, ey = to_px(float(self._ee[0]), float(self._ee[1]))
            draw.line([(self.width // 2, 10), (ex, ey)], fill="#94A3B8", width=6)
            draw.ellipse([ex - 8, ey - 8, ex + 8, ey + 8], fill="#CBD5E1", outline="#0F172A", width=2)
            if self._poke_flash > 0:
                draw.rectangle([32, 32, 235, 58], fill="#D97706")
                draw.text((42, 40), "LIVE POKE (+15 cm) -> RECOVERING", fill="#FFFFFF")
        else:
            # 4x6 Lights-Out tactile board
            bw, bh = 58, 54
            x0 = (self.width - 6 * bw - 5 * 10) // 2
            y0 = (self.height - 4 * bh - 3 * 10) // 2
            for r in range(4):
                for c in range(6):
                    idx = r * 6 + c
                    bx = x0 + c * (bw + 10)
                    by = y0 + r * (bh + 10)
                    cur_on = bool(self.cur_bits[idx])
                    goal_on = bool(self.goal_bits[idx])
                    fill = "#2563EB" if cur_on else "#CBD5E1"
                    border = "#10B981" if cur_on == goal_on else "#F59E0B"
                    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=8, fill=fill, outline=border, width=3)
                    if goal_on:
                        draw.ellipse([bx + bw - 14, by + 6, bx + bw - 6, by + 14], fill="#FEF08A")
        return np.asarray(img, dtype=np.uint8)

    def render_goal_pip(self) -> np.ndarray:
        """Render clean arm-free goal state for corner Target PiP (W0_DEMO_MOCK=1)."""
        img = Image.new("RGB", (self.width, self.height), "#1E293B")
        draw = ImageDraw.Draw(img)
        draw.rectangle([24, 24, self.width - 24, self.height - 24], fill="#263348", outline="#334155", width=2)
        draw.line([(self.width // 2, 24), (self.width // 2, self.height - 24)], fill="#E2E8F0", width=3)

        def to_px(x_m: float, y_m: float) -> Tuple[int, int]:
            u = int(48 + (y_m - TABLE_Y_MIN) / (TABLE_Y_MAX - TABLE_Y_MIN) * (self.width - 96))
            v = int(52 + (x_m - TABLE_X_MIN) / (TABLE_X_MAX - TABLE_X_MIN) * (self.height - 104))
            return u, v

        if self.kind == "cube":
            order = sorted(range(self.n_entities), key=lambda k: float(self.goal_xyzs[k, 2]))
            for i in order:
                cx, cy = to_px(float(self.goal_xyzs[i, 0]), float(self.goal_xyzs[i, 1]))
                tier = int(round((float(self.goal_xyzs[i, 2]) - 0.02) / 0.04))
                cy_draw = cy - tier * 7
                draw.rectangle([cx - 12, cy_draw - 10, cx + 14, cy_draw + 16], fill="#0F172A")
                draw.rectangle([cx - 13, cy_draw - 13, cx + 13, cy_draw + 13], fill=CUBE_HEX_COLORS[i], outline="#FFFFFF", width=2)
        else:
            bw, bh = 54, 48
            x0 = (self.width - 6 * bw - 5 * 8) // 2
            y0 = (self.height - 4 * bh - 3 * 8) // 2
            for r in range(4):
                for c in range(6):
                    idx = r * 6 + c
                    bx = x0 + c * (bw + 8)
                    by = y0 + r * (bh + 8)
                    fill = "#2563EB" if bool(self.goal_bits[idx]) else "#CBD5E1"
                    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=8, fill=fill, outline="#94A3B8", width=2)
        return np.asarray(img, dtype=np.uint8)
