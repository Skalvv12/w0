"""Multi-core official-protocol undirected scripted-play collector for 16-Cube (`cube-hexadecuple-play-v0`).

Follows the official OGBench `generate_manipspace.py` play protocol:
- Uses `Cube16Env(mode="data_collection")` + official `ogbench.manipspace.oracles.plan.cube_plan.CubePlanOracle`
  cycling random single-cube pick/place & random-stack targets (`p_stack ~ Uniform(0.0, 0.35)` per episode,
  matching official OGBench `cube-octuple-play-v0` in `generate_manipspace.py:114-115`) strictly on
  `if oracle.done:` (matching `generate_manipspace.py:145` so `place_end -> postplace -> final` lift & retract
  complete cleanly without amputating release transitions), with smooth temporally-correlated plan noise
  (`noise=0.1, noise_smoothing=0.5, action_noise=0.0, p_random_action=0.0`, matching `-play-v0`).
- Saves exact official OGBench compact `.npz` schema (`observations`, `actions`, `terminals`, `valids`;
  `T+1 = 1001` frames/episode) atomically to `<out_dir>/cube-hexadecuple-play-v0.npz` and `-val.npz`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


_WORKER_ENV = None
_WORKER_ORACLE = None
_WORKER_CFG: Dict[str, float] = {}


def _init_worker(
    noise: float,
    noise_smoothing: float,
    action_noise: float,
    p_random_action: float,
    p_stack_min: float,
    p_stack_max: float,
) -> None:
    global _WORKER_ENV, _WORKER_ORACLE, _WORKER_CFG
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    env_dir = str(Path(__file__).resolve().parent)
    if env_dir not in sys.path:
        sys.path.insert(0, env_dir)
    from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle
    try:
        from .cube16_env import Cube16Env
    except ImportError:
        from cube16_env import Cube16Env

    _WORKER_ENV = Cube16Env(
        mode="data_collection",
        ob_type="states",
        visualize_info=False,
        terminate_at_goal=False,
    )
    _WORKER_ORACLE = CubePlanOracle(_WORKER_ENV, noise=float(noise), noise_smoothing=float(noise_smoothing))
    _WORKER_CFG = {
        "action_noise": float(action_noise),
        "p_random_action": float(p_random_action),
        "p_stack_min": float(p_stack_min),
        "p_stack_max": float(p_stack_max),
    }


def _collect_one_episode(args: Tuple[int, int, int]) -> Tuple[int, np.ndarray, np.ndarray, int]:
    ep_idx, ep_seed, max_steps = args
    assert _WORKER_ENV is not None and _WORKER_ORACLE is not None
    env = _WORKER_ENV
    oracle = _WORKER_ORACLE
    a_noise = _WORKER_CFG["action_noise"]
    p_rand = _WORKER_CFG["p_random_action"]
    p_lo = _WORKER_CFG["p_stack_min"]
    p_hi = _WORKER_CFG["p_stack_max"]

    rng = np.random.default_rng(int(ep_seed))
    np.random.seed(int(ep_seed) & 0x7FFFFFFF)
    p_stack = float(rng.uniform(p_lo, p_hi)) if p_hi > p_lo else float(p_lo)
    ob, info = env.reset(seed=int(ep_seed))
    oracle.reset(ob, info)

    obs_dim = int(ob.shape[0])
    act_dim = int(env.action_space.shape[0])
    ep_obs = np.empty((max_steps + 1, obs_dim), dtype=np.float32)
    ep_act = np.zeros((max_steps + 1, act_dim), dtype=np.float32)
    targets_cycled = 0

    for t in range(max_steps):
        ep_obs[t] = ob
        if rng.random() < p_rand:
            act = rng.uniform(-1.0, 1.0, size=(act_dim,)).astype(np.float32)
        else:
            act = oracle.select_action(ob, info)
            if a_noise > 0.0:
                act = act + rng.normal(0.0, a_noise, size=(act_dim,))
            act = np.clip(act, -1.0, 1.0).astype(np.float32)
        ep_act[t] = act
        ob, _, _, _, info = env.step(act)
        if oracle.done:
            targets_cycled += 1
            agent_ob, info = env.set_new_target(return_info=True, p_stack=p_stack)
            oracle.reset(agent_ob, info)

    ep_obs[max_steps] = ob
    return ep_idx, ep_obs, ep_act, targets_cycled


def _compute_split_parity_stats(
    all_obs: np.ndarray,
    all_act: np.ndarray,
    max_steps: int,
    tot_targets: int,
    *,
    noise: float,
    noise_smoothing: float,
    action_noise: float,
    p_random_action: float,
    p_stack_min: float,
    p_stack_max: float,
) -> Dict[str, Any]:
    """Chunked float64 parity summary (zero large float64 copies; exact at 10,000+ episodes)."""
    n_eps = int(all_obs.shape[0])
    act_dim = int(all_act.shape[-1])
    da_sum = np.zeros(act_dim, dtype=np.float64)
    da_cnt = 0
    a_sum = np.zeros(act_dim, dtype=np.float64)
    a_sq = np.zeros(act_dim, dtype=np.float64)
    a_sat = np.zeros(act_dim, dtype=np.float64)
    a_cnt = 0
    eff_z_sum = 0.0
    eff_z_sq = 0.0
    cube_z_sum = 0.0
    cube_z_sq = 0.0
    cube_gt4_cnt = 0
    cube_gt8_cnt = 0
    cube_cnt = 0

    chunk = 250
    for e0 in range(0, n_eps, chunk):
        e1 = min(n_eps, e0 + chunk)
        a_c = all_act[e0:e1, :max_steps, :]
        o_c = all_obs[e0:e1, :max_steps, :]
        n_steps_c = int(a_c.shape[0] * a_c.shape[1])
        if max_steps > 1:
            da_c = np.abs(a_c[:, 1:, :] - a_c[:, :-1, :])
            da_sum += da_c.sum(axis=(0, 1), dtype=np.float64)
            da_cnt += int(da_c.shape[0] * da_c.shape[1])
        a_sum += a_c.sum(axis=(0, 1), dtype=np.float64)
        a_sq += np.square(a_c, dtype=np.float64).sum(axis=(0, 1), dtype=np.float64)
        a_sat += (np.abs(a_c) > 0.99).sum(axis=(0, 1), dtype=np.float64)
        a_cnt += n_steps_c

        ez = o_c[:, :, 14]
        eff_z_sum += float(ez.sum(dtype=np.float64))
        eff_z_sq += float(np.square(ez, dtype=np.float64).sum(dtype=np.float64))

        cz = o_c[:, :, 19:].reshape(-1, 16, 9)[:, :, 2]
        cube_z_sum += float(cz.sum(dtype=np.float64))
        cube_z_sq += float(np.square(cz, dtype=np.float64).sum(dtype=np.float64))
        cube_gt4_cnt += int((cz > 0.40).sum())
        cube_gt8_cnt += int((cz > 0.80).sum())
        cube_cnt += int(cz.size)

    da_mean = da_sum / max(1, da_cnt)
    a_mean = a_sum / max(1, a_cnt)
    a_var = np.maximum(a_sq / max(1, a_cnt) - np.square(a_mean), 0.0)
    a_std = np.sqrt(a_var)
    a_sat_pct = 100.0 * a_sat / max(1, a_cnt)
    eff_z_mean = eff_z_sum / max(1, a_cnt)
    eff_z_std = float(np.sqrt(max(eff_z_sq / max(1, a_cnt) - eff_z_mean * eff_z_mean, 0.0)))
    cube_z_mean = cube_z_sum / max(1, cube_cnt)
    cube_z_std = float(np.sqrt(max(cube_z_sq / max(1, cube_cnt) - cube_z_mean * cube_z_mean, 0.0)))
    pct_stacked = 100.0 * cube_gt4_cnt / max(1, cube_cnt)
    pct_high = 100.0 * cube_gt8_cnt / max(1, cube_cnt)
    return {
        "n_eps": n_eps,
        "max_steps": int(max_steps),
        "transitions": int(n_eps * max_steps),
        "avg_targets_per_ep": round(float(tot_targets) / max(1, n_eps), 3),
        "abs_da_mean_per_dim": [round(float(x), 4) for x in da_mean],
        "abs_da_mean_overall": round(float(da_mean.mean()), 4),
        "act_std_per_dim": [round(float(x), 4) for x in a_std],
        "act_mean_per_dim": [round(float(x), 4) for x in a_mean],
        "act_sat_gt099_pct_per_dim": [round(float(x), 2) for x in a_sat_pct],
        "eff_z_mean_dm": round(float(eff_z_mean), 4),
        "eff_z_std_dm": round(float(eff_z_std), 4),
        "cube_z_mean_dm": round(float(cube_z_mean), 4),
        "cube_z_std_dm": round(float(cube_z_std), 4),
        "pct_cubes_stacked_gt4cm": round(float(pct_stacked), 3),
        "pct_cubes_high_gt8cm": round(float(pct_high), 3),
        "params": {
            "noise": float(noise),
            "noise_smoothing": float(noise_smoothing),
            "action_noise": float(action_noise),
            "p_random_action": float(p_random_action),
            "p_stack_range": [float(p_stack_min), float(p_stack_max)],
            "terminate_at_goal": False,
            "target_switch": "oracle.done_only",
        },
    }


def collect_split(
    out_path: Path,
    n_eps: int,
    max_steps: int,
    base_seed: int,
    workers: int,
    noise: float,
    noise_smoothing: float,
    action_noise: float,
    p_random_action: float,
    p_stack: Optional[float] = None,
    compressed: bool = False,
    p_stack_min: float = 0.0,
    p_stack_max: float = 0.35,
    stats_out: Optional[Dict[str, Any]] = None,
) -> Path:
    t0 = time.time()
    n_eps = int(n_eps)
    max_steps = int(max_steps)
    tp1 = max_steps + 1
    obs_dim = 19 + 16 * 9  # 163
    act_dim = 5
    if p_stack is not None and float(p_stack) >= 0.0:
        ps_lo = ps_hi = float(p_stack)
    else:
        ps_lo, ps_hi = float(p_stack_min), float(p_stack_max)
    if ps_lo < 0.0 or ps_hi > 1.0 or ps_lo > ps_hi:
        raise ValueError(f"Invalid p_stack range [{ps_lo}, {ps_hi}]: must satisfy 0 <= min <= max <= 1.")

    all_obs = np.empty((n_eps, tp1, obs_dim), dtype=np.float32)
    all_act = np.empty((n_eps, tp1, act_dim), dtype=np.float32)
    tasks = [(i, int(base_seed + i), max_steps) for i in range(n_eps)]
    tot_targets = 0
    done = 0

    n_workers = max(1, min(int(workers), n_eps))
    print(
        f"[Cube16 Play Collector] Collecting {n_eps} eps x {max_steps} steps ({n_eps * max_steps:,} transitions) "
        f"with {n_workers} CPU workers (p_stack~U[{ps_lo:.2f},{ps_hi:.2f}]) -> {out_path.name} ...",
        flush=True,
    )
    if n_workers == 1:
        _init_worker(noise, noise_smoothing, action_noise, p_random_action, ps_lo, ps_hi)
        for task in tasks:
            ep_idx, ep_obs, ep_act, n_tgt = _collect_one_episode(task)
            all_obs[ep_idx] = ep_obs
            all_act[ep_idx] = ep_act
            tot_targets += int(n_tgt)
            done += 1
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(noise, noise_smoothing, action_noise, p_random_action, ps_lo, ps_hi),
        ) as pool:
            for ep_idx, ep_obs, ep_act, n_tgt in pool.imap_unordered(_collect_one_episode, tasks, chunksize=4):
                all_obs[ep_idx] = ep_obs
                all_act[ep_idx] = ep_act
                tot_targets += int(n_tgt)
                done += 1
                if done == n_eps or done % max(20, n_eps // 20) == 0:
                    dt = max(time.time() - t0, 1e-3)
                    rate = done / dt
                    eta = (n_eps - done) / max(rate, 1e-6)
                    print(
                        f"  [{out_path.name}] {done}/{n_eps} eps ({100.0 * done / n_eps:5.1f}%) | "
                        f"{rate * 60.0:.1f} eps/min | avg_targets/ep={tot_targets / done:.1f} | ETA={eta / 60.0:.1f}m",
                        flush=True,
                    )

    assert np.isfinite(all_obs).all(), "Non-finite observations detected in Cube16 play dataset!"
    assert np.isfinite(all_act).all(), "Non-finite actions detected in Cube16 play dataset!"

    parity = _compute_split_parity_stats(
        all_obs,
        all_act,
        max_steps,
        tot_targets,
        noise=noise,
        noise_smoothing=noise_smoothing,
        action_noise=action_noise,
        p_random_action=p_random_action,
        p_stack_min=ps_lo,
        p_stack_max=ps_hi,
    )

    flat_obs = all_obs.reshape(n_eps * tp1, obs_dim)
    flat_act = all_act.reshape(n_eps * tp1, act_dim)
    terms = np.zeros((n_eps, tp1), dtype=np.float32)
    terms[:, -1] = 1.0
    valids = np.ones((n_eps, tp1), dtype=np.float32)
    valids[:, -1] = 0.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.npz")
    save_fn = np.savez_compressed if compressed else np.savez
    save_fn(
        tmp_path,
        observations=flat_obs,
        actions=flat_act,
        terminals=terms.reshape(-1),
        valids=valids.reshape(-1),
    )
    os.replace(tmp_path, out_path)
    mb = out_path.stat().st_size / (1024.0 * 1024.0)
    wall_m = (time.time() - t0) / 60.0
    parity["file"] = str(out_path.name)
    parity["size_mb"] = round(mb, 2)
    parity["wall_min"] = round(wall_m, 2)
    parity["finite"] = True
    if stats_out is not None:
        stats_out.update(parity)
    print(
        f"[Cube16 Play Collector] Saved {out_path} ({mb:.1f} MB, {len(flat_obs):,} frames, "
        f"|da|={parity['abs_da_mean_per_dim']}, std(a)={parity['act_std_per_dim']}, "
        f"eff_z={parity['eff_z_mean_dm']:.3f}, cube_z={parity['cube_z_mean_dm']:.3f}, "
        f"stacked={parity['pct_cubes_stacked_gt4cm']:.2f}%, avg_targets/ep={parity['avg_targets_per_ep']:.2f}, "
        f"wall={wall_m:.2f}m).",
        flush=True,
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Collect undirected scripted-play OGBench dataset for 16-Cube.")
    p.add_argument("--out-dir", type=str, required=True, help="Directory to write cube-hexadecuple-play-v0[.npz / -val.npz]")
    p.add_argument("--train-eps", type=int, default=10000, help="Number of train play episodes (10000 x 1000 = 10M transitions)")
    p.add_argument("--val-eps", type=int, default=100, help="Number of validation play episodes")
    p.add_argument("--max-steps", type=int, default=1000, help="Steps per play episode (official OGBench = 1000)")
    p.add_argument("--workers", type=int, default=0, help="CPU worker processes (0 = all available cores)")
    p.add_argument("--seed", type=int, default=16000, help="Base seed for train episodes (val uses seed + 1_000_000)")
    p.add_argument("--noise", type=float, default=0.10, help="CubePlanOracle temporally-correlated plan noise (official play = 0.1)")
    p.add_argument("--noise-smoothing", type=float, default=0.5, help="CubePlanOracle Gaussian noise smoothing (official play = 0.5)")
    p.add_argument("--action-noise", type=float, default=0.0, help="Extra per-step Gaussian action noise std (official play = 0.0)")
    p.add_argument("--p-random-action", type=float, default=0.0, help="Probability of uniform random action (official play = 0.0)")
    p.add_argument("--p-stack-min", type=float, default=0.0, help="Per-episode min stack prob (official octuple = 0.0)")
    p.add_argument("--p-stack-max", type=float, default=0.35, help="Per-episode max stack prob (official octuple = 0.35)")
    p.add_argument("--p-stack", type=float, default=-1.0, help="Optional fixed p_stack override (>=0 overrides [p_stack_min, p_stack_max])")
    p.add_argument("--parity-out", type=str, default="", help="Optional path to write JSON parity summary (e.g. cube16_dataset_parity.json)")
    p.add_argument("--compressed", action="store_true", help="Write compressed .npz (smaller disk, slower save)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    n_workers = int(args.workers) if int(args.workers) > 0 else max(1, (os.cpu_count() or 4))
    p_stack_ov = float(args.p_stack) if float(args.p_stack) >= 0.0 else None

    tr_p = out_dir / "cube-hexadecuple-play-v0.npz"
    va_p = out_dir / "cube-hexadecuple-play-v0-val.npz"
    tr_stats: Dict[str, Any] = {}
    va_stats: Dict[str, Any] = {}
    if args.train_eps > 0:
        collect_split(
            tr_p,
            n_eps=args.train_eps,
            max_steps=args.max_steps,
            base_seed=args.seed,
            workers=n_workers,
            noise=args.noise,
            noise_smoothing=args.noise_smoothing,
            action_noise=args.action_noise,
            p_random_action=args.p_random_action,
            p_stack=p_stack_ov,
            p_stack_min=args.p_stack_min,
            p_stack_max=args.p_stack_max,
            compressed=args.compressed,
            stats_out=tr_stats,
        )
    if args.val_eps > 0:
        collect_split(
            va_p,
            n_eps=args.val_eps,
            max_steps=args.max_steps,
            base_seed=args.seed + 1_000_000,
            workers=n_workers,
            noise=args.noise,
            noise_smoothing=args.noise_smoothing,
            action_noise=args.action_noise,
            p_random_action=args.p_random_action,
            p_stack=p_stack_ov,
            p_stack_min=args.p_stack_min,
            p_stack_max=args.p_stack_max,
            compressed=args.compressed,
            stats_out=va_stats,
        )
    if str(args.parity_out or "").strip():
        po = Path(args.parity_out)
        po.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "collector": "w0.envs.collect_cube16_play",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "train": tr_stats,
            "val": va_stats,
        }
        tmp_j = po.with_name(f".{po.name}.{os.getpid()}.tmp")
        tmp_j.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_j, po)
        print(f"[Cube16 Play Collector] Wrote parity summary -> {po}", flush=True)


if __name__ == "__main__":
    main()
