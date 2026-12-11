"""12-Cube extension of official OGBench CubeEnv (4.0 cm official tolerance).

Provides:
- `Cube12Env`: subclasses `ogbench.manipspace.envs.cube_env.CubeEnv` with `num_cubes=12`, inheriting exact
  official MuJoCo physics, `compute_observation()` (`19 + 12*9 = 127`-d), and `_compute_successes()` (`<= 0.04 m` L2).
- `build_cube12_tasks()`: 5 evaluation tasks (`T1-T5`, collision-free `>= 6.2 cm` spacing,
  strictly inside official reach bounds `[0.30, 0.55] x [-0.30, 0.30]`, `0/12` initially matched on `T2-T5`
  even after worst-case `+-1.0 cm` reset jitter, `0` init/goal gravity topples):
    * T1 (`task1_quad_pnp_12c`): 4 displaced cubes amid 8 stationary moving to unoccupied targets (`8/12 -> 12/12`)
    * T2 (`task2_full_scramble_12c`): full 12-cube flat scramble (`0/12 -> 12/12` into 3x4 grid)
    * T3 (`task3_tight_3x4_rearrange_12c`): tight 3x4 full derangement (`0/12 -> 12/12`, all 12 cells occupied)
    * T4 (`task4_mixed_stacks_12c`): 12 flat scatter -> 3 two-cube towers + 6 flat cubes (`0/12 -> 12/12`)
    * T5 (`task5_full_scramble_stacks_12c`): 12 flat grid -> 6 two-cube towers (`0/12 -> 12/12`, `max_steps=2500`)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from ogbench.manipspace.envs.cube_env import CubeEnv
from ogbench.manipspace.envs.manipspace_env import ManipSpaceEnv

try:
    from .cube16_env import EXTENDED_CUBE_COLORS, EXTENDED_SUCCESS_COLORS, _assign_far_derangement
except ImportError:
    from cube16_env import EXTENDED_CUBE_COLORS, EXTENDED_SUCCESS_COLORS, _assign_far_derangement

CUBE12_ENV_NAME = "cube-duodecuple-play-v0"
CUBE12_MAX_STEPS = 2500


def _grid3x4(
    x0: float = 0.335,
    x1: float = 0.515,
    y0: float = -0.195,
    y1: float = 0.195,
    z: float = 0.02,
) -> np.ndarray:
    xs = np.linspace(x0, x1, 3)
    ys = np.linspace(y0, y1, 4)
    return np.asarray([[float(x), float(y), float(z)] for x in xs for y in ys], dtype=np.float64)


def _deterministic_scatter_12(seed: int = 1202, min_dist: float = 0.068) -> np.ndarray:
    """Deterministic collision-free 12-cube flat scatter inside official OGBench reach bounds."""
    rng = np.random.default_rng(int(seed))
    pts: List[np.ndarray] = []
    while len(pts) < 12:
        cand = np.array([rng.uniform(0.320, 0.530), rng.uniform(-0.240, 0.240), 0.02], dtype=np.float64)
        if all(float(np.linalg.norm(cand[:2] - p[:2])) >= float(min_dist) for p in pts):
            pts.append(cand)
    return np.asarray(pts, dtype=np.float64)


def build_cube12_tasks() -> List[Dict[str, Any]]:
    """Build the 5 12-Cube tasks (`T1-T5`, collision-free `>= 6.2 cm`, official bounds)."""
    g_std = _grid3x4(0.335, 0.515, -0.195, 0.195)

    # T1: 4 displaced cubes amid 8 stationary moving to unoccupied spots (dx=6.67cm, dy>=13.0cm; 8/12 -> 12/12)
    xs_t1 = np.linspace(0.325, 0.525, 4)
    ys_mid = np.array([-0.085, 0.085], dtype=np.float64)
    static_8 = np.asarray([[float(x), float(y), 0.02] for x in xs_t1 for y in ys_mid], dtype=np.float64)
    left_4 = np.asarray([[float(x), -0.215, 0.02] for x in xs_t1], dtype=np.float64)
    right_4 = np.asarray([[float(x), 0.215, 0.02] for x in xs_t1], dtype=np.float64)
    t1_init = np.vstack([static_8, left_4])
    t1_goal = np.vstack([static_8, right_4])

    # T2: Full 12-cube flat scramble (0/12 initially matched -> 3x4 grid, all 12 displaced >= 9.5 cm nominal)
    t2_init = _deterministic_scatter_12(seed=1202, min_dist=0.068)
    t2_goal = _assign_far_derangement(t2_init, g_std, min_disp=0.095)

    # T3: Tight 3x4 full derangement (dx=7.0cm, dy=10.0cm; 0/12 initially matched, all 12 cells occupied)
    g_tight = _grid3x4(0.355, 0.495, -0.150, 0.150)
    perm_t3 = [((r + 1) % 3) * 4 + ((c + 2) % 4) for r in range(3) for c in range(4)]
    t3_init = g_tight.copy()
    t3_goal = g_tight[perm_t3].copy()

    # T4: Mixed 2-high towers + flat (12 flat scatter -> 3 two-cube towers + 6 flat cubes on 3x3 base grid;
    #     base spacing dx=8.0cm, dy=18.0cm >= 6.2cm; flat init guarantees 0 spontaneous jitter topples; 0/12 init)
    t4_init = _deterministic_scatter_12(seed=1204, min_dist=0.068)
    tower_xy_goal = np.array([[0.345, -0.180], [0.425, 0.000], [0.505, 0.180]], dtype=np.float64)
    flat_xy_goal = np.array(
        [
            [0.345, 0.000],
            [0.345, 0.180],
            [0.425, -0.180],
            [0.425, 0.180],
            [0.505, -0.180],
            [0.505, 0.000],
        ],
        dtype=np.float64,
    )
    t4_goal_raw = np.vstack(
        [
            np.array([[x, y, z] for x, y in tower_xy_goal for z in (0.02, 0.06)], dtype=np.float64),
            np.array([[x, y, 0.02] for x, y in flat_xy_goal], dtype=np.float64),
        ]
    )
    t4_goal = _assign_far_derangement(t4_init, t4_goal_raw, min_disp=0.095)

    # T5: Full scramble + stacks (12 flat 3x4 grid -> 6 two-cube towers; dx=14.5cm, dy=18.0cm; 0/12 init)
    st6_xy = np.array(
        [[x, y] for x in (0.355, 0.500) for y in (-0.180, 0.000, 0.180)],
        dtype=np.float64,
    )
    st6_goal_raw = np.array([[x, y, z] for x, y in st6_xy for z in (0.02, 0.06)], dtype=np.float64)
    t5_init = g_std.copy()
    t5_goal = _assign_far_derangement(t5_init, st6_goal_raw, min_disp=0.095)

    return [
        {"task_name": "task1_quad_pnp_12c", "init_xyzs": t1_init, "goal_xyzs": t1_goal},
        {"task_name": "task2_full_scramble_12c", "init_xyzs": t2_init, "goal_xyzs": t2_goal},
        {"task_name": "task3_tight_3x4_rearrange_12c", "init_xyzs": t3_init, "goal_xyzs": t3_goal},
        {"task_name": "task4_mixed_stacks_12c", "init_xyzs": t4_init, "goal_xyzs": t4_goal},
        {"task_name": "task5_full_scramble_stacks_12c", "init_xyzs": t5_init, "goal_xyzs": t5_goal},
    ]


class Cube12Env(CubeEnv):
    """12-cube extension of official OGBench `CubeEnv` (exact 4.0 cm tolerance)."""

    def __init__(
        self,
        custom_task_infos: Optional[List[Dict[str, Any]]] = None,
        permute_blocks: bool = True,
        **kwargs: Any,
    ):
        self._env_type = "duodecuple"
        self._permute_blocks = bool(permute_blocks)
        self._num_cubes = 12
        self._custom_task_infos = custom_task_infos if custom_task_infos is not None else build_cube12_tasks()
        ManipSpaceEnv.__init__(self, **kwargs)
        self._cube_colors = EXTENDED_CUBE_COLORS[:12].copy()
        self._cube_success_colors = EXTENDED_SUCCESS_COLORS[:12].copy()
        self._target_task = "cube"
        self._target_block = 0

    def set_tasks(self):
        self.task_infos = [
            {
                "task_name": str(t["task_name"]),
                "init_xyzs": np.asarray(t["init_xyzs"], dtype=np.float64).copy(),
                "goal_xyzs": np.asarray(t["goal_xyzs"], dtype=np.float64).copy(),
            }
            for t in self._custom_task_infos
        ]
        if self._reward_task_id == 0:
            self._reward_task_id = 1


def make_cube12_env(
    mode: str = "task",
    max_episode_steps: int = CUBE12_MAX_STEPS,
    custom_task_infos: Optional[List[Dict[str, Any]]] = None,
    ob_type: str = "states",
    **kwargs: Any,
) -> gym.Env:
    """Create a `TimeLimit`-wrapped 12-cube OGBench environment."""
    env = Cube12Env(
        custom_task_infos=custom_task_infos,
        mode=mode,
        ob_type=ob_type,
        **kwargs,
    )
    return gym.wrappers.TimeLimit(env, max_episode_steps=int(max_episode_steps))
