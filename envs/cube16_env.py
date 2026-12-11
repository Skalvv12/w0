"""16-Cube extension of official OGBench CubeEnv (4.0 cm official tolerance).

Provides:
- `Cube16Env`: subclasses `ogbench.manipspace.envs.cube_env.CubeEnv` with `num_cubes=16`, inheriting exact
  official MuJoCo physics, `compute_observation()` (`19 + 16*9 = 163`-d), `_compute_successes()` (`<= 0.04 m` L2),
  and `set_new_target(p_stack=0.5)` undirected scripted play target generation.
- `build_cube16_tasks()`: 5 evaluation tasks (`T1-T5`, collision-free `>= 6.2 cm` spacing):
    * T1 (`task1_quad_pnp_16c`): 4 displaced cubes amid 12 stationary (warm-up)
    * T2 (`task2_full_scramble_16c`): full 16-cube flat scramble (`0/16 -> 16/16` into 4x4 grid)
    * T3 (`task3_tight_4x4_rearrange_16c`): tight 4x4 full derangement (`0/16 -> 16/16`, all 16 cells occupied)
    * T4 (`task4_stacks_amid_16c`): 4 two-cube towers + 8 flat cubes rearranged & re-stacked (`0/16 -> 16/16`)
    * T5 (`task5_full_scramble_stacks_16c`): 16 flat cubes -> 8 two-cube towers (`0/16 -> 16/16`, `max_steps=3000`)
- `build_cube16_smiley_task()`: collision-free (`min_dist >= 5.8 cm`) right-side-up 16-cube smiley face
  on OGBench's `front` camera (`0/16 -> 16/16` from irregular scatter).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np
from ogbench.manipspace import lie
from ogbench.manipspace.envs.cube_env import CubeEnv
from ogbench.manipspace.envs.manipspace_env import ManipSpaceEnv

CUBE16_ENV_NAME = "cube-hexadecuple-play-v0"
CUBE16_MAX_STEPS = 3000

EXTENDED_CUBE_COLORS = np.array(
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
EXTENDED_SUCCESS_COLORS = np.clip(
    EXTENDED_CUBE_COLORS * 0.55 + np.array([0.45, 0.45, 0.45, 0.45]),
    0.0,
    1.0,
)
EXTENDED_SUCCESS_COLORS[:, 3] = 1.0


def _grid4x4(
    x0: float = 0.320,
    x1: float = 0.530,
    y0: float = -0.195,
    y1: float = 0.195,
    z: float = 0.02,
) -> np.ndarray:
    xs = np.linspace(x0, x1, 4)
    ys = np.linspace(y0, y1, 4)
    return np.asarray([[float(x), float(y), float(z)] for x in xs for y in ys], dtype=np.float64)


def _deterministic_scatter_16(seed: int = 1602, min_dist: float = 0.062) -> np.ndarray:
    """Deterministic collision-free 16-cube flat scatter inside official OGBench reach bounds."""
    rng = np.random.default_rng(int(seed))
    pts: List[np.ndarray] = []
    while len(pts) < 16:
        cand = np.array([rng.uniform(0.315, 0.535), rng.uniform(-0.245, 0.245), 0.02], dtype=np.float64)
        if all(float(np.linalg.norm(cand[:2] - p[:2])) >= float(min_dist) for p in pts):
            pts.append(cand)
    return np.asarray(pts, dtype=np.float64)


def _assign_far_derangement(init_xyzs: np.ndarray, goal_xyzs: np.ndarray, min_disp: float = 0.08) -> np.ndarray:
    """Permute `goal_xyzs` so every cube starts strictly farther than `min_disp` from its own target (0/16 matched)."""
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


def build_cube16_tasks() -> List[Dict[str, Any]]:
    """Build the 5 16-Cube tasks (`T1-T5`, collision-free `>= 6.2 cm`, official bounds)."""
    g_std = _grid4x4(0.320, 0.530, -0.195, 0.195)

    # T1: 4 displaced cubes amid 12 stationary moving to unoccupied spots (exact parity with official 8c T1; 12/16 -> 16/16)
    xs_t1 = np.linspace(0.320, 0.530, 4)
    ys_mid = np.array([-0.125, 0.0, 0.125], dtype=np.float64)
    static_12 = np.asarray([[float(x), float(y), 0.02] for x in xs_t1 for y in ys_mid], dtype=np.float64)
    left_4 = np.asarray([[float(x), -0.235, 0.02] for x in xs_t1], dtype=np.float64)
    right_4 = np.asarray([[float(x), 0.235, 0.02] for x in xs_t1], dtype=np.float64)
    t1_init = np.vstack([static_12, left_4])
    t1_goal = np.vstack([static_12, right_4])

    # T2: Full 16-cube flat scramble (0/16 initially matched -> 4x4 grid, all 16 moved)
    t2_init = _deterministic_scatter_16(seed=1602, min_dist=0.062)
    t2_goal = _assign_far_derangement(t2_init, g_std, min_disp=0.08)

    # T3: Tight 4x4 rearrangement (dx=6.3cm, dy=10.0cm; 0/16 matched, all 16 cells occupied)
    g_tight = _grid4x4(0.330, 0.519, -0.150, 0.150)
    perm_t3 = [((r + 2) % 4) * 4 + ((c + 1) % 4) for r in range(4) for c in range(4)]
    t3_init = g_tight.copy()
    t3_goal = g_tight[perm_t3].copy()

    # T4: Multi-cube stacks amid 16 (4 two-cube towers + 8 flat cubes -> unstack, shift, & re-stack)
    tower_xy_init = np.array([[0.345, -0.195], [0.345, -0.065], [0.505, 0.065], [0.505, 0.195]], dtype=np.float64)
    flat_xy_init = np.array(
        [
            [0.345, 0.065],
            [0.345, 0.195],
            [0.425, -0.195],
            [0.425, -0.065],
            [0.425, 0.065],
            [0.425, 0.195],
            [0.505, -0.195],
            [0.505, -0.065],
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
            [0.505, 0.065],
            [0.505, 0.195],
            [0.425, 0.195],
            [0.425, 0.065],
            [0.425, -0.065],
            [0.425, -0.195],
            [0.345, -0.195],
            [0.345, -0.065],
        ],
        dtype=np.float64,
    )
    t4_goal = np.vstack(
        [
            np.array([[x, y, z] for x, y in tower_xy_goal for z in (0.02, 0.06)], dtype=np.float64),
            np.array([[x, y, 0.02] for x, y in flat_xy_goal], dtype=np.float64),
        ]
    )

    # T5: Full scramble + stacks (16 flat cubes -> 8 two-cube towers, 0/16 matched, max_steps=3000)
    st8_xy = np.array(
        [[x, y] for x in (0.355, 0.500) for y in (-0.210, -0.070, 0.070, 0.210)],
        dtype=np.float64,
    )
    st8_goal_raw = np.array([[x, y, z] for x, y in st8_xy for z in (0.02, 0.06)], dtype=np.float64)
    t5_init = g_std.copy()
    t5_goal = np.roll(st8_goal_raw, 8, axis=0)

    return [
        {"task_name": "task1_quad_pnp_16c", "init_xyzs": t1_init, "goal_xyzs": t1_goal},
        {"task_name": "task2_full_scramble_16c", "init_xyzs": t2_init, "goal_xyzs": t2_goal},
        {"task_name": "task3_tight_4x4_rearrange_16c", "init_xyzs": t3_init, "goal_xyzs": t3_goal},
        {"task_name": "task4_stacks_amid_16c", "init_xyzs": t4_init, "goal_xyzs": t4_goal},
        {"task_name": "task5_full_scramble_stacks_16c", "init_xyzs": t5_init, "goal_xyzs": t5_goal},
    ]


def build_cube16_smiley_task(seed: int = 1609) -> Dict[str, Any]:
    """16-cube smiling face (`z=0.02`, `min_dist=5.80 cm`, upright on OGBench `front` cam, `0/16 -> 16/16`)."""
    smiley_goal_raw = np.asarray(
        [
            # Bold 2-cube vertical eyes (4 cubes)
            [0.315, -0.115, 0.02],
            [0.373, -0.115, 0.02],
            [0.315, 0.115, 0.02],
            [0.373, 0.115, 0.02],
            # Center nose (1 cube)
            [0.425, 0.000, 0.02],
            # 11-cube smooth wide smile (11 cubes)
            [0.395, -0.245, 0.02],
            [0.445, -0.215, 0.02],
            [0.482, -0.168, 0.02],
            [0.512, -0.115, 0.02],
            [0.532, -0.058, 0.02],
            [0.540, 0.000, 0.02],
            [0.532, 0.058, 0.02],
            [0.512, 0.115, 0.02],
            [0.482, 0.168, 0.02],
            [0.445, 0.215, 0.02],
            [0.395, 0.245, 0.02],
        ],
        dtype=np.float64,
    )
    init_scatter = _deterministic_scatter_16(seed=seed, min_dist=0.062)
    smiley_goal = _assign_far_derangement(init_scatter, smiley_goal_raw, min_disp=0.08)
    return {
        "task_name": "task_smiley_16c_bold",
        "init_xyzs": init_scatter,
        "goal_xyzs": smiley_goal,
    }


class Cube16Env(CubeEnv):
    """16-cube extension of official OGBench `CubeEnv` (exact 4.0 cm tolerance)."""

    def __init__(
        self,
        custom_task_infos: Optional[List[Dict[str, Any]]] = None,
        permute_blocks: bool = True,
        **kwargs: Any,
    ):
        self._env_type = "hexadecuple"
        self._permute_blocks = bool(permute_blocks)
        self._num_cubes = 16
        self._custom_task_infos = custom_task_infos if custom_task_infos is not None else build_cube16_tasks()
        ManipSpaceEnv.__init__(self, **kwargs)
        self._cube_colors = EXTENDED_CUBE_COLORS.copy()
        self._cube_success_colors = EXTENDED_SUCCESS_COLORS.copy()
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

    def initialize_episode(self):
        if self._mode != "data_collection":
            return super().initialize_episode()

        # Official data_collection init with non-overlapping spawn (>= 4.8 cm) inside
        # official `_object_sampling_bounds` so 16 cubes never spawn intersecting at t=0.
        import mujoco

        for i in range(self._num_cubes):
            for gid in self._cube_geom_ids_list[i]:
                self._model.geom(gid).rgba = self._cube_colors[i]
            for gid in self._cube_target_geom_ids_list[i]:
                self._model.geom(gid).rgba[:3] = self._cube_colors[i, :3]

        self._data.qpos[self._arm_joint_ids] = self._home_qpos
        mujoco.mj_kinematics(self._model, self._data)
        self.initialize_arm()

        placed: List[np.ndarray] = []
        for i in range(self._num_cubes):
            xy = self.np_random.uniform(*self._object_sampling_bounds)
            for _ in range(64):
                if all(float(np.linalg.norm(xy - p)) >= 0.048 for p in placed):
                    break
                xy = self.np_random.uniform(*self._object_sampling_bounds)
            placed.append(np.asarray(xy, dtype=np.float64))
            obj_pos = (float(xy[0]), float(xy[1]), 0.02)
            yaw = float(self.np_random.uniform(0.0, 2.0 * np.pi))
            obj_ori = lie.SO3.from_z_radians(yaw).wxyz.tolist()
            self._data.joint(f"object_joint_{i}").qpos[:3] = obj_pos
            self._data.joint(f"object_joint_{i}").qpos[3:] = obj_ori

        self.set_new_target(return_info=False)
        self.pre_step()
        mujoco.mj_forward(self._model, self._data)
        self.post_step()
        self._success = False


def make_cube16_env(
    mode: str = "task",
    max_episode_steps: int = CUBE16_MAX_STEPS,
    custom_task_infos: Optional[List[Dict[str, Any]]] = None,
    ob_type: str = "states",
    **kwargs: Any,
) -> gym.Env:
    """Create a `TimeLimit`-wrapped 16-cube OGBench environment."""
    env = Cube16Env(
        custom_task_infos=custom_task_infos,
        mode=mode,
        ob_type=ob_type,
        **kwargs,
    )
    return gym.wrappers.TimeLimit(env, max_episode_steps=int(max_episode_steps))
