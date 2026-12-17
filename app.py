"""W0 Public Hugging Face Space: Interactive OGBench Demo & Sandbox.

Pure-CPU client (no local model weights or proprietary internals):
  - Runs unmodified `ogbench==1.2.2` MuJoCo physics (OSMesa CPU rendering).
  - Queries the remote action-only policy endpoint (`POST /v1/reset`, `POST /v1/act`, `POST /v1/puzzle_hint`).
  - Enforces a 3-episode/day IP cap and 150-episode/day global public cap, with silent `X-Access-Token` exemption for configured `REVIEWER_KEYS`.
  - Streams live JPEG frames + official `info["success"]` telemetry over SSE.
  - Supports `W0_DEMO_MOCK=1` for local CPU UI verification.
"""
from __future__ import annotations

import asyncio
import base64
import hmac
import io
import json
import math
import os
import queue
import re
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Set, Tuple

import httpx
import numpy as np
from PIL import Image

from sim_envs import (
    ALLOWED_SANDBOX_N,
    CUBE_HEX_COLORS,
    OFFICIAL_ENVS,
    TABLE_X_MAX,
    TABLE_X_MIN,
    TABLE_Y_MAX,
    TABLE_Y_MIN,
    MockSimEnv,
    apply_pose_jitter,
    count_matched_entities,
    get_cube_preset,
    get_puzzle_preset,
    gf2_min_presses,
    make_custom_puzzle_env,
    make_dynamic_cube_env,
    make_official_env,
    mock_puzzle_hint,
    poke_cube_in_env,
    render_clean_goal_thumbnail,
    sanitize_goal_xyzs,
)

APP_DIR = Path(__file__).resolve().parent
VERIFY_SCRIPT_PATH = APP_DIR / "verify_remote.py"
RESULTS_DATA_PATH = APP_DIR / "results_data.json"

POLICY_API_URL = os.environ.get("POLICY_API_URL", "").strip().rstrip("/")
POLICY_API_KEY = os.environ.get("POLICY_API_KEY", "").strip()
VIDEO_BASE_URL = os.environ.get("VIDEO_BASE_URL", "").strip().rstrip("/")
_VIDEO_DIR_ENV = os.environ.get("VIDEO_DIR", "").strip()
VIDEO_DIR: Optional[Path] = (
    Path(_VIDEO_DIR_ENV).resolve()
    if _VIDEO_DIR_ENV
    else ((APP_DIR / "videos").resolve() if (APP_DIR / "videos").is_dir() else None)
)
DEMO_MOCK = os.environ.get("W0_DEMO_MOCK", "0").strip().lower() in ("1", "true", "yes")
PUBLIC_DAILY_EPISODE_CAP_DEFAULT = 3
PUBLIC_GLOBAL_DAILY_CAP = 150
_RAPID_DUPLICATE_WINDOW_S = 3.0
_V1_MAX_BODY_BYTES = 65536


_IN_PROCESS_POLICY_BACKEND: Optional[Any] = None


def register_policy_backend(backend: Optional[Any]) -> None:
    """Optional runtime hook allowing a host container to bind an in-process policy backend."""
    global _IN_PROCESS_POLICY_BACKEND
    _IN_PROCESS_POLICY_BACKEND = backend


def _get_policy_backend() -> Optional[Any]:
    return _IN_PROCESS_POLICY_BACKEND


def _get_policy_api_url() -> str:
    return (POLICY_API_URL or os.environ.get("POLICY_API_URL", "")).strip().rstrip("/")


def _get_policy_api_key() -> str:
    return (POLICY_API_KEY or os.environ.get("POLICY_API_KEY", "")).strip()


def _is_api_configured() -> bool:
    return bool(_IN_PROCESS_POLICY_BACKEND is not None or _get_policy_api_url())


def _is_egl_mode() -> bool:
    return os.environ.get("MUJOCO_GL", "").strip().lower() == "egl"


def _get_render_width() -> int:
    raw = os.environ.get("W0_RENDER_WIDTH", "").strip()
    if raw:
        try:
            return max(256, min(1920, int(raw)))
        except ValueError:
            pass
    return 1280 if _is_egl_mode() else 448


def _get_render_height() -> int:
    raw = os.environ.get("W0_RENDER_HEIGHT", "").strip()
    if raw:
        try:
            return max(144, min(1080, int(raw)))
        except ValueError:
            pass
    return 720 if _is_egl_mode() else 336


def _get_msaa_samples() -> int:
    raw = os.environ.get("W0_MSAA_SAMPLES", "").strip()
    if raw:
        try:
            return max(0, min(16, int(raw)))
        except ValueError:
            pass
    return 4 if _is_egl_mode() else 0


def _supports_webp() -> bool:
    try:
        from PIL import features

        return bool(features.check("webp"))
    except Exception:
        return False


def _get_frame_format() -> str:
    raw = os.environ.get("W0_FRAME_FORMAT", "").strip().lower()
    if raw in ("webp", "jpeg", "jpg"):
        if raw == "webp" and _supports_webp():
            return "webp"
        if raw in ("jpeg", "jpg"):
            return "jpeg"
    if _is_egl_mode() and _supports_webp():
        return "webp"
    return "jpeg"


def _get_jpeg_quality() -> int:
    for env_key in ("W0_FRAME_QUALITY", "W0_WEBP_QUALITY", "W0_JPEG_QUALITY"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            try:
                return max(50, min(95, int(raw)))
            except ValueError:
                pass
    return 82 if _is_egl_mode() else 78


def _get_render_stride() -> int:
    raw = os.environ.get("W0_RENDER_STRIDE", "").strip()
    if raw:
        try:
            return max(1, min(8, int(raw)))
        except ValueError:
            pass
    return 2 if _is_egl_mode() else 4


def _get_target_fps() -> float:
    raw = os.environ.get("W0_TARGET_FPS", "").strip()
    if raw:
        try:
            return max(5.0, min(60.0, float(raw)))
        except ValueError:
            pass
    return 30.0 if _is_egl_mode() else float(TARGET_STREAM_FPS)


def _get_goal_thumb_size() -> Tuple[int, int]:
    return (320, 180) if _is_egl_mode() else (200, 130)


def _load_results_data() -> Dict[str, Any]:
    if RESULTS_DATA_PATH.is_file():
        try:
            return json.loads(RESULTS_DATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"models": []}


# ---------------------------------------------------------------------------
# Silent Reviewer Auth (`REVIEWER_KEYS` / `X-Access-Token`) & 3-Ep/Day IP Cap
# ---------------------------------------------------------------------------
def _clean_access_token(raw: Optional[str]) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    tok = raw.strip()
    if not tok or len(tok) > 512:
        return None
    if any(ord(ch) <= 32 or ord(ch) >= 127 for ch in tok):
        return None
    return tok


def _parse_reviewer_keys(raw: Optional[str] = None) -> Set[str]:
    text = (os.environ.get("REVIEWER_KEYS", "") if raw is None else raw).strip()
    if not text:
        return set()
    keys: Set[str] = set()
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                for k in parsed.keys():
                    ck = _clean_access_token(str(k))
                    if ck:
                        keys.add(ck)
                return keys
            if isinstance(parsed, list):
                for item in parsed:
                    ck = _clean_access_token(str(item))
                    if ck:
                        keys.add(ck)
                return keys
        except Exception:
            return set()
    for part in text.split(","):
        tok_part = part.strip().split(":", 1)[0].strip()
        ck = _clean_access_token(tok_part)
        if ck:
            keys.add(ck)
    return keys


def _has_configured_reviewer_keys() -> bool:
    return bool(_parse_reviewer_keys())


def _is_valid_reviewer_token(raw_token: Optional[str]) -> bool:
    tok = _clean_access_token(raw_token)
    if tok is None:
        return False
    configured = _parse_reviewer_keys()
    if not configured:
        return False
    matched = False
    for key in configured:
        if hmac.compare_digest(tok, key):
            matched = True
    return matched


def _extract_client_ip(xff_header: Optional[str], fallback_host: Optional[str]) -> str:
    if isinstance(xff_header, str) and xff_header.strip():
        first = xff_header.split(",", 1)[0].strip()
        if first:
            return first[:128]
    if isinstance(fallback_host, str) and fallback_host.strip():
        return fallback_host.strip()[:128]
    return "unknown"


class DailyIPQuotaManager:
    """Thread-safe UTC-daily public episode limiter (default: 3 runs/IP/day and 150 runs/day globally).

    Supports an optional persistent key-value `store` (e.g. `modal.Dict`) so daily public quotas survive
    scale-to-zero container sleeps, with automatic in-memory fallback when running outside Modal or in tests.
    """

    def __init__(
        self,
        default_cap: int = PUBLIC_DAILY_EPISODE_CAP_DEFAULT,
        default_global_cap: int = PUBLIC_GLOBAL_DAILY_CAP,
        store: Optional[Any] = None,
    ) -> None:
        self._default_cap = max(1, int(default_cap))
        self._default_global_cap = max(1, int(default_global_cap))
        self._lock = threading.Lock()
        self._counts: Dict[Tuple[str, str], int] = {}
        self._global_day: str = ""
        self._global_count: int = 0
        self._store: Optional[Any] = store

    def attach_store(self, store: Optional[Any]) -> None:
        """Bind or clear an external persistent dict-like store (e.g. `modal.Dict`)."""
        with self._lock:
            self._store = store

    def _store_get_int(self, key: str, default: int = 0) -> int:
        st = self._store
        if st is None:
            return default
        try:
            val = st.get(key, default) if hasattr(st, "get") else st[key]
            return int(val) if val is not None else default
        except Exception:
            return default

    def _store_put_int(self, key: str, val: int) -> None:
        st = self._store
        if st is None:
            return
        try:
            if hasattr(st, "put"):
                st.put(key, int(val))
            else:
                st[key] = int(val)
        except Exception:
            pass

    def _cap(self) -> int:
        raw = os.environ.get("PUBLIC_DAILY_EPISODE_CAP", "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
        return self._default_cap

    def _global_cap(self) -> int:
        raw = os.environ.get("PUBLIC_GLOBAL_DAILY_CAP", "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
        return self._default_global_cap

    def consume_with_reason(self, client_ip: str) -> Tuple[bool, str]:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        cap = self._cap()
        gcap = self._global_cap()
        ip_norm = client_ip or "unknown"
        g_key = f"global:{today}"
        ip_key = f"ip:{today}:{ip_norm}"
        with self._lock:
            if self._global_day != today:
                self._global_day = today
                self._global_count = 0
                self._counts.clear()
            key = (ip_norm, today)
            cur = max(self._counts.get(key, 0), self._store_get_int(ip_key, 0))
            gcur = max(self._global_count, self._store_get_int(g_key, 0))
            if cur >= cap:
                self._counts[key] = cur
                self._global_count = gcur
                return False, "ip_cap"
            if gcur >= gcap:
                self._counts[key] = cur
                self._global_count = gcur
                return False, "global_cap"
            new_cur = cur + 1
            new_gcur = gcur + 1
            self._counts[key] = new_cur
            self._global_count = new_gcur
            self._store_put_int(ip_key, new_cur)
            self._store_put_int(g_key, new_gcur)
            return True, "ok"

    def consume_if_allowed(self, client_ip: str) -> bool:
        allowed, _ = self.consume_with_reason(client_ip)
        return allowed

    def global_count_today(self) -> int:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        g_key = f"global:{today}"
        with self._lock:
            local_v = self._global_count if self._global_day == today else 0
            return max(local_v, self._store_get_int(g_key, 0))

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._global_day = ""
            self._global_count = 0
            if isinstance(self._store, dict):
                self._store.clear()


DAILY_QUOTA = DailyIPQuotaManager(default_cap=PUBLIC_DAILY_EPISODE_CAP_DEFAULT, default_global_cap=PUBLIC_GLOBAL_DAILY_CAP)


VIDEO_GALLERY: List[Dict[str, str]] = [
    # Highlights (12)
    {"id": "W0_launch_master", "cat": "xlaunch", "cat_label": "Highlight", "badge": "OVERVIEW", "badge_cls": "vbadge-blue", "file": "x_launch/W0_launch_master.mp4", "poster": "posters/W0_launch_master_poster.jpg", "title": "W0 Overview", "meta": "12-cube zero-shot smiley, undirected scripted play, official 4-Cube, 8-Cube, and 4x6 benchmarks, zero-shot builds, 16-cube full scramble, and 10 consecutive 8-cube runs."},
    {"id": "W0_post1_showcase", "cat": "xlaunch", "cat_label": "Highlight", "badge": "SHOWCASE", "badge_cls": "vbadge-blue", "file": "x_launch/W0_post1_showcase.mp4", "title": "W0 Capabilities Showcase", "meta": "12-cube smiley, official 4-Cube / 8-Cube / 4x6 benchmarks, zero-shot builds, mid-task poke, and custom 16-cube runs."},
    {"id": "W0_post2_credibility", "cat": "xlaunch", "cat_label": "Highlight", "badge": "BENCHMARKS", "badge_cls": "vbadge-blue", "file": "x_launch/W0_post2_credibility.mp4", "title": "From Scripted Play to 8-Seed Results", "meta": "Undirected scripted play training data, official tasks, 10 sequential 8-cube runs (7/10), white planning trails, and scorecard."},
    {"id": "W0_x_post1", "cat": "xlaunch", "cat_label": "Highlight", "badge": "COMPACT REEL", "badge_cls": "vbadge-blue", "file": "x_launch/W0_x_post1.mp4", "title": "W0 Compact Overview", "meta": "12-cube smiley, official 4-Cube / 8-Cube / 4x6 tasks, 10 sequential 8-cube runs (7/10), zero-shot structures, and mid-task poke."},
    {"id": "W0_hero_reel", "cat": "xlaunch", "cat_label": "Highlight", "badge": "OVERVIEW REEL", "badge_cls": "vbadge-blue", "file": "x_launch/W0_hero_reel.mp4", "title": "W0 Overview Reel", "meta": "Zero-shot builds, undirected scripted play training data, official OGBench tasks, and 16-cube scaling."},
    {"id": "W0_planning_trails", "cat": "xlaunch", "cat_label": "Highlight", "badge": "PLAN TRAILS", "badge_cls": "vbadge-teal", "file": "x_launch/W0_planning_trails.mp4", "title": "Planning Trails", "meta": "Candidate futures evaluated at each planning step. Brighter trails reflect higher model confidence."},
    {"id": "X06", "cat": "xlaunch", "cat_label": "Highlight", "badge": "BENCHMARKS", "badge_cls": "vbadge-blue", "file": "x_launch/X06_official_benchmark_showcase.mp4", "title": "Official Benchmark Showcase", "meta": "4-Cube, 8-Cube, and 4x6 Lights-Out rollouts trained from 5M steps of undirected play."},
    {"id": "X07", "cat": "xlaunch", "cat_label": "Highlight", "badge": "FAILURE MODES", "badge_cls": "vbadge-amber", "file": "x_launch/X07_failure_modes_breakdown.mp4", "title": "Four Failure Modes Breakdown", "meta": "Summary of the 113 failures across 1,200 official episodes: bumps, timeouts, blocked swaps, and stalls."},
    {"id": "X04", "cat": "xlaunch", "cat_label": "Highlight", "badge": "HIGHLIGHT", "badge_cls": "vbadge-blue", "file": "x_launch/X04_random_play_to_mastery.mp4", "title": "From Scripted Play to Unseen Builds", "meta": "12-cube smiley, undirected scripted play, 3D brick pyramid, and mid-task poke recovery."},
    {"id": "X01", "cat": "xlaunch", "cat_label": "Highlight", "badge": "SHOWCASE", "badge_cls": "vbadge-blue", "file": "x_launch/X01_hero_sizzle_50s.mp4", "title": "Full Capabilities Showcase", "meta": "12-cube smiley, multi-tower stacking, 24-move Lights-Out, and poke recovery."},
    {"id": "X03", "cat": "xlaunch", "cat_label": "Highlight", "badge": "4-WAY SPLIT", "badge_cls": "vbadge-teal", "file": "x_launch/X03_zeroshot_generalization_2x2_grid.mp4", "title": "Four Unseen Shapes Side by Side", "meta": "12-cube smiley, twin 3-cube towers, 3D staircase, and 4x6 smiley."},
    {"id": "X02", "cat": "xlaunch", "cat_label": "Highlight", "badge": "7 PASS · 3 FAIL", "badge_cls": "vbadge-amber", "file": "x_launch/X02_credibility_grid_and_failure.mp4", "title": "Sequential Runs & Missed Grasp", "meta": "10 sequential 8-cube test runs (7 solved, 3 failed) alongside a missed-grasp case."},
    # Zero-Shot & 3D Prototype (10)
    {"id": "28", "cat": "zeroshot", "cat_label": "3D Prototype", "badge": "3D POINT CLOUD", "badge_cls": "vbadge-blue", "file": "28_raw_3d_rgbd_4cube_720p.mp4", "title": "Single-Camera 3D Point-Cloud Prototype", "meta": "Operates on single-camera 3D foreground point clouds and proprioception without object state vectors."},
    {"id": "12", "cat": "zeroshot", "cat_label": "Generalization", "badge": "12 CUBES", "badge_cls": "vbadge-teal", "file": "12_zeroshot_smiley_12cube_60fps.mp4", "title": "12-Cube Smiley", "meta": "Frozen 8-cube weights arranging 12 blocks into an unseen smiling face."},
    {"id": "27", "cat": "zeroshot", "cat_label": "Generalization", "badge": "3D PYRAMID", "badge_cls": "vbadge-teal", "file": "27_zeroshot_8cube_brick_pyramid_60fps.mp4", "title": "Brick Pyramid", "meta": "Three-tier stepped brick pyramid built directly from the frozen 8-cube weights."},
    {"id": "08", "cat": "zeroshot", "cat_label": "Generalization", "badge": "MID-TASK POKE", "badge_cls": "vbadge-teal", "file": "08_handpoke_recovery_8cube_60fps.mp4", "title": "Mid-Task Poke Recovery", "meta": "A placed cube is pushed 15 cm away mid-run; the arm detects the shift and returns it."},
    {"id": "11", "cat": "zeroshot", "cat_label": "Generalization", "badge": "8 CUBES", "badge_cls": "vbadge-teal", "file": "11_zeroshot_smiley_8cube_60fps.mp4", "title": "8-Cube Smiley", "meta": "Assembles an 8-cube smiling face from a scattered tabletop."},
    {"id": "16", "cat": "zeroshot", "cat_label": "Generalization", "badge": "TWIN TOWERS", "badge_cls": "vbadge-teal", "file": "16_zeroshot_8cube_twin_3towers_60fps.mp4", "title": "Twin Towers", "meta": "Stacks two three-cube towers taller than any stack in training."},
    {"id": "17", "cat": "zeroshot", "cat_label": "Generalization", "badge": "STAIRCASE", "badge_cls": "vbadge-teal", "file": "17_zeroshot_8cube_staircase_3221_60fps.mp4", "title": "Stepped 3D Staircase", "meta": "Constructs an unseen 3-2-2-1 stepped staircase from scattered blocks."},
    {"id": "07", "cat": "zeroshot", "cat_label": "Generalization", "badge": "10 CUBES", "badge_cls": "vbadge-teal", "file": "07_zeroshot_10cube_60fps.mp4", "title": "10 Cubes (Frozen 8-Cube Weights)", "meta": "Frozen 8-cube model solving a 10-cube arrangement directly."},
    {"id": "14", "cat": "zeroshot", "cat_label": "Generalization", "badge": "12 CUBES", "badge_cls": "vbadge-teal", "file": "14_zeroshot_12cube_60fps.mp4", "title": "12 Cubes (Frozen 8-Cube Weights)", "meta": "Frozen 8-cube model solving a 12-cube arrangement directly."},
    {"id": "15", "cat": "zeroshot", "cat_label": "Generalization", "badge": "16 CUBES (2×)", "badge_cls": "vbadge-teal", "file": "15_zeroshot_16cube_60fps.mp4", "title": "16 Cubes (Frozen 8-Cube Weights)", "meta": "Frozen 8-cube weights applied directly to double the training object count."},
    # Core Tasks & Training Data (19: 00 + 39..41 scripted play + all 15 Official Tasks T1-T5 across 4-Cube, 8-Cube, 4x6)
    {"id": "00", "cat": "official", "cat_label": "Training Data", "badge": "SCRIPTED PLAY", "badge_cls": "vbadge-blue", "file": "00_raw_random_play_8cube_60fps.mp4", "title": "Training Data: Undirected Scripted Play", "meta": "Undirected exploration data with no goals, demonstrations, or task rewards."},
    {"id": "39", "cat": "official", "cat_label": "Training Data", "badge": "4-CUBE PLAY", "badge_cls": "vbadge-blue", "file": "39_random_play_4cube_15s.mp4", "title": "4-Cube Scripted Play (15s)", "meta": "Multiple undirected 4-cube play episodes sped up from the official offline dataset."},
    {"id": "40", "cat": "official", "cat_label": "Training Data", "badge": "8-CUBE PLAY", "badge_cls": "vbadge-blue", "file": "40_random_play_8cube_15s.mp4", "title": "8-Cube Scripted Play (15s)", "meta": "Multiple undirected 8-cube play episodes sped up: undirected picks, drops, and toppled stacks."},
    {"id": "41", "cat": "official", "cat_label": "Training Data", "badge": "4×6 PLAY", "badge_cls": "vbadge-blue", "file": "41_random_play_puzzle4x6_15s.mp4", "title": "4×6 Scripted Play (15s)", "meta": "Multiple undirected 4×6 Lights-Out button-pressing episodes with no puzzle rules or solver."},
    {"id": "32", "cat": "official", "cat_label": "Official Task", "badge": "4-CUBE · T1", "badge_cls": "vbadge-green", "file": "32_4cube_T1_60fps.mp4", "title": "4-Cube · Task 1", "meta": "Official OGBench Task 1: single-block placement on the 4-cube tabletop."},
    {"id": "33", "cat": "official", "cat_label": "Official Task", "badge": "4-CUBE · T2", "badge_cls": "vbadge-green", "file": "33_4cube_T2_60fps.mp4", "title": "4-Cube · Task 2", "meta": "Official OGBench Task 2: two-block goal placement."},
    {"id": "34", "cat": "official", "cat_label": "Official Task", "badge": "4-CUBE · T3", "badge_cls": "vbadge-green", "file": "34_4cube_T3_60fps.mp4", "title": "4-Cube · Task 3", "meta": "Official OGBench Task 3: three-block rearrangement with neighbor clearance."},
    {"id": "01", "cat": "official", "cat_label": "Official Task", "badge": "4-CUBE · T4", "badge_cls": "vbadge-green", "file": "01_4cube_rearrangement_60fps.mp4", "title": "4-Cube · Task 4", "meta": "Official OGBench Task 4: moving all four scattered blocks to target positions."},
    {"id": "02", "cat": "official", "cat_label": "Official Task", "badge": "4-CUBE · T5", "badge_cls": "vbadge-green", "file": "02_4cube_stacking_60fps.mp4", "title": "4-Cube · Task 5", "meta": "Official OGBench Task 5: stacking blocks into vertical towers."},
    {"id": "35", "cat": "official", "cat_label": "Official Task", "badge": "8-CUBE · T1", "badge_cls": "vbadge-green", "file": "35_8cube_T1_60fps.mp4", "title": "8-Cube · Task 1", "meta": "Official OGBench Task 1: single-block placement on the 8-cube tabletop."},
    {"id": "18", "cat": "official", "cat_label": "Official Task", "badge": "8-CUBE · T2", "badge_cls": "vbadge-green", "file": "18_8cube_T2_rearrangement_60fps.mp4", "title": "8-Cube · Task 2", "meta": "Official OGBench Task 2: full eight-block tabletop rearrangement."},
    {"id": "19", "cat": "official", "cat_label": "Official Task", "badge": "8-CUBE · T3", "badge_cls": "vbadge-green", "file": "19_8cube_T3_rearrangement_60fps.mp4", "title": "8-Cube · Task 3", "meta": "Official OGBench Task 3: clearing occupied target slots and swapping eight cubes."},
    {"id": "03", "cat": "official", "cat_label": "Official Task", "badge": "8-CUBE · T4", "badge_cls": "vbadge-green", "file": "03_8cube_T4_rearrangement_60fps.mp4", "title": "8-Cube · Task 4", "meta": "Official OGBench Task 4: dense multi-step eight-block rearrangement."},
    {"id": "04", "cat": "official", "cat_label": "Official Task", "badge": "8-CUBE · T5", "badge_cls": "vbadge-green", "file": "04_8cube_T5_stacking_60fps.mp4", "title": "8-Cube · Task 5", "meta": "Official OGBench Task 5: multi-tower vertical stacking across eight blocks."},
    {"id": "36", "cat": "official", "cat_label": "Official Task", "badge": "4×6 · T1", "badge_cls": "vbadge-green", "file": "36_puzzle4x6_T1_60fps.mp4", "title": "4×6 Lights-Out · Task 1", "meta": "Official OGBench Task 1 solved in 6 optimal switch presses."},
    {"id": "37", "cat": "official", "cat_label": "Official Task", "badge": "4×6 · T2", "badge_cls": "vbadge-green", "file": "37_puzzle4x6_T2_60fps.mp4", "title": "4×6 Lights-Out · Task 2", "meta": "Official OGBench Task 2 solved in 8 optimal switch presses."},
    {"id": "38", "cat": "official", "cat_label": "Official Task", "badge": "4×6 · T3", "badge_cls": "vbadge-green", "file": "38_puzzle4x6_T3_60fps.mp4", "title": "4×6 Lights-Out · Task 3", "meta": "Official OGBench Task 3 solved in 12 optimal switch presses."},
    {"id": "05", "cat": "official", "cat_label": "Official Task", "badge": "4×6 · T4", "badge_cls": "vbadge-green", "file": "05_puzzle4x6_T4_16press_60fps.mp4", "title": "4×6 Lights-Out · Task 4", "meta": "Official OGBench Task 4 solved in 16 optimal switch presses."},
    {"id": "06", "cat": "official", "cat_label": "Official Task", "badge": "4×6 · T5", "badge_cls": "vbadge-green", "file": "06_puzzle4x6_T5_24press_60fps.mp4", "title": "4×6 Lights-Out · Task 5", "meta": "Official OGBench Task 5 solved at the maximum 24-move depth."},
    # Limits, 16-Cube Extension & Failures (10)
    {"id": "20", "cat": "limits", "cat_label": "16-Cube Extension", "badge": "16 / 16", "badge_cls": "vbadge-blue", "file": "20_16cube_full_scramble_T2_60fps.mp4", "title": "16-Cube Full Scramble", "meta": "16-cube model (fine-tuned from the 8-Cube checkpoint on 10M 16-Cube steps, outside official OGBench) solving a 16-block scramble."},
    {"id": "22", "cat": "limits", "cat_label": "16-Cube Extension", "badge": "16 / 16", "badge_cls": "vbadge-blue", "file": "22_16cube_procedural_unseen_60fps.mp4", "title": "16-Cube Unseen Layout", "meta": "Full 16-cube rearrangement on a randomized unseen flat goal."},
    {"id": "21", "cat": "limits", "cat_label": "16-Cube Extension", "badge": "13 / 16 PARTIAL", "badge_cls": "vbadge-amber", "file": "21_16cube_8towers_T5_60fps.mp4", "title": "16-Cube Eight-Tower Stacking (Partial)", "meta": "Places 13 of 16 blocks before hitting the step limit."},
    {"id": "09", "cat": "limits", "cat_label": "Evaluation Grid", "badge": "7 PASS · 3 FAIL", "badge_cls": "vbadge-amber", "file": "09_grid_10ep_blindseed_8cube_PASS_FAIL_60fps.mp4", "title": "10 Episodes on 8-Cube (Seed 1279456)", "meta": "Unedited sequential test episodes shown side by side: 7 passed, 3 failed."},
    {"id": "10", "cat": "limits", "cat_label": "Failure Mode", "badge": "ORIENTATION", "badge_cls": "vbadge-red", "file": "10_honest_failure_4cube_T4_grasp_miss_60fps.mp4", "title": "Wrong Arm Orientation & Missed Grasp (4-Cube)", "meta": "Robot repeatedly tries to grab without rotating the gripper, bumping neighbors, drifting off, and missing the pick."},
    {"id": "29", "cat": "limits", "cat_label": "Failure Mode", "badge": "CLUTTER BUMP", "badge_cls": "vbadge-red", "file": "29_honest_failure_8cube_collateral_60fps.mp4", "title": "Bumping Neighboring Cubes (8-Cube)", "meta": "Arm approaches a tight layout at the wrong wrist angle instead of rotating around obstacles, knocking adjacent or stacked cubes."},
    {"id": "30", "cat": "limits", "cat_label": "Failure Mode", "badge": "ACTION LOOP", "badge_cls": "vbadge-red", "file": "30_honest_failure_8cube_T4_stall_60fps.mp4", "title": "Action Loop & Crowded-Swap Stall (8-Cube)", "meta": "Repeats the same pick-and-drop move or stalls when a target slot is blocked."},
    {"id": "31", "cat": "limits", "cat_label": "Failure Mode", "badge": "STEP LIMIT", "badge_cls": "vbadge-red", "file": "31_honest_failure_puzzle4x6_T5_timeout_60fps.mp4", "title": "Step Limit on 24-Move 4×6", "meta": "Mostly on 24-move Task 5, the robot hits the 1,000-step cap before finishing all presses."},
    {"id": "24", "cat": "limits", "cat_label": "Failure Mode", "badge": "11 / 16", "badge_cls": "vbadge-red", "file": "24_honest_failure_16cube_T3_derangement_720p30.mp4", "title": "16-Cube Clutter Bumps", "meta": "On a densely packed 16-cube table, neighbor bumps stall progress at 11/16."},
    {"id": "25", "cat": "limits", "cat_label": "Failure Mode", "badge": "13 / 16", "badge_cls": "vbadge-red", "file": "25_honest_failure_16cube_proc_13of16_720p30.mp4", "title": "16-Cube Near Miss", "meta": "Reaches 13 of 16 cubes on an unseen layout before crowded contact interrupts."},
]


_ALLOWED_VIDEO_FILES = frozenset(c["file"] for c in VIDEO_GALLERY)


def _resolve_video_base() -> str:
    if VIDEO_BASE_URL:
        return VIDEO_BASE_URL
    if VIDEO_DIR is not None and VIDEO_DIR.is_dir():
        return "/videos"
    return ""


def _safe_video_path(rel_path: str) -> Optional[Path]:
    if VIDEO_DIR is None or not VIDEO_DIR.is_dir():
        return None
    clean = rel_path.lstrip("/")
    if clean not in _ALLOWED_VIDEO_FILES:
        return None
    cand = (VIDEO_DIR / clean).resolve()
    try:
        cand.relative_to(VIDEO_DIR)
    except ValueError:
        return None
    return cand if cand.is_file() else None


def _safe_video_redirect_url(rel_path: str) -> Optional[str]:
    clean = rel_path.lstrip("/")
    if clean not in _ALLOWED_VIDEO_FILES:
        return None
    base = os.environ.get("VIDEO_BASE_URL", VIDEO_BASE_URL).strip().rstrip("/")
    return f"{base}/{clean}" if base else None


MAX_ACTIVE_RUNS = 12
RUN_IDLE_TTL_S = 120.0
TARGET_STREAM_FPS = 24.0


def encode_frame_jpeg_b64(rgb: np.ndarray, quality: int = 78) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_frame_b64(rgb: np.ndarray, *, fmt: Optional[str] = None, quality: int = 82) -> Tuple[str, str]:
    """Encode an RGB uint8 frame as fast WebP (quality=82, method=0) or JPEG; returns `(b64, mime_type)`."""
    use_fmt = (fmt or _get_frame_format()).strip().lower()
    buf = io.BytesIO()
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if use_fmt == "webp":
        try:
            img.save(buf, format="WEBP", quality=int(quality), method=0)
            return base64.b64encode(buf.getvalue()).decode("ascii"), "image/webp"
        except Exception:
            buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


class SafePolicyError(RuntimeError):
    """Sanitized public-safe error message (never contains URLs, tokens, or tracebacks)."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


class RemotePolicyClient:
    """Thin action-only HTTP client matching `POST /v1/reset`, `/v1/act`, `/v1/puzzle_hint`."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        mock: bool = False,
        access_token: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.access_token = _clean_access_token(access_token)
        self.mock = bool(mock)
        self._client: Optional[httpx.Client] = None
        if not self.mock and self.base_url:
            headers = {"Content-Type": "application/json"}
            if self.access_token:
                headers["X-Access-Token"] = self.access_token
            elif self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.Client(base_url=self.base_url, headers=headers, timeout=45.0)

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self._client is None:
            raise SafePolicyError("Remote policy secrets are not configured in this Space.", status_code=503)
        try:
            resp = self._client.post(path, json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code if exc.response is not None else 500
            if code == 429:
                raise SafePolicyError("Rate limit reached. Please wait a few seconds and retry.", status_code=429) from None
            if code in (401, 403):
                raise SafePolicyError("Remote policy authentication failed.", status_code=code) from None
            if code >= 500:
                raise SafePolicyError("Remote policy server is warming up or busy. Please retry shortly.", status_code=502) from None
            raise SafePolicyError("Remote policy rejected the request.", status_code=400) from None
        except httpx.TimeoutException:
            raise SafePolicyError("Remote policy timed out (cold wake may still be finishing). Please retry.", status_code=504) from None
        except httpx.HTTPError:
            raise SafePolicyError("Could not reach remote policy server. Please retry shortly.", status_code=502) from None
        except Exception:
            raise SafePolicyError("Unexpected response from remote policy server.", status_code=502) from None

    def probe_reset(self, session_id: str, model: str) -> bool:
        """Probe remote `POST /v1/reset` with `X-Access-Token` only (no Bearer). Returns True iff 200."""
        if self.mock or self._client is None or not self.access_token:
            return False
        try:
            resp = self._client.post("/v1/reset", json={"session_id": session_id, "model": model})
            return resp.status_code == 200
        except Exception:
            return False

    def reset(self, session_id: str, model: str) -> None:
        if self.mock:
            return
        self._post_json("/v1/reset", {"session_id": session_id, "model": model})

    def puzzle_hint(self, cur_lights: List[int], goal_lights: List[int]) -> Dict[str, Any]:
        if self.mock:
            t0 = time.perf_counter()
            res = mock_puzzle_hint(cur_lights, goal_lights)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0 + 3.2, 1)
            return res
        t0 = time.perf_counter()
        data = self._post_json("/v1/puzzle_hint", {"cur_lights": cur_lights, "goal_lights": goal_lights})
        raw_best = data.get("best_button")
        rankings = data.get("rankings")
        if (
            isinstance(raw_best, bool)
            or not isinstance(raw_best, int)
            or not (0 <= raw_best < 24)
            or not isinstance(rankings, list)
            or len(rankings) != 24
        ):
            raise SafePolicyError("Invalid hint response from remote policy server.")
        clean_ranks: List[float] = []
        for v in rankings:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise SafePolicyError("Invalid hint response from remote policy server.")
            fv = float(v)
            if not math.isfinite(fv):
                raise SafePolicyError("Invalid hint response from remote policy server.")
            clean_ranks.append(round(max(0.0, min(1.0, fv)), 4))
        lat = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"best_button": raw_best, "rankings": clean_ranks, "latency_ms": lat}

    def act(self, session_id: str, model: str, obs: np.ndarray, goal: np.ndarray, step: int) -> Tuple[List[List[float]], float]:
        if self.mock:
            time.sleep(0.012)
            return [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(8)], 8.4
        t0 = time.perf_counter()
        data = self._post_json(
            "/v1/act",
            {
                "session_id": session_id,
                "model": model,
                "obs": np.asarray(obs, dtype=np.float32).tolist(),
                "goal": np.asarray(goal, dtype=np.float32).tolist(),
                "step": int(step),
            },
        )
        lat = float(data.get("latency_ms", (time.perf_counter() - t0) * 1000.0))
        chunk = data.get("action_chunk")
        if not isinstance(chunk, list) or not chunk:
            raise SafePolicyError("Invalid action payload from remote policy server.")
        return chunk, lat

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


@dataclass
class RolloutRun:
    run_id: str
    mode: str
    model: str
    kind: str
    n_entities: int
    max_steps: int
    label: str
    client_ip: str = ""
    charged_public: bool = False
    access_token: Optional[str] = None
    already_reset: bool = False
    created_at: float = field(default_factory=time.time)
    last_touch: float = field(default_factory=time.time)
    stop_event: threading.Event = field(default_factory=threading.Event)
    poke_pending: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    sigma_cm: float = 0.0
    steps_executed: int = 0
    goal_frame_b64: str = ""
    goal_frame_mime: str = "image/jpeg"
    events: "queue.Queue[Optional[Dict[str, Any]]]" = field(default_factory=lambda: queue.Queue(maxsize=128))
    done: bool = False

    def push(self, payload: Dict[str, Any]) -> None:
        self.last_touch = time.time()
        try:
            self.events.put_nowait(payload)
        except queue.Full:
            try:
                self.events.get_nowait()
            except queue.Empty:
                pass
            try:
                self.events.put_nowait(payload)
            except queue.Full:
                pass

    def finish(self) -> None:
        self.done = True
        try:
            self.events.put_nowait(None)
        except queue.Full:
            pass


def _parse_run_spec(params: Dict[str, Any]) -> Dict[str, Any]:
    mode = str(params.get("mode", "official"))
    sigma_cm = float(max(0.0, min(2.0, float(params.get("sigma_cm", 0.0)))))
    int(params.get("seed", 42))

    if mode == "official":
        env_name = str(params.get("env_name", "cube-octuple-play-v0"))
        if env_name not in OFFICIAL_ENVS:
            raise ValueError(f"Unsupported official environment: {env_name}")
        spec = OFFICIAL_ENVS[env_name]
        task_id = max(1, min(int(spec["num_tasks"]), int(params.get("task_id", 1))))
        model = str(spec["model"])
        kind = str(spec["kind"])
        n_entities = int(spec["num_entities"])
        max_steps = int(spec["max_steps"])
        pretty_names = {
            "cube-quadruple-play-v0": "4-Cube Rearrangement",
            "cube-octuple-play-v0": "8-Cube Rearrangement",
            "puzzle-4x6-play-v0": "4×6 Lights-Out",
        }
        label = f"{pretty_names.get(env_name, env_name)} · Task {task_id}"
    elif mode == "cube_sandbox":
        n_entities = int(params.get("n_cubes", 8))
        if n_entities not in ALLOWED_SANDBOX_N:
            raise ValueError("n_cubes must be in {2, 4, 6, 8, 10, 11, 12}")
        model = "8cube"
        kind = "cube"
        max_steps = 1200 if n_entities <= 6 else (1500 if n_entities <= 8 else 2200)
        label = f"Custom {n_entities}-Cube Goal"
    elif mode == "puzzle_sandbox":
        model = "puzzle4x6"
        kind = "puzzle"
        n_entities = 24
        max_steps = 1000
        label = "4×6 Lights-Out Custom Pattern"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return {
        "mode": mode,
        "model": model,
        "kind": kind,
        "n_entities": n_entities,
        "max_steps": max_steps,
        "label": label,
        "sigma_cm": sigma_cm,
    }


class RunManager:
    """Thread-safe manager for live Space rollouts with automatic idle cleanup."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: Dict[str, RolloutRun] = {}

    def _evict_locked(self) -> None:
        now = time.time()
        stale = [rid for rid, r in self._runs.items() if (now - r.last_touch) > RUN_IDLE_TTL_S or r.done]
        for rid in stale:
            if (now - self._runs[rid].last_touch) > 20.0:
                self._runs[rid].stop_event.set()
                self._runs.pop(rid, None)
        while len(self._runs) >= MAX_ACTIVE_RUNS:
            oldest = min(self._runs.values(), key=lambda r: r.created_at)
            oldest.stop_event.set()
            self._runs.pop(oldest.run_id, None)

    def stop_active_for_ip(self, client_ip: str) -> Tuple[int, bool]:
        """Stop any prior active rollout from the same `client_ip` and detect rapid duplicate clicks.

        Returns `(stopped_count, is_rapid_duplicate)` where `is_rapid_duplicate` is True iff a prior active
        public-charged run from this IP was still at `steps_executed == 0` or started `< 3.0s` ago.
        """
        ip = (client_ip or "").strip()
        if not ip:
            return 0, False
        now = time.time()
        stopped = 0
        rapid_dup = False
        with self._lock:
            for r in self._runs.values():
                if r.client_ip == ip and not r.done and not r.stop_event.is_set():
                    if r.charged_public and (r.steps_executed == 0 or (now - r.created_at) < _RAPID_DUPLICATE_WINDOW_S):
                        rapid_dup = True
                    r.stop_event.set()
                    stopped += 1
        return stopped, rapid_dup

    def start_run(
        self,
        params: Dict[str, Any],
        *,
        client_ip: str = "",
        charged_public: bool = False,
        access_token: Optional[str] = None,
        run_id_override: Optional[str] = None,
        already_reset: bool = False,
        parsed_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        spec = parsed_spec if parsed_spec is not None else _parse_run_spec(params)
        run_id = run_id_override or uuid.uuid4().hex[:12]
        run = RolloutRun(
            run_id=run_id,
            mode=spec["mode"],
            model=spec["model"],
            kind=spec["kind"],
            n_entities=spec["n_entities"],
            max_steps=spec["max_steps"],
            label=spec["label"],
            client_ip=(client_ip or "").strip(),
            charged_public=bool(charged_public),
            sigma_cm=spec["sigma_cm"],
            access_token=_clean_access_token(access_token),
            already_reset=bool(already_reset),
        )
        with self._lock:
            # Ensure any lingering active run from the same IP is stopped before registering the new run.
            if run.client_ip:
                for prev in self._runs.values():
                    if prev.client_ip == run.client_ip and not prev.done:
                        prev.stop_event.set()
            self._evict_locked()
            self._runs[run_id] = run

        t = threading.Thread(target=self._worker, args=(run, params), daemon=True)
        t.start()
        return {"run_id": run_id, "label": run.label, "max_steps": run.max_steps, "n_entities": run.n_entities}

    def get(self, run_id: str) -> Optional[RolloutRun]:
        with self._lock:
            return self._runs.get(run_id)

    def stop(self, run_id: str) -> bool:
        r = self.get(run_id)
        if r is None:
            return False
        r.stop_event.set()
        return True

    def trigger_poke(self, run_id: str) -> bool:
        r = self.get(run_id)
        if r is None or r.kind != "cube":
            return False
        r.poke_pending.set()
        return True

    def set_jitter(self, run_id: str, sigma_cm: float) -> Optional[float]:
        r = self.get(run_id)
        if r is None:
            return None
        val = float(max(0.0, min(2.0, sigma_cm)))
        with r.lock:
            r.sigma_cm = val
        return val

    def _build_env(self, run: RolloutRun, params: Dict[str, Any]) -> Tuple[Any, int, Optional[int]]:
        seed = int(params.get("seed", 42))
        if DEMO_MOCK:
            if run.mode == "official":
                task_id = int(params.get("task_id", 1))
                if run.kind == "cube":
                    pr = get_cube_preset("random", n_cubes=run.n_entities, seed=seed + task_id * 31)
                    env = MockSimEnv("cube", run.n_entities, init_xyzs=pr["init_xyzs"], goal_xyzs=pr["goal_xyzs"], max_steps=run.max_steps)
                else:
                    pr = get_puzzle_preset("smiley" if task_id % 2 == 1 else "random", seed=seed + task_id * 17)
                    env = MockSimEnv("puzzle", 24, init_bits=pr["init_bits"], goal_bits=pr["goal_bits"], max_steps=run.max_steps)
                return env, seed, task_id
            if run.mode == "cube_sandbox":
                init_xyzs = params.get("init_xyzs")
                goal_xyzs = params.get("goal_xyzs")
                if not goal_xyzs:
                    pr = get_cube_preset(str(params.get("preset", "smiley")), n_cubes=run.n_entities, seed=seed)
                    init_xyzs, goal_xyzs = pr["init_xyzs"], pr["goal_xyzs"]
                elif not init_xyzs:
                    pr = get_cube_preset("random", n_cubes=run.n_entities, seed=seed)
                    init_xyzs = pr["init_xyzs"]
                env = MockSimEnv("cube", run.n_entities, init_xyzs=init_xyzs, goal_xyzs=sanitize_goal_xyzs(goal_xyzs, run.n_entities), max_steps=run.max_steps)
                return env, seed, 1
            init_bits = params.get("init_bits") or [0] * 24
            goal_bits = params.get("goal_bits") or get_puzzle_preset("smiley", seed=seed)["goal_bits"]
            env = MockSimEnv("puzzle", 24, init_bits=init_bits, goal_bits=goal_bits, max_steps=run.max_steps)
            return env, seed, 1

        rw, rh = _get_render_width(), _get_render_height()
        msaa = _get_msaa_samples()
        if run.mode == "official":
            env_name = str(params.get("env_name", "cube-octuple-play-v0"))
            task_id = int(params.get("task_id", 1))
            env = make_official_env(env_name, width=rw, height=rh, msaa_samples=msaa)
            return env, seed, task_id
        if run.mode == "cube_sandbox":
            pr = get_cube_preset(str(params.get("preset", "smiley")), n_cubes=run.n_entities, seed=seed)
            init_xyzs = np.asarray(params.get("init_xyzs") or pr["init_xyzs"], dtype=np.float64)
            goal_xyzs = np.asarray(params.get("goal_xyzs") or pr["goal_xyzs"], dtype=np.float64)
            env = make_dynamic_cube_env(run.n_entities, init_xyzs, goal_xyzs, max_episode_steps=run.max_steps, width=rw, height=rh, msaa_samples=msaa)
            return env, seed, 1
        init_bits = params.get("init_bits") or [0] * 24
        goal_bits = params.get("goal_bits") or get_puzzle_preset("smiley", seed=seed)["goal_bits"]
        env = make_custom_puzzle_env(init_bits, goal_bits, max_episode_steps=run.max_steps, width=rw, height=rh, msaa_samples=msaa)
        return env, seed, 1

    def _worker(self, run: RolloutRun, params: Dict[str, Any]) -> None:
        inproc = _get_policy_backend() if not DEMO_MOCK else None
        client: Optional[RemotePolicyClient] = None
        if inproc is None:
            client = RemotePolicyClient(
                _get_policy_api_url(),
                _get_policy_api_key(),
                mock=DEMO_MOCK,
                access_token=run.access_token,
            )
        env = None
        try:
            env, seed, task_id = self._build_env(run, params)
            obs, info = env.reset(seed=seed, options={"task_id": task_id})
            obs = np.asarray(obs, dtype=np.float32)
            goal = np.asarray(info["goal"], dtype=np.float32)
            rng = np.random.default_rng(seed + 1337)
            frame_fmt = _get_frame_format()
            frame_q = _get_jpeg_quality()
            render_stride = _get_render_stride()
            thumb_sz = _get_goal_thumb_size()

            # Render arm-free static target thumbnail once at reset() without mutating physics state.
            try:
                goal_thumb = render_clean_goal_thumbnail(env, run.kind, run.n_entities, thumb_size=thumb_sz)
                if goal_thumb is not None:
                    run.goal_frame_b64, run.goal_frame_mime = encode_frame_b64(goal_thumb, fmt=frame_fmt, quality=frame_q)
            except Exception:
                run.goal_frame_b64 = ""

            if not run.already_reset:
                if inproc is not None:
                    inproc.reset(run.run_id, run.model, access_token=run.access_token)
                elif client is not None:
                    client.reset(run.run_id, run.model)

            step = 0
            solved = float(info.get("success", 0.0)) > 0.5
            last_lat = 0.0

            def emit(poke_msg: str = "", force: bool = False, done: bool = False, error: str = "", include_goal: bool = False) -> None:
                if not force and run.stop_event.is_set():
                    return
                rgb = env.render()
                frame_b64, frame_mime = encode_frame_b64(rgb, fmt=frame_fmt, quality=frame_q)
                with run.lock:
                    cur_sig = run.sigma_cm
                matched = count_matched_entities(run.kind, obs, goal, run.n_entities)
                ev_payload: Dict[str, Any] = {
                    "frame": frame_b64,
                    "mime": frame_mime,
                    "step": step,
                    "max_steps": run.max_steps,
                    "solved": solved,
                    "matched": matched,
                    "total": run.n_entities,
                    "latency_ms": round(last_lat, 1),
                    "sigma_cm": round(cur_sig, 2),
                    "poke_event": poke_msg,
                    "done": done,
                    "error": error,
                }
                if include_goal and run.goal_frame_b64:
                    ev_payload["goal_frame"] = run.goal_frame_b64
                    ev_payload["goal_mime"] = run.goal_frame_mime
                run.push(ev_payload)

            emit(force=True, include_goal=True)
            ended = False

            while not run.stop_event.is_set() and step < run.max_steps and not solved and not ended:
                if run.poke_pending.is_set():
                    run.poke_pending.clear()
                    if DEMO_MOCK:
                        pidx = env.poke(dist_m=0.15)
                        obs = env._obs()
                    else:
                        pidx, obs, info = poke_cube_in_env(env, run.n_entities, rng, dist_m=0.15)
                    solved = False
                    emit(poke_msg=f"Cube #{pidx + 1} pushed away (+15 cm)", force=True)

                with run.lock:
                    cur_sig = run.sigma_cm
                obs_for_api = apply_pose_jitter(obs, run.n_entities, cur_sig, rng) if (run.kind == "cube" and cur_sig > 0.0) else obs
                if inproc is not None:
                    chunk, last_lat = inproc.act(run.run_id, run.model, obs_for_api, goal, step, access_token=run.access_token)
                else:
                    assert client is not None
                    chunk, last_lat = client.act(run.run_id, run.model, obs_for_api, goal, step)

                for act in chunk:
                    if run.stop_event.is_set() or run.poke_pending.is_set():
                        break
                    act_arr = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
                    obs, _, term, trunc, info = env.step(act_arr)
                    obs = np.asarray(obs, dtype=np.float32)
                    step += 1
                    run.steps_executed = step
                    if float(info.get("success", 0.0)) > 0.5:
                        solved = True
                        ended = True
                        emit(force=True, done=True)
                        break
                    if term or trunc or step >= run.max_steps:
                        ended = True
                        emit(force=True, done=True)
                        break
                    if step % render_stride == 0:
                        emit()
                        if DEMO_MOCK:
                            time.sleep(0.032)

            if not ended:
                emit(force=True, done=True)
        except SafePolicyError as exc:
            run.push({"error": str(exc), "done": True, "solved": False})
        except Exception:
            run.push({"error": "Simulation error. Please reset and try again.", "done": True, "solved": False})
        finally:
            if client is not None:
                client.close()
            if env is not None and hasattr(env, "close"):
                try:
                    env.close()
                except Exception:
                    pass
            run.finish()


MANAGER = RunManager()


def handle_start_run(
    body: Any,
    *,
    client_ip: str,
    raw_access_token: Optional[str] = None,
) -> Tuple[Dict[str, Any], int]:
    """Validate rollout request, enforce 3-ep/day IP & 150-ep/day global public caps with silent reviewer exemption, and launch."""
    if not isinstance(body, dict):
        return {"error": "Invalid rollout parameters."}, 400
    try:
        spec = _parse_run_spec(body)
    except ValueError as exc:
        msg = str(exc)
        safe_msgs = (
            "Unsupported official environment",
            "n_cubes must be in {2, 4, 6, 8, 10, 11, 12}",
            "Unsupported mode",
        )
        return {"error": msg if any(msg.startswith(p) for p in safe_msgs) else "Invalid rollout parameters."}, 400
    except Exception:
        return {"error": "Invalid rollout parameters."}, 400

    clean_tok = _clean_access_token(raw_access_token)
    forwarded_tok: Optional[str] = None
    already_reset = False
    run_id = uuid.uuid4().hex[:12]

    if _has_configured_reviewer_keys():
        if _is_valid_reviewer_token(clean_tok):
            forwarded_tok = clean_tok
    elif clean_tok is not None and not DEMO_MOCK and _get_policy_api_url():
        probe_client = RemotePolicyClient(_get_policy_api_url(), "", mock=False, access_token=clean_tok)
        try:
            if probe_client.probe_reset(run_id, spec["model"]):
                forwarded_tok = clean_tok
                already_reset = True
        finally:
            probe_client.close()

    # Stop any prior active run from this IP before launching; avoid double-charging rapid duplicate clicks.
    _, is_rapid_dup = MANAGER.stop_active_for_ip(client_ip)

    charged_public = False
    if forwarded_tok is None:
        if is_rapid_dup:
            charged_public = True
        else:
            allowed, reason = DAILY_QUOTA.consume_with_reason(client_ip)
            if not allowed:
                if reason == "global_cap":
                    gcap = DAILY_QUOTA._global_cap()
                    return {
                        "error": f"Today's public demo limit ({gcap} runs) has been reached. Please check back after 00:00 UTC."
                    }, 429
                return {
                    "error": f"Daily demo limit reached ({DAILY_QUOTA._cap()} runs today). Please try again tomorrow."
                }, 429
            charged_public = True

    try:
        res = MANAGER.start_run(
            body,
            client_ip=client_ip,
            charged_public=charged_public,
            access_token=forwarded_tok,
            run_id_override=run_id,
            already_reset=already_reset,
            parsed_spec=spec,
        )
        return res, 200
    except Exception:
        return {"error": "Could not start rollout."}, 500


def _validate_24_bits(raw: Any, field_name: str) -> List[int]:
    if not isinstance(raw, list) or len(raw) != 24:
        raise ValueError(f"{field_name} must be a length-24 binary list")
    out: List[int] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError(f"{field_name} entries must be 0 or 1")
        out.append(int(v))
    return out


def compute_puzzle_hint_response(
    body: Any,
    *,
    raw_access_token: Optional[str] = None,
) -> Tuple[Dict[str, Any], int]:
    """Validate and dispatch POST /api/puzzle_hint without leaking tokens or backend details."""
    if not isinstance(body, dict):
        return {"error": "Invalid puzzle hint payload."}, 400
    try:
        cur = _validate_24_bits(body.get("cur_lights"), "cur_lights")
        goal = _validate_24_bits(body.get("goal_lights"), "goal_lights")
    except ValueError:
        return {"error": "cur_lights and goal_lights must be 24 binary {0, 1} values."}, 400

    clean_tok = _clean_access_token(raw_access_token)
    use_tok: Optional[str] = None
    allow_fallback = False

    if _has_configured_reviewer_keys():
        if _is_valid_reviewer_token(clean_tok):
            use_tok = clean_tok
    elif clean_tok is not None and not DEMO_MOCK and _get_policy_api_url():
        use_tok = clean_tok
        allow_fallback = True

    inproc = _get_policy_backend() if not DEMO_MOCK else None
    if inproc is not None:
        try:
            return inproc.puzzle_hint(cur, goal, access_token=use_tok), 200
        except SafePolicyError as exc:
            return {"error": str(exc)}, exc.status_code if exc.status_code in (400, 429, 502, 503, 504) else 502
        except Exception:
            return {"error": "Could not compute puzzle hint."}, 502

    client = RemotePolicyClient(_get_policy_api_url(), _get_policy_api_key(), mock=DEMO_MOCK, access_token=use_tok)
    try:
        return client.puzzle_hint(cur, goal), 200
    except SafePolicyError as exc:
        if allow_fallback and exc.status_code in (401, 403):
            fb = RemotePolicyClient(_get_policy_api_url(), _get_policy_api_key(), mock=DEMO_MOCK, access_token=None)
            try:
                return fb.puzzle_hint(cur, goal), 200
            except SafePolicyError as fb_exc:
                return {"error": str(fb_exc)}, fb_exc.status_code if fb_exc.status_code in (400, 429, 502, 503, 504) else 502
            except Exception:
                return {"error": "Could not compute puzzle hint."}, 502
            finally:
                fb.close()
        return {"error": str(exc)}, exc.status_code if exc.status_code in (400, 429, 502, 503, 504) else 502
    except Exception:
        return {"error": "Could not compute puzzle hint."}, 502
    finally:
        client.close()


_V1_PROXY_LOCK = threading.Lock()
_V1_PROXY_CLIENTS: Dict[str, httpx.Client] = {}


def _get_v1_proxy_client(base_url: str) -> httpx.Client:
    with _V1_PROXY_LOCK:
        client = _V1_PROXY_CLIENTS.get(base_url)
        if client is None:
            client = httpx.Client(
                base_url=base_url,
                timeout=45.0,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
            _V1_PROXY_CLIENTS[base_url] = client
        return client


def _extract_v1_reviewer_token(
    auth_header: Optional[str],
    access_token_header: Optional[str],
) -> Optional[str]:
    """Strictly require a configured `REVIEWER_KEYS` token on `/v1/*` (fail-closed `None` otherwise).

    If `X-Access-Token` is sent it takes strict precedence over `Authorization: Bearer` (never falls back).
    Never accepts anonymous requests or `POLICY_API_KEY`.
    """
    presented: Optional[str] = None
    if access_token_header is not None:
        presented = _clean_access_token(access_token_header)
    elif isinstance(auth_header, str) and auth_header.strip():
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            presented = _clean_access_token(parts[1])
    if presented is None or not _is_valid_reviewer_token(presented):
        return None
    return presented


_V1_CHECKPOINT_ID_MAP: Dict[str, str] = {
    "4cube": "w0-4cube",
    "8cube": "w0-8cube",
    "puzzle4x6": "w0-puzzle4x6",
}
_V1_CHECKPOINT_ALIAS_TO_MODEL: Dict[str, str] = {
    "4cube": "4cube",
    "w0-4cube": "4cube",
    "8cube": "8cube",
    "w0-8cube": "8cube",
    "puzzle4x6": "puzzle4x6",
    "w0-puzzle4x6": "puzzle4x6",
}
_SAFE_CKPT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_CKPT_SHA_RE = re.compile(r"^[0-9a-fA-F]{6,64}$")


def _resolve_mock_v1_model(body: Dict[str, Any], *, is_puzzle_hint: bool = False) -> Optional[str]:
    raw_ckpt = body.get("checkpoint")
    raw_pin = body.get("pin_checkpoint")
    if raw_ckpt is not None and raw_pin is not None:
        if not isinstance(raw_ckpt, str) or not isinstance(raw_pin, str) or raw_ckpt != raw_pin:
            return None
    eff_ckpt = raw_ckpt if raw_ckpt is not None else raw_pin
    if is_puzzle_hint:
        if eff_ckpt is not None:
            if not isinstance(eff_ckpt, str) or _V1_CHECKPOINT_ALIAS_TO_MODEL.get(eff_ckpt) != "puzzle4x6":
                return None
        return "puzzle4x6"
    raw_model = body.get("model")
    if eff_ckpt is not None:
        if not isinstance(eff_ckpt, str) or eff_ckpt not in _V1_CHECKPOINT_ALIAS_TO_MODEL:
            return None
        pinned = _V1_CHECKPOINT_ALIAS_TO_MODEL[eff_ckpt]
        if raw_model is not None and (not isinstance(raw_model, str) or raw_model != pinned):
            return None
        return pinned
    if not isinstance(raw_model, str) or raw_model not in _V1_CHECKPOINT_ID_MAP:
        return None
    return raw_model


def _extract_safe_provenance(data: Dict[str, Any], headers: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    cid = data.get("checkpoint_id") or (headers.get("x-w0-checkpoint-id") if headers is not None else None)
    csha = data.get("checkpoint_sha") or (headers.get("x-w0-checkpoint-sha") if headers is not None else None)
    if isinstance(cid, str) and _SAFE_CKPT_ID_RE.match(cid.strip()):
        out["checkpoint_id"] = cid.strip()
    if isinstance(csha, str) and _SAFE_CKPT_SHA_RE.match(csha.strip()):
        out["checkpoint_sha"] = csha.strip().lower()
    return out


def _v1_provenance_headers(payload: Any, code: int) -> Dict[str, str]:
    if code != 200 or not isinstance(payload, dict):
        return {}
    hdrs: Dict[str, str] = {}
    cid = payload.get("checkpoint_id")
    csha = payload.get("checkpoint_sha")
    if isinstance(cid, str) and _SAFE_CKPT_ID_RE.match(cid):
        hdrs["X-W0-Checkpoint-Id"] = cid
    if isinstance(csha, str) and _SAFE_CKPT_SHA_RE.match(csha):
        hdrs["X-W0-Checkpoint-Sha"] = csha
    return hdrs


def handle_v1_proxy(
    endpoint: str,
    body: Any,
    *,
    auth_header: Optional[str] = None,
    access_token_header: Optional[str] = None,
) -> Tuple[Dict[str, Any], int]:
    """Authenticated reviewer-only pass-through for `/v1/reset`, `/v1/act`, `/v1/puzzle_hint`.

    Forwards ONLY the reviewer's own validated `X-Access-Token` to the backend policy endpoint,
    strictly whitelisting response keys and never exposing `POLICY_API_URL`, `POLICY_API_KEY`, or tokens.
    """
    if endpoint not in ("/v1/reset", "/v1/act", "/v1/puzzle_hint"):
        return {"detail": "Not found."}, 404
    reviewer_tok = _extract_v1_reviewer_token(auth_header, access_token_header)
    if reviewer_tok is None:
        return {"detail": "Unauthorized."}, 401
    if not isinstance(body, dict):
        return {"detail": "Invalid request."}, 400

    if DEMO_MOCK:
        if endpoint == "/v1/reset":
            mid = _resolve_mock_v1_model(body, is_puzzle_hint=False)
            if mid is None:
                return {"detail": "Invalid request."}, 400
            return {"ok": True, "checkpoint_id": _V1_CHECKPOINT_ID_MAP[mid], "checkpoint_sha": "000000000000"}, 200
        if endpoint == "/v1/act":
            mid = _resolve_mock_v1_model(body, is_puzzle_hint=False)
            if mid is None:
                return {"detail": "Invalid request."}, 400
            return {
                "action_chunk": [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(8)],
                "latency_ms": 8.4,
                "checkpoint_id": _V1_CHECKPOINT_ID_MAP[mid],
                "checkpoint_sha": "000000000000",
            }, 200
        mid = _resolve_mock_v1_model(body, is_puzzle_hint=True)
        if mid is None:
            return {"detail": "Invalid request."}, 400
        try:
            cur = _validate_24_bits(body.get("cur_lights"), "cur_lights")
            goal = _validate_24_bits(body.get("goal_lights"), "goal_lights")
        except ValueError:
            return {"detail": "Invalid request."}, 400
        res = mock_puzzle_hint(cur, goal)
        return {
            "best_button": int(res["best_button"]),
            "rankings": list(res["rankings"]),
            "checkpoint_id": _V1_CHECKPOINT_ID_MAP[mid],
            "checkpoint_sha": "000000000000",
        }, 200

    inproc = _get_policy_backend()
    if inproc is not None:
        return inproc.handle_v1(endpoint, body, reviewer_tok)

    api_url = _get_policy_api_url()
    if not api_url:
        return {"detail": "Service unavailable."}, 503

    t0 = time.perf_counter()
    try:
        client = _get_v1_proxy_client(api_url)
        resp = client.post(
            endpoint,
            json=body,
            headers={"X-Access-Token": reviewer_tok, "Content-Type": "application/json"},
        )
    except httpx.TimeoutException:
        return {"detail": "Upstream request timed out."}, 504
    except httpx.HTTPError:
        return {"detail": "Upstream service unavailable."}, 502
    except Exception:
        return {"detail": "Upstream service unavailable."}, 502

    code = int(resp.status_code)
    if code == 200:
        try:
            data = resp.json()
        except Exception:
            return {"detail": "Invalid upstream response."}, 502
        if not isinstance(data, dict):
            return {"detail": "Invalid upstream response."}, 502
        prov = _extract_safe_provenance(data, resp.headers)
        if endpoint == "/v1/reset":
            return {"ok": bool(data.get("ok", True)), **prov}, 200
        if endpoint == "/v1/act":
            chunk = data.get("action_chunk")
            if not isinstance(chunk, list) or not chunk:
                return {"detail": "Invalid upstream response."}, 502
            lat = float(data.get("latency_ms", (time.perf_counter() - t0) * 1000.0))
            return {"action_chunk": chunk, "latency_ms": round(lat, 3), **prov}, 200
        best_btn = data.get("best_button")
        rankings = data.get("rankings")
        if (
            isinstance(best_btn, bool)
            or not isinstance(best_btn, int)
            or not (0 <= best_btn < 24)
            or not isinstance(rankings, list)
            or len(rankings) != 24
        ):
            return {"detail": "Invalid upstream response."}, 502
        return {"best_button": best_btn, "rankings": rankings, **prov}, 200

    safe_err = {
        400: "Invalid request.",
        401: "Unauthorized.",
        403: "Forbidden.",
        413: "Payload too large.",
        429: "Rate limit or episode quota exceeded.",
        503: "Service unavailable.",
    }
    return {"detail": safe_err.get(code, "Upstream request failed.")}, (code if code in safe_err else 502)


_IDLE_PREVIEW_LOCK = threading.Lock()
_IDLE_PREVIEW_CACHE: Optional[Tuple[str, str]] = None
_IDLE_PREVIEW_MIME: str = "image/jpeg"


def _render_idle_preview_pair_uncached() -> Tuple[str, str, str]:
    """Render real 3D MuJoCo UR5 8-Cube Task 1 idle preview + matching arm-free Target PiP."""
    rw, rh = _get_render_width(), _get_render_height()
    msaa = _get_msaa_samples()
    fmt = _get_frame_format()
    q = _get_jpeg_quality()
    thumb_sz = _get_goal_thumb_size()
    if not DEMO_MOCK:
        env = None
        try:
            env = make_official_env("cube-octuple-play-v0", width=rw, height=rh, msaa_samples=msaa)
            env.reset(seed=42, options={"task_id": 1})
            rgb = env.render()
            pip = render_clean_goal_thumbnail(env, "cube", 8, thumb_size=thumb_sz)
            if rgb is not None:
                prev_b64, mime = encode_frame_b64(rgb, fmt=fmt, quality=q)
                pip_b64 = encode_frame_b64(pip, fmt=fmt, quality=q)[0] if pip is not None else ""
                return prev_b64, pip_b64, mime
        except Exception:
            pass
        finally:
            if env is not None and hasattr(env, "close"):
                try:
                    env.close()
                except Exception:
                    pass
    pr = get_cube_preset("smiley", n_cubes=8, seed=42)
    mock_env = MockSimEnv("cube", 8, init_xyzs=pr["init_xyzs"], goal_xyzs=pr["goal_xyzs"], width=rw, height=rh)
    prev_b64, mime = encode_frame_b64(mock_env.render(), fmt=fmt, quality=q)
    pip = render_clean_goal_thumbnail(mock_env, "cube", 8, thumb_size=thumb_sz)
    pip_b64 = encode_frame_b64(pip, fmt=fmt, quality=q)[0] if pip is not None else ""
    return prev_b64, pip_b64, mime


def warm_initial_preview(force: bool = False) -> Tuple[str, str]:
    """Warm & cache the real 3D idle preview + Target PiP once at container startup so GET / is instant."""
    global _IDLE_PREVIEW_CACHE, _IDLE_PREVIEW_MIME
    with _IDLE_PREVIEW_LOCK:
        if _IDLE_PREVIEW_CACHE is None or force:
            prev_b64, pip_b64, mime = _render_idle_preview_pair_uncached()
            _IDLE_PREVIEW_CACHE = (prev_b64, pip_b64)
            _IDLE_PREVIEW_MIME = mime
        return _IDLE_PREVIEW_CACHE


def get_initial_preview_pair() -> Tuple[str, str]:
    """Return cached `(idle_preview_b64, idle_goal_pip_b64)` for initial GET / render."""
    return warm_initial_preview(force=False)


def get_initial_preview_mime() -> str:
    """Return MIME type (`image/webp` or `image/jpeg`) of the cached idle preview."""
    warm_initial_preview(force=False)
    return _IDLE_PREVIEW_MIME


def get_initial_preview_b64() -> str:
    """Return cached static 3D tabletop frame on initial load so the viewport is never blank."""
    return get_initial_preview_pair()[0]


def render_index_html() -> str:
    init_preview, init_goal_pip = get_initial_preview_pair()
    init_mime = get_initial_preview_mime()
    init_pip_cls = " show" if init_goal_pip else ""
    init_pip_src = f' src="data:{init_mime};base64,{init_goal_pip}"' if init_goal_pip else ""
    api_ok = _is_api_configured()
    status_label = "Preview" if DEMO_MOCK else ("Live" if api_ok else "Setup Needed")
    status_cls = "pill-mock" if DEMO_MOCK else ("pill-ok" if api_ok else "pill-warn")
    banner_html = ""
    if not DEMO_MOCK and not api_ok:
        banner_html = (
            '<div class="setup-banner">Set <code>POLICY_API_URL</code> and '
            '<code>POLICY_API_KEY</code> in Space Settings &rarr; Secrets.</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>W0: Live Demo</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap" rel="stylesheet" />
<style>
  :root {{
    --paper: #FAF9F6;
    --paper-alt: #F3F1EC;
    --card: #FFFFFF;
    --ink: #0F172A;
    --ink-sec: #334155;
    --muted: #526071;
    --border: #E2E5EC;
    --border-strong: #C9D0DC;
    --blue: #1D4ED8;
    --blue-hover: #1E40AF;
    --blue-soft: #EFF4FF;
    --blue-border: #BFDBFE;
    --teal: #0F766E;
    --teal-soft: #F0FDFA;
    --green: #047857;
    --green-soft: #ECFDF5;
    --amber: #B45309;
    --amber-soft: #FFFBEB;
    --red: #B91C1C;
    --red-soft: #FEF2F2;
    --radius: 10px;
    --serif: "Newsreader", Georgia, "Times New Roman", serif;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --ease-ui: cubic-bezier(0.2, 0.8, 0.2, 1);
  }}
  * {{ box-sizing: border-box; }}
  ::selection {{ background: rgba(29, 78, 216, 0.16); color: var(--ink); }}
  :focus-visible {{ outline: 2px solid var(--blue); outline-offset: 2px; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
    caret-color: var(--blue);
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    max-width: 1220px;
    margin: 0 auto;
    padding: 14px 24px 32px;
  }}
  header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 8px 0 14px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }}
  .brand {{
    display: flex;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .brand h1 {{
    margin: 0;
    font-family: var(--serif);
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .brand p {{
    margin: 0;
    font-size: 13px;
    color: var(--muted);
  }}
  .brand code {{
    font-family: var(--mono);
    font-size: 11.5px;
    background: var(--paper-alt);
    padding: 1px 5px;
    border-radius: 4px;
    color: var(--ink-sec);
  }}
  .status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid transparent;
  }}
  .pill-ok {{ background: var(--green-soft); color: var(--green); border-color: #A7F3D0; }}
  .pill-mock {{ background: var(--blue-soft); color: var(--blue); border-color: var(--blue-border); }}
  .pill-warn {{ background: var(--amber-soft); color: var(--amber); border-color: #FDE68A; }}
  .dot {{ width: 7px; height: 7px; border-radius: 50%; background: currentColor; }}

  .btn-ghost {{
    background: var(--card);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    padding: 7px 12px;
    border-radius: 8px;
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
  }}
  .btn-ghost:hover {{ background: var(--paper-alt); }}

  .setup-banner {{
    background: var(--amber-soft);
    border: 1px solid #FDE68A;
    color: var(--amber);
    padding: 9px 14px;
    border-radius: 9px;
    font-size: 12.5px;
    margin-bottom: 12px;
  }}
  .setup-banner code {{
    background: rgba(255,255,255,0.75);
    padding: 1px 5px;
    border-radius: 4px;
    font-family: var(--mono);
    font-size: 11.5px;
  }}

  /* 5 Clean Tabs */
  .tabs {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 8px;
    margin-bottom: 14px;
  }}
  @media (max-width: 960px) {{
    .tabs {{ grid-template-columns: repeat(2, 1fr); }}
  }}
  .tab-btn {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    text-align: left;
    cursor: pointer;
    font-family: var(--sans);
    transition: border-color 0.14s ease, background 0.14s ease;
  }}
  .tab-btn:hover {{ border-color: #94A3B8; }}
  .tab-btn.active {{
    border-color: var(--ink);
    background: var(--ink);
  }}
  .tab-title {{
    display: block;
    font-size: 13px;
    font-weight: 600;
    color: var(--ink);
  }}
  .tab-btn.active .tab-title {{ color: #FFFFFF; }}
  .tab-sub {{
    display: block;
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .tab-btn.active .tab-sub {{ color: #CBD5E1; }}

  /* Main 2-column workspace */
  .workspace {{
    display: grid;
    grid-template-columns: 380px 1fr;
    gap: 16px;
    align-items: start;
  }}
  .workspace.hidden {{ display: none; }}
  @media (max-width: 1040px) {{
    .workspace {{ grid-template-columns: 1fr; }}
  }}
  .gallery-workspace {{ display: none; }}
  .gallery-workspace.active {{ display: block; }}
  .gallery-hero {{
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 16px;
    margin-bottom: 14px;
    align-items: start;
  }}
  @media (max-width: 1000px) {{
    .gallery-hero {{ grid-template-columns: 1fr; }}
  }}
  .video-stage {{
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #070B14;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #1E293B;
  }}
  .video-stage video {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .video-fallback {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 20px;
    background: #070B14;
    color: #E2E8F0;
    gap: 8px;
  }}
  .video-fallback.hidden {{ display: none; }}
  .gfilter-row {{
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  .gfilter-btn {{
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--card);
    color: var(--ink-sec);
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .gfilter-btn.active {{
    background: var(--ink);
    border-color: var(--ink);
    color: #FFFFFF;
  }}
  .vgrid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
  }}
  @media (max-width: 1000px) {{ .vgrid {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media (max-width: 640px) {{ .vgrid {{ grid-template-columns: 1fr; }} }}
  .vcard {{
    text-align: left;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 13px;
    cursor: pointer;
    font-family: var(--sans);
    transition: border-color 0.12s ease;
  }}
  .vcard:hover {{ border-color: #94A3B8; }}
  .vcard.active {{
    border-color: var(--blue);
    background: var(--blue-soft);
    box-shadow: 0 0 0 1px var(--blue);
  }}
  .vcard-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 5px;
  }}
  .vcard-cat {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
  }}
  .vbadge {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .vbadge-blue {{ background: var(--blue-soft); color: var(--blue); }}
  .vbadge-green {{ background: var(--green-soft); color: var(--green); }}
  .vbadge-teal {{ background: var(--teal-soft); color: var(--teal); }}
  .vbadge-amber {{ background: var(--amber-soft); color: var(--amber); }}
  .vbadge-red {{ background: var(--red-soft); color: var(--red); }}
  .vcard-title {{
    font-size: 13px;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 3px;
  }}
  .vcard-meta {{
    font-size: 11.5px;
    color: var(--ink-sec);
    margin: 0;
  }}

  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
  }}
  .section-lbl {{
    font-family: var(--sans);
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.055em;
    color: var(--muted);
    margin: 0 0 8px;
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  .env-seg {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 3px;
    padding: 3px;
    border-radius: 9px;
    background: var(--paper-alt);
    border: 1px solid var(--border-strong);
    margin-bottom: 14px;
  }}
  .env-seg-btn {{
    padding: 8px 6px;
    border: none;
    border-radius: 7px;
    background: transparent;
    color: var(--ink-sec);
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
    transition: background-color 140ms var(--ease-ui), color 140ms var(--ease-ui);
  }}
  .env-seg-btn:hover {{ color: var(--ink); }}
  .env-seg-btn.active {{
    background: var(--ink);
    color: #FFFFFF;
  }}
  .task-meta-line {{
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink-sec);
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    margin: -4px 0 14px;
    line-height: 1.4;
  }}
  .live-foot-note {{
    margin: 10px 0 0;
    font-size: 11.5px;
    color: var(--muted);
    line-height: 1.45;
  }}
  .pill-row {{
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }}
  .pill {{
    flex: 1;
    min-width: 42px;
    padding: 7px 8px;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    background: var(--card);
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink-sec);
    cursor: pointer;
    text-align: center;
  }}
  .pill:hover {{ background: var(--paper-alt); }}
  .pill.active {{
    border-color: var(--ink);
    background: var(--ink);
    color: #FFFFFF;
  }}
  .preset-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 6px;
    margin-bottom: 12px;
  }}
  .preset-pill {{
    padding: 7px 10px;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    background: var(--card);
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 600;
    color: var(--ink);
    cursor: pointer;
    text-align: center;
  }}
  .preset-pill:hover {{ border-color: var(--blue); color: var(--blue); background: var(--blue-soft); }}
  .preset-pill.active {{ border-color: var(--ink); background: var(--ink); color: #FFFFFF; }}

  .seed-row {{
    display: flex;
    gap: 8px;
    margin-bottom: 14px;
  }}
  .seed-input {{
    flex: 1;
    padding: 8px 10px;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    font-size: 13px;
    font-family: var(--mono);
  }}
  .cta-row {{
    display: flex;
    gap: 8px;
    margin-top: 10px;
  }}
  .btn-primary {{
    flex: 1;
    padding: 10px 14px;
    background: var(--blue);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    font-family: var(--sans);
    font-size: 13.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 150ms var(--ease-ui), transform 150ms var(--ease-ui);
  }}
  .btn-primary:hover {{ background: var(--blue-hover); }}
  @media (hover: hover) and (pointer: fine) {{
    .btn-primary:hover, .btn-emerald:hover, .btn-poke:hover {{ transform: translateY(-1px); }}
    .btn-primary:active, .btn-emerald:active, .btn-poke:active {{ transform: translateY(1px) scale(0.985); transition-duration: 90ms; }}
  }}
  .btn-stop {{
    padding: 10px 14px;
    background: var(--card);
    color: var(--red);
    border: 1px solid #FECACA;
    border-radius: 8px;
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 140ms var(--ease-ui);
  }}
  .btn-stop:hover {{ background: var(--red-soft); }}

  /* Interactive 2D Tabletop Painter */
  .painter-wrap {{
    position: relative;
    background: #0F172A;
    border-radius: 10px;
    padding: 8px;
    border: 1px solid #1E293B;
    margin-bottom: 8px;
  }}
  .painter-head {{
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #CBD5E1;
    margin-bottom: 5px;
    padding: 0 2px;
  }}
  #cube-canvas {{
    display: block;
    width: 100%;
    height: 210px;
    border-radius: 6px;
    cursor: grab;
    background: #1E293B;
  }}
  #cube-canvas:active {{ cursor: grabbing; }}
  .hint-line {{
    font-size: 12px;
    color: var(--muted);
    margin: 0 0 8px;
  }}

  /* 4x6 Lights-Out Interactive Grid (MuJoCo White Tiles + Red/Blue Buttons) */
  .lights-grid {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 7px;
    padding: 10px;
    background: #CBD5E1;
    border: 1px solid #94A3B8;
    border-radius: 10px;
    margin-bottom: 10px;
  }}
  .light-cell {{
    aspect-ratio: 1;
    border-radius: 7px;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 0;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
  }}
  .light-cell::after {{
    content: "";
    width: 58%;
    height: 58%;
    border-radius: 50%;
    background: #DC2626;
    box-shadow: inset 0 -2px 4px rgba(0, 0, 0, 0.25), 0 1px 2px rgba(0, 0, 0, 0.18);
  }}
  .light-cell.on::after {{
    background: #2563EB;
    box-shadow: inset 0 -2px 4px rgba(0, 0, 0, 0.22), 0 0 8px rgba(37, 99, 235, 0.45);
  }}
  .gf2-strip {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 12px;
    background: var(--paper-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink-sec);
    margin-bottom: 8px;
  }}

  /* Unified Tab 3 Header & Mode Toggle */
  .puzzle-topbar {{
    display: none;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 16px;
    margin-bottom: 12px;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .puzzle-topbar.active {{ display: flex; }}
  .mode-seg {{
    display: inline-flex;
    background: var(--paper-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 3px;
    gap: 3px;
  }}
  .mode-btn {{
    padding: 6px 13px;
    border-radius: 7px;
    border: none;
    background: transparent;
    font-family: var(--sans);
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink-sec);
    cursor: pointer;
  }}
  .mode-btn.active {{
    background: var(--ink);
    color: #FFFFFF;
  }}
  .puzzle-hint-bar {{
    font-size: 13px;
    color: var(--ink-sec);
    margin: 0;
  }}

  /* Tab 3 Instant 2D Board */
  .brain-card {{
    display: none;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    margin-bottom: 14px;
  }}
  .brain-card.active {{ display: block; }}
  .brain-body {{
    display: grid;
    grid-template-columns: 440px 1fr;
    gap: 20px;
    align-items: center;
  }}
  @media (max-width: 960px) {{ .brain-body {{ grid-template-columns: 1fr; }} }}
  .brain-svg-wrap {{
    background: #CBD5E1;
    border-radius: 12px;
    padding: 10px;
    border: 1px solid #94A3B8;
  }}
  #brain-svg {{
    width: 100%;
    height: auto;
    display: block;
    user-select: none;
  }}
  .brain-stats {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    margin-bottom: 10px;
  }}
  .brain-btn-row {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 10px;
  }}
  .btn-emerald {{
    padding: 8px 14px;
    background: var(--green);
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .btn-emerald:hover {{ background: #065F46; }}
  .brain-legend {{
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    font-size: 12px;
    color: var(--ink-sec);
    align-items: center;
  }}
  .bleg-dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
  }}

  /* Tab 4 Results & Seeds: Flat Hairline Editorial Stat Rail (No SaaS Stripe Cards) */
  .results-workspace {{ display: none; }}
  .results-workspace.active {{ display: block; }}
  .rs-cards {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    border: 1px solid var(--border);
    border-radius: 9px;
    background: var(--paper);
    overflow: hidden;
    margin-bottom: 18px;
  }}
  @media (max-width: 960px) {{
    .rs-cards {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .rs-card {{ border-bottom: 1px solid var(--border); }}
  }}
  .rs-card {{
    padding: 13px 15px;
    border-right: 1px solid var(--border);
  }}
  .rs-card:last-child {{ border-right: none; }}
  .rs-card.em .rs-val {{ color: var(--blue); }}
  .rs-card.am {{ background: var(--paper-alt); }}
  .rs-val {{ font-family: var(--mono); font-size: 21px; font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; line-height: 1.15; }}
  .rs-name {{ font-size: 12.5px; font-weight: 600; color: var(--ink); margin-top: 4px; }}
  .rs-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .rs-tbl-wrap {{ width: 100%; overflow-x: auto; margin-top: 10px; }}
  table.rs-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    min-width: 560px;
  }}
  table.rs-tbl th, table.rs-tbl td {{
    padding: 8px 10px;
    text-align: left;
    border-bottom: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
  }}
  table.rs-tbl th {{
    background: var(--paper-alt);
    font-family: var(--mono);
    font-size: 11px;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .rs-curves {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin-top: 14px;
  }}
  @media (max-width: 860px) {{ .rs-curves {{ grid-template-columns: 1fr; }} }}
  .rs-curve-box {{
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .rs-curve-box h4 {{ margin: 0 0 3px; font-size: 13px; font-weight: 600; }}
  .rs-curve-box .sub {{ font-family: var(--mono); font-size: 11px; color: var(--muted); margin-bottom: 8px; }}

  /* Right Theater */
  .theater-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }}
  .run-title {{
    font-size: 13.5px;
    font-weight: 600;
    color: var(--ink);
  }}
  .success-badge {{
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--paper-alt);
    color: var(--ink-sec);
  }}
  .badge-running {{ background: var(--blue-soft); color: var(--blue); border-color: var(--blue-border); }}
  .badge-solved {{ background: var(--green-soft); color: var(--green); border-color: #6EE7B7; }}
  .badge-timeout {{ background: var(--amber-soft); color: var(--amber); border-color: #FDE68A; }}

  .viewport {{
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    max-height: 540px;
    background: #070B14;
    border-radius: 9px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px solid #1E293B;
    box-shadow: 0 14px 32px -12px rgba(15, 23, 42, 0.24);
  }}
  .viewport img,
  .viewport .sim-canvas {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .viewport .sim-canvas {{ display: none; }}
  .viewport.streaming #sim-frame {{ display: none; }}
  .viewport.streaming .sim-canvas {{ display: block; }}
  .target-pip {{
    position: absolute;
    top: 10px;
    right: 10px;
    width: 152px;
    background: rgba(15, 23, 42, 0.90);
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 7px;
    overflow: hidden;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.42);
    display: none;
    pointer-events: none;
  }}
  .target-pip.show {{ display: block; }}
  .target-pip-lbl {{
    position: absolute;
    top: 4px;
    left: 5px;
    background: rgba(15, 23, 42, 0.82);
    color: #F8FAFC;
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 1px 5px;
    border-radius: 4px;
  }}
  .target-pip img {{
    width: 100%;
    height: auto;
    aspect-ratio: 16 / 9;
    object-fit: cover;
    display: block;
  }}
  .wake-overlay {{
    position: absolute;
    inset: 0;
    z-index: 6;
    display: none;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 20px;
    text-align: center;
    background: rgba(7, 11, 20, 0.72);
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    color: #F8FAFC;
  }}
  .wake-overlay.show {{ display: flex; }}
  .wake-spinner {{
    width: 28px;
    height: 28px;
    border: 2.5px solid rgba(248, 250, 252, 0.24);
    border-top-color: #F8FAFC;
    border-radius: 50%;
    animation: w0Spin 0.8s linear infinite;
  }}
  @keyframes w0Spin {{ to {{ transform: rotate(360deg); }} }}
  .wake-msg {{
    font-size: 13.5px;
    font-weight: 500;
    max-width: 380px;
    line-height: 1.45;
    letter-spacing: -0.01em;
  }}
  .wake-timer {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    color: #93C5FD;
    font-variant-numeric: tabular-nums;
  }}
  .btn-primary:disabled {{
    opacity: 0.68;
    cursor: wait;
  }}
  .toast {{
    position: absolute;
    left: 12px;
    bottom: 12px;
    background: rgba(15, 23, 42, 0.92);
    color: #FFFFFF;
    padding: 7px 12px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    display: none;
  }}
  .toast.show {{ display: block; }}

  .metrics-bar {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 10px;
  }}
  .metric-box {{
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 10px;
  }}
  .metric-k {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .metric-v {{
    font-family: var(--mono);
    font-size: 14.5px;
    font-weight: 600;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    margin-top: 2px;
  }}
  .metric-sub {{
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 500;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    margin-top: 1px;
    line-height: 1.2;
  }}

  /* Live Perturbation Controls (Tab 2) */
  .chaos-bar {{
    margin-top: 12px;
    padding: 12px 14px;
    background: var(--paper-alt);
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    display: none;
    grid-template-columns: auto 1fr;
    gap: 14px;
    align-items: center;
  }}
  .chaos-bar.active {{ display: grid; }}
  .btn-poke {{
    padding: 10px 15px;
    background: var(--amber);
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }}
  .btn-poke:hover {{ background: #92400E; }}
  .slider-wrap {{ display: flex; flex-direction: column; gap: 3px; }}
  .slider-top {{
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    color: var(--ink);
  }}
  .slider-sub {{ font-size: 11px; color: var(--muted); }}
  input[type="range"] {{ width: 100%; accent-color: var(--blue); }}

  /* Quiet minimal footer (ONE verify_remote.py link only) */
  footer.space-footer {{
    margin-top: 20px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    font-size: 12px;
    color: var(--muted);
  }}
  footer.space-footer a {{
    color: var(--ink-sec);
    text-decoration: underline;
    text-underline-offset: 2px;
  }}
  footer.space-footer a:hover {{ color: var(--blue); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>W0</h1>
      <p>~20M-parameter world model trained on Google Colab &middot; Live unmodified OGBench simulation</p>
    </div>
    <span class="status-pill {status_cls}"><span class="dot"></span>{status_label}</span>
  </header>

  {banner_html}

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" id="tab-btn-official" data-tab="official" role="tab" aria-selected="true">
      <span class="tab-title">1. Live Tasks</span>
      <span class="tab-sub">8-Cube &middot; 4-Cube &middot; 4&times;6</span>
    </button>
    <button class="tab-btn" id="tab-btn-cube" data-tab="cube" role="tab" aria-selected="false">
      <span class="tab-title">2. Zero-Shot Sandbox</span>
      <span class="tab-sub">2&ndash;12 cubes &middot; Drag &amp; poke</span>
    </button>
    <button class="tab-btn" id="tab-btn-puzzle" data-tab="puzzle" role="tab" aria-selected="false">
      <span class="tab-title">3. 4&times;6 Lights-Out</span>
      <span class="tab-sub">2D Instant &harr; 3D Robot</span>
    </button>
    <button class="tab-btn" id="tab-btn-results" data-tab="results" role="tab" aria-selected="false">
      <span class="tab-title">4. Results &amp; Seeds</span>
      <span class="tab-sub">8-seed tables &middot; Tasks 1&ndash;5</span>
    </button>
    <button class="tab-btn" id="tab-btn-gallery" data-tab="gallery" role="tab" aria-selected="false">
      <span class="tab-title">5. Video Demos (51)</span>
      <span class="tab-sub">All 15 Tasks &middot; Scripted Play</span>
    </button>
  </nav>

  <!-- UNIFIED TAB 3 HEADER & MODE SWITCH (2D Instant <-> 3D Robot) -->
  <section class="puzzle-topbar" id="puzzle-topbar">
    <p class="puzzle-hint-bar" id="puzzle-hint-bar">
      Pressing any button flips itself and its up, down, left, and right neighbors. Click tiles to scramble. A green ring marks W0&rsquo;s next move.
    </p>
    <div class="mode-seg" role="group" aria-label="4x6 Lights-Out Mode">
      <button class="mode-btn active" id="btn-pmode-2d" data-pmode="2d">2D Instant</button>
      <button class="mode-btn" id="btn-pmode-3d" data-pmode="3d">3D Robot</button>
    </div>
  </section>

  <!-- TAB 3 MODE A: 2D INSTANT BOARD -->
  <section class="brain-card" id="brain-card">
    <div class="brain-body">
      <div class="brain-svg-wrap">
        <svg id="brain-svg" viewBox="0 0 420 280" role="img" aria-label="Interactive 4x6 Lights-Out Board"></svg>
      </div>
      <div>
        <div class="brain-stats">
          <div class="metric-box"><div class="metric-k">Moves</div><div class="metric-v" id="brain-moves">0</div></div>
          <div class="metric-box"><div class="metric-k">Blue On</div><div class="metric-v" id="brain-on">0 / 24</div></div>
          <div class="metric-box"><div class="metric-k">Latency</div><div class="metric-v" id="brain-lat">- ms</div></div>
        </div>
        <div class="brain-btn-row">
          <button class="btn-ghost" id="btn-brain-scramble">Scramble</button>
          <button class="btn-emerald" id="btn-brain-autosolve">Auto-Solve</button>
          <button class="btn-ghost" id="btn-brain-clear">Clear</button>
        </div>
        <div class="brain-legend">
          <span><span class="bleg-dot" style="background:#DC2626;"></span>Red: Off</span>
          <span><span class="bleg-dot" style="background:#2563EB;"></span>Blue: On</span>
          <span><span class="bleg-dot" style="background:transparent; border:2.5px solid #10B981;"></span>W0 Next Move</span>
          <span id="brain-status" style="font-weight:600; color:var(--teal);">Click Scramble or any tile</span>
        </div>
      </div>
    </div>
  </section>

  <main class="workspace" id="sim-workspace">
    <section class="card">
      <!-- TAB 1: LIVE TASKS (ALL-TASKS INTERACTIVE RUNNER, 8-CUBE DEFAULT) -->
      <div class="tab-panel active" id="panel-official">
        <p class="section-lbl">Benchmark</p>
        <div class="env-seg" id="env-seg" role="group" aria-label="Official OGBench Benchmark">
          <button class="env-seg-btn active" data-env="cube-octuple-play-v0">8-Cube</button>
          <button class="env-seg-btn" data-env="cube-quadruple-play-v0">4-Cube</button>
          <button class="env-seg-btn" data-env="puzzle-4x6-play-v0">4&times;6 Lights-Out</button>
        </div>

        <p class="section-lbl">Official Task (1&ndash;5)</p>
        <div class="pill-row" id="task-pills">
          <button class="pill active" data-task="1">Task 1</button>
          <button class="pill" data-task="2">Task 2</button>
          <button class="pill" data-task="3">Task 3</button>
          <button class="pill" data-task="4">Task 4</button>
          <button class="pill" data-task="5">Task 5</button>
        </div>
        <div class="task-meta-line" id="task-meta-line">cube-octuple-play-v0 &middot; Task 1 &middot; 1,500-step limit</div>

        <p class="section-lbl">Seed</p>
        <div class="seed-row">
          <input type="number" class="seed-input" id="official-seed" value="42" />
          <button class="btn-ghost" id="btn-rand-seed">Random Seed</button>
        </div>

        <div class="cta-row">
          <button class="btn-primary" id="btn-run-official">&#9654; Run Live</button>
          <button class="btn-stop" data-stop="1">&#9632; Stop</button>
        </div>
        <p class="live-foot-note">Runs unmodified <code>ogbench==1.2.2</code> MuJoCo physics live against the W0 policy server.</p>
      </div>

      <!-- TAB 2: ZERO-SHOT SANDBOX -->
      <div class="tab-panel" id="panel-cube">
        <p class="section-lbl">Number of Cubes (Trained on 8)</p>
        <div class="pill-row" id="cube-n-pills">
          <button class="pill" data-n="2">2</button>
          <button class="pill" data-n="4">4</button>
          <button class="pill" data-n="6">6</button>
          <button class="pill active" data-n="8">8</button>
          <button class="pill" data-n="10">10</button>
          <button class="pill" data-n="11">11</button>
          <button class="pill" data-n="12">12</button>
        </div>

        <p class="section-lbl">Preset Layouts</p>
        <div class="preset-grid" id="cube-presets">
          <button class="preset-pill" data-preset="joyful_face">12-Cube Smiley</button>
          <button class="preset-pill" data-preset="waving_human">Waving Figure (11)</button>
          <button class="preset-pill" data-preset="heart">Heart (10)</button>
          <button class="preset-pill" data-preset="stonehenge">Stone Arch (8)</button>
          <button class="preset-pill" data-preset="brick_pyramid">Brick Pyramid (8)</button>
          <button class="preset-pill active" data-preset="smiley">Smiley (8)</button>
          <button class="preset-pill" data-preset="twin_towers">Twin Towers</button>
          <button class="preset-pill" data-preset="random">Scramble</button>
        </div>

        <div class="painter-wrap">
          <div class="painter-head">
            <span>Target Layout</span>
            <span>Drag to move &middot; Click to stack</span>
          </div>
          <canvas id="cube-canvas" width="340" height="205"></canvas>
        </div>
        <p class="hint-line">Drag cubes on the table, or click any cube to cycle stack height (1&ndash;3).</p>

        <div class="cta-row">
          <button class="btn-primary" id="btn-run-cube">&#9654; Run Robot</button>
          <button class="btn-stop" data-stop="1">&#9632; Stop</button>
        </div>
      </div>

      <!-- TAB 3 MODE B: 3D ROBOT TARGET -->
      <div class="tab-panel" id="panel-puzzle">
        <p class="section-lbl">3D Robot Target Pattern</p>
        <div class="preset-grid" id="puzzle-presets">
          <button class="preset-pill active" data-ppreset="smiley">Smiley</button>
          <button class="preset-pill" data-ppreset="all_on">24-Move Full</button>
          <button class="preset-pill" data-ppreset="random">Random</button>
          <button class="preset-pill" data-ppreset="clear">Clear</button>
        </div>

        <p class="section-lbl">Click Tiles To Set Target</p>
        <div class="lights-grid" id="lights-grid"></div>

        <div class="gf2-strip">
          <span>Lights On: <strong id="lights-lit">8 / 24</strong></span>
          <span>Optimal Moves: <strong id="lights-gf2">12</strong></span>
        </div>
        <p class="hint-line">Choose a target pattern and watch the simulated robot arm press the switches.</p>

        <div class="cta-row">
          <button class="btn-primary" id="btn-run-puzzle">&#9654; Solve with Robot</button>
          <button class="btn-stop" data-stop="1">&#9632; Stop</button>
        </div>
      </div>
    </section>

    <!-- RIGHT LIVE SIMULATION VIEWPORT -->
    <section class="card">
      <div class="theater-top">
        <span class="run-title" id="run-title">Ready: Choose a task or custom layout</span>
        <span class="success-badge" id="success-badge">Ready</span>
      </div>

      <div class="viewport" id="sim-viewport">
        <img id="sim-frame" src="data:{init_mime};base64,{init_preview}" alt="Simulated Robot Frame" />
        <canvas id="sim-canvas" class="sim-canvas" width="1280" height="720" aria-label="Live Simulated Robot Stream"></canvas>
        <div class="target-pip{init_pip_cls}" id="target-pip">
          <span class="target-pip-lbl">Target</span>
          <img id="target-pip-img"{init_pip_src} alt="Target goal state" />
        </div>
        <div class="wake-overlay" id="wake-overlay" role="status" aria-live="polite">
          <div class="wake-spinner" aria-hidden="true"></div>
          <div class="wake-msg" id="wake-msg">Waking NVIDIA L4 GPU&hellip; first run takes ~12&ndash;15s, then streams live</div>
          <div class="wake-timer" id="wake-timer">0s&hellip;</div>
        </div>
        <div class="toast" id="poke-toast"></div>
      </div>

      <div class="metrics-bar">
        <div class="metric-box"><div class="metric-k">Step</div><div class="metric-v" id="m-step">0 / 1500</div></div>
        <div class="metric-box"><div class="metric-k">Progress</div><div class="metric-v" id="m-matched">0 / 8</div></div>
        <div class="metric-box"><div class="metric-k">Plan (8 steps)</div><div class="metric-v" id="m-lat">- ms</div><div class="metric-sub" id="m-lat-step">- ms/step</div></div>
        <div class="metric-box"><div class="metric-k">Noise</div><div class="metric-v" id="m-sigma">0.00 cm</div></div>
      </div>

      <div class="chaos-bar" id="chaos-bar">
        <button class="btn-poke" id="btn-poke">Poke a Cube (+15 cm)</button>
        <div class="slider-wrap">
          <div class="slider-top">
            <span>Pose Noise</span>
            <span id="jitter-val">0.00 cm</span>
          </div>
          <input type="range" id="jitter-slider" min="0" max="2.0" step="0.1" value="0.0" />
          <div class="slider-sub">Push a cube mid-episode or inject 3D pose noise during execution.</div>
        </div>
      </div>
    </section>
  </main>

  <!-- TAB 4: RESULTS & SEEDS -->
  <section class="results-workspace" id="results-workspace">
    <div class="card">
      <div class="rs-cards">
        <div class="rs-card"><div class="rs-val">92.3%</div><div class="rs-name">4-Cube (5M)</div><div class="rs-sub">&plusmn; 3.1% &middot; 8 seeds</div></div>
        <div class="rs-card"><div class="rs-val">89.8%</div><div class="rs-name">4-Cube (1.0M)</div><div class="rs-sub">&plusmn; 1.3% &middot; Task 4: 50%</div></div>
        <div class="rs-card em"><div class="rs-val">87.0%</div><div class="rs-name">8-Cube (5M)</div><div class="rs-sub">&plusmn; 5.8% &middot; 55.8% at 1k steps</div></div>
        <div class="rs-card em"><div class="rs-val">92.5%</div><div class="rs-name">4&times;6 Lights-Out</div><div class="rs-sub">&plusmn; 3.2% &middot; 284/284 exact moves</div></div>
        <div class="rs-card am"><div class="rs-val">26.0%</div><div class="rs-name">16-Cube Model (10M)</div><div class="rs-sub">11.6% full scramble &middot; 12.2/16 avg</div></div>
      </div>

      <p class="section-lbl">Per-Seed Breakdown (8 Seeds &middot; Tasks 1&ndash;5)</p>
      <div class="gfilter-row" id="rs-model-tabs" style="margin-bottom:8px;"></div>
      <div class="rs-tbl-wrap" id="rs-tbl-wrap">Loading seed tables&hellip;</div>

      <div id="rs-curves-wrap" style="display:none;">
        <p class="section-lbl" style="margin-top:18px;">Training Progression</p>
        <div class="rs-curves" id="rs-curves"></div>
      </div>
    </div>
  </section>

  <!-- TAB 5: VIDEO DEMOS (51) -->
  <section class="gallery-workspace" id="gallery-workspace">
    <div class="card">
      <div class="gallery-hero">
        <div class="video-stage">
          <video id="gallery-player" controls playsinline preload="metadata"></video>
          <div class="video-fallback" id="video-fallback">
            <strong id="vf-title">Select a rollout below</strong>
            <span id="vf-sub" style="font-size:12.5px; color:#CBD5E1; max-width:460px;">Configure VIDEO_BASE_URL in Space settings to stream clips directly here.</span>
          </div>
        </div>
        <div>
          <div class="vcard-top" style="margin-bottom:8px;">
            <span class="vcard-cat" id="g-active-cat">Highlight</span>
            <span class="vbadge vbadge-blue" id="g-active-badge">OVERVIEW</span>
          </div>
          <h2 id="g-active-title" style="margin:0 0 6px; font-size:16px; font-weight:600;">W0 Overview</h2>
          <p id="g-active-meta" style="margin:0 0 12px; font-size:13px; color:var(--ink-sec);">12-cube zero-shot smiley, undirected scripted play, official 4-Cube, 8-Cube, and 4x6 benchmarks, zero-shot builds, 16-cube full scramble, and 10 consecutive 8-cube runs.</p>
          <div class="cta-row" style="margin-top:12px;">
            <a class="btn-ghost" id="g-open-link" href="#" target="_blank" rel="noopener" style="text-align:center; flex:1;">Open Full Video &#8599;</a>
          </div>
        </div>
      </div>

      <div class="gfilter-row" id="gfilter-row">
        <button class="gfilter-btn active" data-gcat="all">All (51)</button>
        <button class="gfilter-btn" data-gcat="xlaunch">Highlights (12)</button>
        <button class="gfilter-btn" data-gcat="zeroshot">Generalization &amp; 3D (10)</button>
        <button class="gfilter-btn" data-gcat="official">Official Tasks &amp; Data (19)</button>
        <button class="gfilter-btn" data-gcat="limits">Limits &amp; Failures (10)</button>
      </div>
      <div class="vgrid" id="video-grid"></div>
    </div>
  </section>

  <footer class="space-footer">
    <span>Unmodified <code>ogbench==1.2.2</code> simulation &middot; Actions served remotely</span>
    <a href="/download/verify_remote.py" download="verify_remote.py">Download verify_remote.py</a>
  </footer>
</div>

<script>
(() => {{
  // Silent reviewer token capture: read ?r=<token>, immediately strip URL, keep strictly in JS memory only
  let accessToken = "";
  try {{
    const qs = new URLSearchParams(window.location.search);
    const rTok = (qs.get("r") || "").trim();
    if (rTok) {{
      history.replaceState({{}}, "", window.location.pathname);
      if (rTok.length <= 512 && !/\\s/.test(rTok)) {{
        accessToken = rTok;
      }}
    }}
  }} catch (_) {{}}

  function apiHeaders(extra) {{
    const h = Object.assign({{}}, extra || {{}});
    if (accessToken) h["X-Access-Token"] = accessToken;
    return h;
  }}

  const X_MIN = {TABLE_X_MIN}, X_MAX = {TABLE_X_MAX};
  const Y_MIN = {TABLE_Y_MIN}, Y_MAX = {TABLE_Y_MAX};
  const Z_TIERS = [0.02, 0.06, 0.10];
  const COLORS = {json.dumps(CUBE_HEX_COLORS)};
  const VIDEO_BASE = {json.dumps(_resolve_video_base())};
  const VIDEO_GALLERY = {json.dumps(VIDEO_GALLERY)};

  const state = {{
    tab: "official",
    puzzleMode: "2d",
    envName: "cube-octuple-play-v0",
    taskId: 1,
    nCubes: 8,
    cubePreset: "smiley",
    initXyzs: [],
    goalXyzs: [],
    puzzleBits: new Array(24).fill(0),
    activeRunId: null,
    sse: null,
    runSeq: 0,
    startAbort: null,
    sigmaCm: 0.0,
    dragIdx: -1,
    dragMoved: false,
  }};

  function syncWorkspaceVisibility() {{
    const t = state.tab;
    const isGallery = t === "gallery";
    const isResults = t === "results";
    const isPuzzle = t === "puzzle";
    const showSim = !isGallery && !isResults && (!isPuzzle || state.puzzleMode === "3d");
    const showBrain = isPuzzle && state.puzzleMode === "2d";

    document.getElementById("sim-workspace").classList.toggle("hidden", !showSim);
    document.getElementById("gallery-workspace").classList.toggle("active", isGallery);
    document.getElementById("results-workspace").classList.toggle("active", isResults);
    document.getElementById("puzzle-topbar").classList.toggle("active", isPuzzle);
    document.getElementById("brain-card").classList.toggle("active", showBrain);

    const hintBar = document.getElementById("puzzle-hint-bar");
    if (hintBar && isPuzzle) {{
      hintBar.textContent = state.puzzleMode === "2d"
        ? "Pressing any button flips itself and its up, down, left, and right neighbors. Click tiles to scramble. A green ring marks W0's next move."
        : "Click tiles below to set a target pattern, then run the 3D robot.";
    }}

    if (isGallery) {{
      selectGalleryClip(VIDEO_GALLERY.find(v => v.id === activeClipId) || VIDEO_GALLERY[0]);
    }} else if (isResults) {{
      loadResultsTab();
    }} else {{
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + t));
      document.getElementById("chaos-bar").classList.toggle("active", t === "cube");
      clearToast();
      if (t === "cube") drawCubePainter();
      if (showBrain) renderBrainSvg();
    }}
  }}

  document.querySelectorAll(".tab-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.tab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach(b => {{
        const on = b.dataset.tab === state.tab;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", on ? "true" : "false");
      }});
      syncWorkspaceVisibility();
    }});
  }});

  document.querySelectorAll("[data-pmode]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.puzzleMode = btn.dataset.pmode;
      document.querySelectorAll("[data-pmode]").forEach(b => b.classList.toggle("active", b === btn));
      syncWorkspaceVisibility();
    }});
  }});

  // --- Tab 5 Video Gallery ---
  let galleryCat = "all";
  let activeClipId = VIDEO_GALLERY[0].id;

  function selectGalleryClip(clip) {{
    activeClipId = clip.id;
    document.getElementById("g-active-cat").textContent = clip.cat_label;
    const badgeEl = document.getElementById("g-active-badge");
    badgeEl.textContent = clip.badge;
    badgeEl.className = "vbadge " + clip.badge_cls;
    document.getElementById("g-active-title").textContent = clip.title;
    document.getElementById("g-active-meta").textContent = clip.meta;

    const player = document.getElementById("gallery-player");
    const fb = document.getElementById("video-fallback");
    const openLink = document.getElementById("g-open-link");
    if (VIDEO_BASE) {{
      const base = VIDEO_BASE.replace(/\\/$/, "");
      const url = base + "/" + clip.file;
      if (clip.poster) {{
        player.poster = base + "/" + clip.poster;
      }} else {{
        player.removeAttribute("poster");
      }}
      player.src = url;
      openLink.href = url;
      openLink.style.display = "inline-block";
      fb.classList.add("hidden");
    }} else {{
      player.removeAttribute("poster");
      player.removeAttribute("src");
      player.load();
      openLink.style.display = "none";
      document.getElementById("vf-title").textContent = clip.title;
      fb.classList.remove("hidden");
    }}
    document.querySelectorAll(".vcard").forEach(c => c.classList.toggle("active", c.dataset.cid === clip.id));
  }}

  function renderGalleryGrid() {{
    const grid = document.getElementById("video-grid");
    grid.innerHTML = "";
    const items = galleryCat === "all" ? VIDEO_GALLERY : VIDEO_GALLERY.filter(v => v.cat === galleryCat);
    items.forEach(clip => {{
      const btn = document.createElement("button");
      btn.className = "vcard" + (clip.id === activeClipId ? " active" : "");
      btn.dataset.cid = clip.id;
      btn.innerHTML = `
        <div class="vcard-top">
          <span class="vcard-cat">${{clip.cat_label}}</span>
          <span class="vbadge ${{clip.badge_cls}}">${{clip.badge}}</span>
        </div>
        <p class="vcard-title">${{clip.title}}</p>
        <p class="vcard-meta">${{clip.meta}}</p>`;
      btn.addEventListener("click", () => selectGalleryClip(clip));
      grid.appendChild(btn);
    }});
  }}

  document.querySelectorAll("#gfilter-row .gfilter-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      galleryCat = btn.dataset.gcat;
      document.querySelectorAll("#gfilter-row .gfilter-btn").forEach(b => b.classList.toggle("active", b === btn));
      renderGalleryGrid();
    }});
  }});
  renderGalleryGrid();

  // --- Tab 1 Controls (All-Tasks Segmented Switcher) ---
  const ENV_META = {{
    "cube-octuple-play-v0": {{ label: "8-Cube", cap: 1500, tot: 8, tasks: {{ 1: "Single-cube move", 2: "Full tabletop rearrangement", 3: "Occupied-slot swaps", 4: "Dense multi-cube rearrangement", 5: "Multi-tower vertical stacking" }} }},
    "cube-quadruple-play-v0": {{ label: "4-Cube", cap: 1000, tot: 4, tasks: {{ 1: "Single-cube move", 2: "Two-cube placement", 3: "Three-cube rearrangement", 4: "Full 4-cube rearrangement", 5: "Vertical stacking" }} }},
    "puzzle-4x6-play-v0": {{ label: "4×6 Lights-Out", cap: 1000, tot: 24, tasks: {{ 1: "6-move board", 2: "8-move board", 3: "12-move board", 4: "16-move board", 5: "24-move hardest board" }} }},
  }};
  function syncOfficialTaskMeta() {{
    const m = ENV_META[state.envName] || ENV_META["cube-octuple-play-v0"];
    const tDesc = (m.tasks && m.tasks[state.taskId]) ? m.tasks[state.taskId] : `Task ${{state.taskId}}`;
    const metaEl = document.getElementById("task-meta-line");
    if (metaEl) metaEl.textContent = `${{state.envName}} · Task ${{state.taskId}} (${{tDesc}}) · ${{m.cap.toLocaleString()}}-step limit`;
    if (!state.activeRunId) {{
      document.getElementById("m-step").textContent = `0 / ${{m.cap}}`;
      document.getElementById("m-matched").textContent = `0 / ${{m.tot}}`;
      document.getElementById("run-title").textContent = `Ready: ${{m.label}} · Task ${{state.taskId}}`;
    }}
  }}
  document.querySelectorAll("#env-seg .env-seg-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.envName = btn.dataset.env;
      document.querySelectorAll("#env-seg .env-seg-btn").forEach(b => b.classList.toggle("active", b === btn));
      syncOfficialTaskMeta();
    }});
  }});
  document.querySelectorAll("#task-pills .pill").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.taskId = parseInt(btn.dataset.task, 10);
      document.querySelectorAll("#task-pills .pill").forEach(b => b.classList.toggle("active", b === btn));
      syncOfficialTaskMeta();
    }});
  }});
  syncOfficialTaskMeta();
  document.getElementById("btn-rand-seed").addEventListener("click", () => {{
    document.getElementById("official-seed").value = Math.floor(Math.random() * 9999999);
  }});

  // --- Tab 2 Cube Painter ---
  const canvas = document.getElementById("cube-canvas");
  const ctx = canvas.getContext("2d");

  function worldToPx(x, y) {{
    const padX = 22, padY = 20;
    const u = padX + ((y - Y_MIN) / (Y_MAX - Y_MIN)) * (canvas.width - 2 * padX);
    const v = padY + ((x - X_MIN) / (X_MAX - X_MIN)) * (canvas.height - 2 * padY);
    return [u, v];
  }}
  function pxToWorld(u, v) {{
    const padX = 22, padY = 20;
    const y = Y_MIN + ((u - padX) / (canvas.width - 2 * padX)) * (Y_MAX - Y_MIN);
    const x = X_MIN + ((v - padY) / (canvas.height - 2 * padY)) * (X_MAX - X_MIN);
    return [Math.max(X_MIN, Math.min(X_MAX, x)), Math.max(Y_MIN, Math.min(Y_MAX, y))];
  }}

  function drawCubePainter() {{
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {{
      const gx = (canvas.width / 6) * i;
      ctx.beginPath(); ctx.moveTo(gx, 8); ctx.lineTo(gx, canvas.height - 8); ctx.stroke();
    }}
    for (let j = 1; j < 4; j++) {{
      const gy = (canvas.height / 4) * j;
      ctx.beginPath(); ctx.moveTo(8, gy); ctx.lineTo(canvas.width - 8, gy); ctx.stroke();
    }}
    ctx.strokeStyle = "rgba(226,232,240,0.45)";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(canvas.width / 2, 8); ctx.lineTo(canvas.width / 2, canvas.height - 8); ctx.stroke();

    const order = state.goalXyzs.map((g, i) => [g[2], i]).sort((a, b) => a[0] - b[0]);
    for (const [z, idx] of order) {{
      const [u, v] = worldToPx(state.goalXyzs[idx][0], state.goalXyzs[idx][1]);
      const tier = Math.max(1, Math.min(3, Math.round((z - 0.02) / 0.04) + 1));
      const vy = v - (tier - 1) * 5;
      ctx.fillStyle = "rgba(15,23,42,0.55)";
      ctx.fillRect(u - 11, vy - 9, 24, 24);
      ctx.fillStyle = COLORS[idx % COLORS.length];
      ctx.fillRect(u - 12, vy - 12, 24, 24);
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.6;
      ctx.strokeRect(u - 12, vy - 12, 24, 24);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "bold 10px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(tier > 1 ? `L${{tier}}` : String(idx + 1), u, vy);
    }}
  }}

  async function loadCubePreset(presetName, nCubes) {{
    const seed = Math.floor(Math.random() * 99999);
    const res = await fetch(`/api/presets/cube?name=${{encodeURIComponent(presetName)}}&n=${{nCubes}}&seed=${{seed}}`);
    const data = await res.json();
    state.nCubes = data.n_cubes;
    document.querySelectorAll("#cube-n-pills .pill").forEach(b => {{
      b.classList.toggle("active", parseInt(b.dataset.n, 10) === state.nCubes);
    }});
    state.initXyzs = data.init_xyzs;
    state.goalXyzs = data.goal_xyzs;
    drawCubePainter();
  }}

  function canvasCoords(ev) {{
    const rect = canvas.getBoundingClientRect();
    return [
      ((ev.clientX - rect.left) / rect.width) * canvas.width,
      ((ev.clientY - rect.top) / rect.height) * canvas.height,
    ];
  }}

  canvas.addEventListener("pointerdown", ev => {{
    const [u, v] = canvasCoords(ev);
    let best = -1, bestD = 22;
    state.goalXyzs.forEach((g, i) => {{
      const [gu, gv] = worldToPx(g[0], g[1]);
      const d = Math.hypot(u - gu, v - gv);
      if (d < bestD) {{ bestD = d; best = i; }}
    }});
    state.dragIdx = best;
    state.dragMoved = false;
  }});

  canvas.addEventListener("pointermove", ev => {{
    if (state.dragIdx < 0) return;
    const [u, v] = canvasCoords(ev);
    const [wx, wy] = pxToWorld(u, v);
    state.goalXyzs[state.dragIdx][0] = Number(wx.toFixed(4));
    state.goalXyzs[state.dragIdx][1] = Number(wy.toFixed(4));
    state.dragMoved = true;
    drawCubePainter();
  }});

  window.addEventListener("pointerup", () => {{
    if (state.dragIdx >= 0 && !state.dragMoved) {{
      const curZ = state.goalXyzs[state.dragIdx][2];
      const tierIdx = Math.round((curZ - 0.02) / 0.04);
      state.goalXyzs[state.dragIdx][2] = Z_TIERS[(tierIdx + 1) % 3];
      drawCubePainter();
    }}
    state.dragIdx = -1;
  }});

  document.querySelectorAll("#cube-n-pills .pill").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.nCubes = parseInt(btn.dataset.n, 10);
      document.querySelectorAll("#cube-n-pills .pill").forEach(b => b.classList.toggle("active", b === btn));
      loadCubePreset(state.cubePreset, state.nCubes);
    }});
  }});
  document.querySelectorAll("#cube-presets .preset-pill").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.cubePreset = btn.dataset.preset;
      document.querySelectorAll("#cube-presets .preset-pill").forEach(b => b.classList.toggle("active", b === btn));
      loadCubePreset(state.cubePreset, state.nCubes);
    }});
  }});

  // --- Tab 3 3D Target Lights Grid ---
  const gridEl = document.getElementById("lights-grid");
  for (let i = 0; i < 24; i++) {{
    const cell = document.createElement("button");
    cell.className = "light-cell";
    cell.dataset.idx = String(i);
    cell.setAttribute("aria-label", `Light button ${{i + 1}}`);
    cell.addEventListener("click", async () => {{
      state.puzzleBits[i] = state.puzzleBits[i] ? 0 : 1;
      renderLightsGrid();
      await refreshGf2Count();
    }});
    gridEl.appendChild(cell);
  }}

  function renderLightsGrid() {{
    let lit = 0;
    gridEl.querySelectorAll(".light-cell").forEach((c, i) => {{
      const on = Boolean(state.puzzleBits[i]);
      if (on) lit++;
      c.classList.toggle("on", on);
    }});
    document.getElementById("lights-lit").textContent = `${{lit}} / 24`;
  }}

  async function refreshGf2Count() {{
    const res = await fetch("/api/gf2_count", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{init_bits: new Array(24).fill(0), goal_bits: state.puzzleBits}}),
    }});
    const data = await res.json();
    document.getElementById("lights-gf2").textContent = String(data.gf2_presses);
  }}

  async function loadPuzzlePreset(name) {{
    const seed = Math.floor(Math.random() * 99999);
    const res = await fetch(`/api/presets/puzzle?name=${{encodeURIComponent(name)}}&seed=${{seed}}`);
    const data = await res.json();
    state.puzzleBits = data.goal_bits;
    renderLightsGrid();
    document.getElementById("lights-gf2").textContent = String(data.gf2_presses);
  }}

  document.querySelectorAll("#puzzle-presets .preset-pill").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll("#puzzle-presets .preset-pill").forEach(b => b.classList.toggle("active", b === btn));
      loadPuzzlePreset(btn.dataset.ppreset);
    }});
  }});

  // --- Rollout Streaming ---
  function setBadge(text, cls) {{
    const el = document.getElementById("success-badge");
    el.textContent = text;
    el.className = "success-badge " + (cls || "");
  }}
  function clearToast() {{
    const t = document.getElementById("poke-toast");
    clearTimeout(t._timer);
    t.classList.remove("show");
  }}
  function showToast(msg) {{
    const t = document.getElementById("poke-toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(t._timer);
    t._timer = setTimeout(() => t.classList.remove("show"), 3600);
  }}

  const RUN_BTN_LABELS = {{
    "btn-run-official": "\u25B6 Run Live",
    "btn-run-cube": "\u25B6 Run Robot",
    "btn-run-puzzle": "\u25B6 Solve with Robot",
  }};

  function setRunButtonsBusy(busy) {{
    Object.keys(RUN_BTN_LABELS).forEach(id => {{
      const el = document.getElementById(id);
      if (!el) return;
      el.disabled = Boolean(busy);
      el.textContent = busy ? "Waking GPU..." : RUN_BTN_LABELS[id];
    }});
  }}

  let wakeTimerInterval = null;
  let wakeStartMs = 0;

  function showWakeOverlay() {{
    const ov = document.getElementById("wake-overlay");
    const tm = document.getElementById("wake-timer");
    if (!ov) return;
    if (wakeTimerInterval) {{ clearInterval(wakeTimerInterval); wakeTimerInterval = null; }}
    wakeStartMs = Date.now();
    if (tm) tm.textContent = "0s\u2026";
    ov.classList.add("show");
    wakeTimerInterval = setInterval(() => {{
      const elapsed = Math.max(1, Math.floor((Date.now() - wakeStartMs) / 1000));
      if (tm) tm.textContent = `${{elapsed}}s\u2026`;
    }}, 250);
  }}

  function hideWakeOverlay() {{
    const ov = document.getElementById("wake-overlay");
    if (wakeTimerInterval) {{ clearInterval(wakeTimerInterval); wakeTimerInterval = null; }}
    if (ov) ov.classList.remove("show");
  }}

  function setTargetPip(goalB64, goalMime) {{
    const box = document.getElementById("target-pip");
    const img = document.getElementById("target-pip-img");
    if (!box || !img) return;
    if (goalB64) {{
      const mime = goalMime || "image/jpeg";
      img.src = `data:${{mime}};base64,${{goalB64}}`;
      box.classList.add("show");
    }} else {{
      box.classList.remove("show");
      img.removeAttribute("src");
    }}
  }}

  // Smooth 30 FPS client-side createImageBitmap + <canvas> requestAnimationFrame jitter buffer
  const TARGET_RENDER_FPS = 30;
  const BASE_FRAME_MS = 1000 / TARGET_RENDER_FPS;
  const PREROLL_FRAMES = 3;
  const simCanvas = document.getElementById("sim-canvas");
  const simCtx = simCanvas ? simCanvas.getContext("2d", {{alpha: false}}) : null;
  const simViewport = document.getElementById("sim-viewport");
  const frameBuf = {{
    queue: [],
    rafId: null,
    lastDrawMs: 0,
    firstDrawn: false,
    primed: false,
    streamDone: false,
  }};

  function b64ToBlob(b64, mime) {{
    const bin = atob(b64);
    const n = bin.length;
    const bytes = new Uint8Array(n);
    for (let i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], {{type: mime || "image/webp"}});
  }}

  function closeSlotBitmap(slot) {{
    if (slot && slot.bitmap && typeof slot.bitmap.close === "function") {{
      try {{ slot.bitmap.close(); }} catch (_) {{}}
    }}
    if (slot) slot.bitmap = null;
  }}

  function resetFrameBuffer(restoreIdle) {{
    if (frameBuf.rafId !== null) {{
      cancelAnimationFrame(frameBuf.rafId);
      frameBuf.rafId = null;
    }}
    for (let i = 0; i < frameBuf.queue.length; i++) closeSlotBitmap(frameBuf.queue[i]);
    frameBuf.queue = [];
    frameBuf.lastDrawMs = 0;
    frameBuf.firstDrawn = false;
    frameBuf.primed = false;
    frameBuf.streamDone = false;
    if (restoreIdle && simViewport) simViewport.classList.remove("streaming");
  }}

  function applyFrameTelemetry(d) {{
    document.getElementById("m-step").textContent = `${{d.step}} / ${{d.max_steps}}`;
    document.getElementById("m-matched").textContent = `${{d.matched}} / ${{d.total}}`;
    const latMs = Number(d.latency_ms || 0);
    document.getElementById("m-lat").textContent = latMs > 0 ? `${{latMs.toFixed(1)}} ms` : "- ms";
    const latStepEl = document.getElementById("m-lat-step");
    if (latStepEl) latStepEl.textContent = latMs > 0 ? `${{(latMs / 8).toFixed(1)}} ms/step` : "- ms/step";
    document.getElementById("m-sigma").textContent = `${{Number(d.sigma_cm || 0).toFixed(2)}} cm`;
    if (d.poke_event) showToast(d.poke_event);
    if (d.solved) {{
      setBadge("Solved", "badge-solved");
    }} else if (d.done) {{
      setBadge("Time Limit", "badge-timeout");
    }}
  }}

  function paintSlot(slot) {{
    hideWakeOverlay();
    if (slot.bitmap && simCanvas && simCtx) {{
      if (simCanvas.width !== slot.bitmap.width || simCanvas.height !== slot.bitmap.height) {{
        simCanvas.width = slot.bitmap.width;
        simCanvas.height = slot.bitmap.height;
      }}
      simCtx.drawImage(slot.bitmap, 0, 0);
      if (simViewport) simViewport.classList.add("streaming");
      closeSlotBitmap(slot);
    }} else if (slot.fallbackSrc) {{
      if (simViewport) simViewport.classList.remove("streaming");
      document.getElementById("sim-frame").src = slot.fallbackSrc;
    }}
    applyFrameTelemetry(slot.meta);
  }}

  function countReadyFront() {{
    let c = 0;
    for (let i = 0; i < frameBuf.queue.length; i++) {{
      if (frameBuf.queue[i].ready) c += 1;
      else break;
    }}
    return c;
  }}

  function tickFrameBuffer(now) {{
    frameBuf.rafId = null;
    while (frameBuf.queue.length && frameBuf.queue[0].failed) {{
      frameBuf.queue.shift();
    }}
    const readyCount = countReadyFront();
    if (readyCount > 0) {{
      if (!frameBuf.firstDrawn) {{
        paintSlot(frameBuf.queue.shift());
        frameBuf.firstDrawn = true;
        frameBuf.lastDrawMs = now;
      }} else {{
        if (!frameBuf.primed && (readyCount >= PREROLL_FRAMES || frameBuf.streamDone)) {{
          frameBuf.primed = true;
          frameBuf.lastDrawMs = now - BASE_FRAME_MS;
        }}
        if (frameBuf.primed) {{
          const intervalMs = readyCount > 20 ? 18 : (readyCount > 10 ? 24 : BASE_FRAME_MS);
          if ((now - frameBuf.lastDrawMs) >= intervalMs) {{
            paintSlot(frameBuf.queue.shift());
            frameBuf.lastDrawMs = now;
          }}
        }}
      }}
    }}
    if (frameBuf.queue.length > 0 || !frameBuf.streamDone) {{
      frameBuf.rafId = requestAnimationFrame(tickFrameBuffer);
    }}
  }}

  function ensureRafRunning() {{
    if (frameBuf.rafId === null) {{
      frameBuf.rafId = requestAnimationFrame(tickFrameBuffer);
    }}
  }}

  function enqueueFrame(seq, d) {{
    const mime = d.mime || "image/jpeg";
    const slot = {{seq, meta: d, bitmap: null, fallbackSrc: "", ready: false, failed: false}};
    frameBuf.queue.push(slot);
    ensureRafRunning();
    if (typeof createImageBitmap === "function" && simCanvas && simCtx) {{
      try {{
        const blob = b64ToBlob(d.frame, mime);
        createImageBitmap(blob).then(bmp => {{
          if (seq !== state.runSeq) {{
            if (bmp && typeof bmp.close === "function") bmp.close();
            slot.failed = true;
            return;
          }}
          slot.bitmap = bmp;
          slot.ready = true;
          ensureRafRunning();
        }}).catch(() => {{
          slot.fallbackSrc = `data:${{mime}};base64,${{d.frame}}`;
          slot.ready = true;
          ensureRafRunning();
        }});
      }} catch (_) {{
        slot.fallbackSrc = `data:${{mime}};base64,${{d.frame}}`;
        slot.ready = true;
      }}
    }} else {{
      slot.fallbackSrc = `data:${{mime}};base64,${{d.frame}}`;
      slot.ready = true;
    }}
  }}

  async function stopActiveRun() {{
    state.runSeq += 1;
    resetFrameBuffer(false);
    if (state.startAbort) {{
      try {{ state.startAbort.abort(); }} catch (_) {{}}
      state.startAbort = null;
    }}
    hideWakeOverlay();
    setRunButtonsBusy(false);
    if (state.sse) {{ state.sse.close(); state.sse = null; }}
    if (state.activeRunId) {{
      const rid = state.activeRunId;
      state.activeRunId = null;
      await fetch(`/api/run/${{rid}}/stop`, {{method: "POST", keepalive: true}}).catch(() => {{}});
    }}
  }}

  window.addEventListener("pagehide", () => {{
    resetFrameBuffer(false);
    hideWakeOverlay();
    if (state.sse) {{ try {{ state.sse.close(); }} catch (_) {{}} state.sse = null; }}
    if (state.activeRunId) {{
      const url = `/api/run/${{state.activeRunId}}/stop`;
      state.activeRunId = null;
      if (navigator.sendBeacon) {{
        navigator.sendBeacon(url, "");
      }} else {{
        fetch(url, {{method: "POST", keepalive: true}}).catch(() => {{}});
      }}
    }}
  }});

  async function launchRun(payload) {{
    // Close any prior EventSource & abort any in-flight start BEFORE launching the new request.
    const seq = ++state.runSeq;
    resetFrameBuffer(false);
    if (state.startAbort) {{
      try {{ state.startAbort.abort(); }} catch (_) {{}}
      state.startAbort = null;
    }}
    if (state.sse) {{ state.sse.close(); state.sse = null; }}
    if (state.activeRunId) {{
      const prevRid = state.activeRunId;
      state.activeRunId = null;
      fetch(`/api/run/${{prevRid}}/stop`, {{method: "POST", keepalive: true}}).catch(() => {{}});
    }}

    const ctrl = new AbortController();
    state.startAbort = ctrl;
    clearToast();
    setRunButtonsBusy(true);
    showWakeOverlay();
    setBadge("Waking GPU...", "badge-running");

    let res, info;
    try {{
      res = await fetch("/api/run/start", {{
        method: "POST",
        headers: apiHeaders({{"Content-Type": "application/json"}}),
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      }});
      info = await res.json();
    }} catch (err) {{
      if (seq === state.runSeq) {{
        state.startAbort = null;
        hideWakeOverlay();
        setRunButtonsBusy(false);
        if (!err || err.name !== "AbortError") {{
          setBadge("Error", "badge-timeout");
          showToast("Failed to start rollout");
        }}
      }}
      return;
    }}

    if (seq !== state.runSeq) {{
      if (res && res.ok && info && info.run_id) {{
        fetch(`/api/run/${{info.run_id}}/stop`, {{method: "POST", keepalive: true}}).catch(() => {{}});
      }}
      return;
    }}
    state.startAbort = null;
    setRunButtonsBusy(false);

    if (!res.ok || info.error) {{
      hideWakeOverlay();
      setBadge(res.status === 429 ? "Daily Limit" : "Error", "badge-timeout");
      showToast(info.error || "Failed to start rollout");
      return;
    }}
    state.activeRunId = info.run_id;
    document.getElementById("run-title").textContent = info.label;
    setBadge("Running", "badge-running");
    const sse = new EventSource(`/api/run/${{info.run_id}}/stream`);
    state.sse = sse;
    sse.onmessage = ev => {{
      if (seq !== state.runSeq) {{ sse.close(); return; }}
      const d = JSON.parse(ev.data);
      if (d.goal_frame) setTargetPip(d.goal_frame, d.goal_mime || d.mime);
      if (d.error) {{
        resetFrameBuffer(false);
        hideWakeOverlay();
        setBadge("Error", "badge-timeout");
        showToast(d.error);
        sse.close();
        if (state.sse === sse) state.sse = null;
        if (state.activeRunId === info.run_id) state.activeRunId = null;
        return;
      }}
      if (d.frame) {{
        enqueueFrame(seq, d);
      }} else {{
        applyFrameTelemetry(d);
      }}
      if (d.done) {{
        frameBuf.streamDone = true;
        ensureRafRunning();
        hideWakeOverlay();
        sse.close();
        if (state.sse === sse) state.sse = null;
        if (state.activeRunId === info.run_id) state.activeRunId = null;
      }}
    }};
    sse.onerror = () => {{
      if (seq === state.runSeq) {{
        frameBuf.streamDone = true;
        ensureRafRunning();
        hideWakeOverlay();
      }}
      sse.close();
      if (state.sse === sse) state.sse = null;
    }};
  }}

  document.getElementById("btn-run-official").addEventListener("click", () => {{
    launchRun({{
      mode: "official",
      env_name: state.envName,
      task_id: state.taskId,
      seed: parseInt(document.getElementById("official-seed").value || "42", 10),
    }});
  }});
  document.getElementById("btn-run-cube").addEventListener("click", () => {{
    launchRun({{
      mode: "cube_sandbox",
      n_cubes: state.nCubes,
      preset: state.cubePreset,
      init_xyzs: state.initXyzs,
      goal_xyzs: state.goalXyzs,
      sigma_cm: state.sigmaCm,
      seed: Math.floor(Math.random() * 99999),
    }});
  }});
  document.getElementById("btn-run-puzzle").addEventListener("click", () => {{
    launchRun({{
      mode: "puzzle_sandbox",
      init_bits: new Array(24).fill(0),
      goal_bits: state.puzzleBits,
      seed: Math.floor(Math.random() * 99999),
    }});
  }});
  document.querySelectorAll("[data-stop]").forEach(b => b.addEventListener("click", () => {{
    stopActiveRun();
    setBadge("Stopped", "");
  }}));

  document.getElementById("btn-poke").addEventListener("click", async () => {{
    if (!state.activeRunId) {{ showToast("Start a cube run first, then click Poke."); return; }}
    await fetch(`/api/run/${{state.activeRunId}}/poke`, {{method: "POST"}});
  }});
  document.getElementById("jitter-slider").addEventListener("input", async ev => {{
    const val = parseFloat(ev.target.value);
    state.sigmaCm = val;
    document.getElementById("jitter-val").textContent = `${{val.toFixed(2)}} cm`;
    document.getElementById("m-sigma").textContent = `${{val.toFixed(2)}} cm`;
    if (state.activeRunId) {{
      await fetch(`/api/run/${{state.activeRunId}}/jitter`, {{
        method: "POST",
        headers: {{"Content-Type": "application/json"}},
        body: JSON.stringify({{sigma_cm: val}}),
      }});
    }}
  }});

  // --- Tab 3 2D Instant Board ---
  const brain = {{
    cur: new Array(24).fill(0),
    goal: new Array(24).fill(0),
    rankings: new Array(24).fill(0),
    bestBtn: -1,
    moves: 0,
    solving: false,
  }};

  function applyLightsPress(arr, idx) {{
    const r = Math.floor(idx / 6), c = idx % 6;
    [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]].forEach(([dr, dc]) => {{
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < 4 && nc >= 0 && nc < 6) {{
        const ni = nr * 6 + nc;
        arr[ni] = arr[ni] ? 0 : 1;
      }}
    }});
  }}

  function renderBrainSvg() {{
    const svg = document.getElementById("brain-svg");
    const ns = "http://www.w3.org/2000/svg";
    svg.innerHTML = "";
    const litCount = brain.cur.reduce((a, b) => a + b, 0);
    document.getElementById("brain-moves").textContent = String(brain.moves);
    document.getElementById("brain-on").textContent = `${{litCount}} / 24`;

    const defs = document.createElementNS(ns, "defs");
    defs.innerHTML = `<filter id="optGlow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="3" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>`;
    svg.appendChild(defs);

    const cw = 58, ch = 58, gap = 9, ox = 14, oy = 11;
    for (let r = 0; r < 4; r++) {{
      for (let c = 0; c < 6; c++) {{
        const i = r * 6 + c;
        const x = ox + c * (cw + gap);
        const y = oy + r * (ch + gap);
        const cx = x + cw / 2;
        const cy = y + ch / 2;
        const on = Boolean(brain.cur[i]);
        const isBest = litCount > 0 && i === brain.bestBtn;

        const g = document.createElementNS(ns, "g");
        g.setAttribute("data-bidx", String(i));
        g.style.cursor = "pointer";

        const tile = document.createElementNS(ns, "rect");
        tile.setAttribute("x", String(x));
        tile.setAttribute("y", String(y));
        tile.setAttribute("width", String(cw));
        tile.setAttribute("height", String(ch));
        tile.setAttribute("rx", "9");
        tile.setAttribute("fill", "#FFFFFF");
        tile.setAttribute("stroke", isBest ? "#10B981" : "#94A3B8");
        tile.setAttribute("stroke-width", isBest ? "2.6" : "1.2");
        g.appendChild(tile);

        if (isBest) {{
          const ring = document.createElementNS(ns, "circle");
          ring.setAttribute("cx", String(cx));
          ring.setAttribute("cy", String(cy));
          ring.setAttribute("r", "23");
          ring.setAttribute("fill", "rgba(16, 185, 129, 0.14)");
          ring.setAttribute("stroke", "#10B981");
          ring.setAttribute("stroke-width", "3.6");
          ring.setAttribute("filter", "url(#optGlow)");
          g.appendChild(ring);
        }}

        const btnCircle = document.createElementNS(ns, "circle");
        btnCircle.setAttribute("cx", String(cx));
        btnCircle.setAttribute("cy", String(cy));
        btnCircle.setAttribute("r", "16.5");
        btnCircle.setAttribute("fill", on ? "#2563EB" : "#DC2626");
        btnCircle.setAttribute("stroke", on ? "#1D4ED8" : "#991B1B");
        btnCircle.setAttribute("stroke-width", "1.6");
        g.appendChild(btnCircle);

        const sheen = document.createElementNS(ns, "circle");
        sheen.setAttribute("cx", String(cx - 5));
        sheen.setAttribute("cy", String(cy - 5));
        sheen.setAttribute("r", "4");
        sheen.setAttribute("fill", "rgba(255,255,255,0.34)");
        g.appendChild(sheen);

        g.addEventListener("click", async () => {{
          if (brain.solving) return;
          applyLightsPress(brain.cur, i);
          brain.moves += 1;
          await refreshBrainHint();
        }});
        svg.appendChild(g);
      }}
    }}
  }}

  // --- Tab 4 Results & Seeds ---
  let resultsLoaded = false;
  async function loadResultsTab() {{
    if (resultsLoaded) return;
    const tabsEl = document.getElementById("rs-model-tabs");
    const tblWrap = document.getElementById("rs-tbl-wrap");
    const curvesEl = document.getElementById("rs-curves");
    if (!tabsEl || !tblWrap || !curvesEl) return;
    let payload;
    try {{
      const r = await fetch("/api/results_data");
      payload = await r.json();
    }} catch (e) {{
      tblWrap.textContent = "Unable to load results_data.json.";
      return;
    }}
    resultsLoaded = true;
    const models = Array.isArray(payload.models) ? payload.models : Object.values(payload.models || {{}});
    function renderSeeds(idx) {{
      const m = models[idx];
      if (!m) return;
      tabsEl.querySelectorAll("button").forEach((b, i) => b.classList.toggle("active", i === idx));
      const seeds = m.per_seed || m.seeds || [];
      const rows = seeds.map(s => {{
        const split = (s.split || "").toLowerCase() === "fixed" ? "Fixed" : "Held-out";
        const sr = Number(s.sr_pct).toFixed(1);
        const pt = s.per_task || {{}};
        const tCells = ["T1", "T2", "T3", "T4", "T5"].map(k => pt[k] !== undefined ? `${{Number(pt[k]).toFixed(0)}}%` : "-");
        const solvedStr = s.n_solved !== undefined && s.n_eps !== undefined ? `${{s.n_solved}}/${{s.n_eps}}` : "-";
        return `<tr><td><code>${{s.seed}}</code></td><td>${{split}}</td><td style="font-weight:700; color:var(--blue);">${{sr}}% <span style="font-weight:400; color:var(--muted);">(${{solvedStr}})</span></td><td>${{tCells.join(" / ")}}</td></tr>`;
      }}).join("");
      const sumAll = (m.summary && m.summary.all) || {{}};
      tblWrap.innerHTML = `<table class="rs-tbl"><thead><tr><th>Seed</th><th>Split</th><th>Success Rate</th><th>Tasks 1&ndash;5 (T1&ndash;T5)</th></tr></thead><tbody>${{rows}}</tbody></table>
        <p style="font-size:12px; color:var(--muted); margin:8px 0 0;"><strong>${{m.name || m.short_name}}:</strong> ${{Number(sumAll.sr_mean || 0).toFixed(2)}} &plusmn; ${{Number(sumAll.sr_std || 0).toFixed(2)}}% (${{sumAll.pooled_ok}}/${{sumAll.pooled_n}} episodes).</p>`;
    }}
    tabsEl.innerHTML = "";
    models.forEach((m, i) => {{
      const b = document.createElement("button");
      b.className = "gfilter-btn" + (i === 0 ? " active" : "");
      b.textContent = m.id === "cube_16_10m" ? "16-Cube Model (10M)" : (m.short_name || m.name || m.id || `Model ${{i + 1}}`);
      b.addEventListener("click", () => renderSeeds(i));
      tabsEl.appendChild(b);
    }});
    if (models.length) renderSeeds(0);

    const curvesWrap = document.getElementById("rs-curves-wrap");
    const curves = Array.isArray(payload.training_curves) ? payload.training_curves : [];
    const COLORS = ["#2563EB", "#10B981", "#0891B2", "#D97706"];
    curvesEl.innerHTML = "";
    if (curvesWrap) curvesWrap.style.display = curves.length > 0 ? "" : "none";
    curves.forEach((cv, ci) => {{
      const ms = cv.eval_milestones || [];
      const tl = cv.train_loss_curve || cv.loss_curve || [];
      const xFrac = p => Math.max(0, Math.min(1, Number((p && p.progress_pct) || 0) / 100));
      const isProbe = p => Boolean(p && (p.is_probe === true || p.kind === "probe" || p.kind === "sub_probe"));
      const col = COLORS[ci % COLORS.length];
      const W = 440, H = 185, PL = 40, PR = 16, PT = 12, PB = 28;
      const sx = f => PL + Math.max(0, Math.min(1, Number(f))) * (W - PL - PR);
      const syPct = y => H - PB - (Math.max(0, Math.min(100, Number(y))) / 100) * (H - PT - PB);
      const fullPts = ms.filter(p => !isProbe(p));
      const probePts = ms.filter(p => isProbe(p));
      const lineMap = new Map();
      fullPts.forEach(p => lineMap.set(xFrac(p).toFixed(4), p));
      const linePts = Array.from(lineMap.values()).sort((a, b) => xFrac(a) - xFrac(b));
      const poly = linePts.map(p => `${{sx(xFrac(p)).toFixed(1)}},${{syPct(p.sr_pct).toFixed(1)}}`).join(" ");
      const fullDots = fullPts.map((p, idx) => `<circle cx="${{sx(xFrac(p)).toFixed(1)}}" cy="${{syPct(p.sr_pct).toFixed(1)}}" r="${{idx === fullPts.length - 1 ? "4.4" : "3.4"}}" fill="${{col}}" stroke="#FFF" stroke-width="1.3"><title>${{String(p.label || "Eval")}}: ${{Number(p.sr_pct).toFixed(1)}}%</title></circle>`).join("");
      const probeMarks = probePts.map(p => {{
        const px = sx(xFrac(p)), py = syPct(p.sr_pct);
        return `<polygon points="${{px.toFixed(1)}},${{(py - 4).toFixed(1)}} ${{(px + 4).toFixed(1)}},${{py.toFixed(1)}} ${{px.toFixed(1)}},${{(py + 4).toFixed(1)}} ${{(px - 4).toFixed(1)}},${{py.toFixed(1)}}" fill="#FFF" stroke="${{col}}" stroke-width="1.5"><title>${{String(p.label || "Probe")}}: ${{Number(p.sr_pct).toFixed(1)}}%</title></polygon>`;
      }}).join("");
      let lossOverlay = "";
      if (tl.length > 1) {{
        const lossVal = p => Number((p && p.rel_loss) || 0);
        const maxL = Math.max(1.0, ...tl.map(lossVal));
        const lPoly = tl.map(p => `${{sx(xFrac(p)).toFixed(1)}},${{(H - PB - (lossVal(p) / maxL) * (H - PT - PB) * 0.85).toFixed(1)}}`).join(" ");
        lossOverlay = `<polyline fill="none" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.65" points="${{lPoly}}" />`;
      }}
      const finalSr = cv.final_sr_pct !== undefined ? cv.final_sr_pct
        : (linePts.length ? linePts[linePts.length - 1].sr_pct : 0);
      const grid = [0, 25, 50, 75, 100].map(v => `<line x1="${{PL}}" y1="${{syPct(v).toFixed(1)}}" x2="${{W - PR}}" y2="${{syPct(v).toFixed(1)}}" stroke="#E2E8F0" stroke-width="1"/><text x="${{PL - 5}}" y="${{(syPct(v) + 3.5).toFixed(1)}}" font-size="9.5" fill="#64748B" text-anchor="end">${{v}}%</text>`).join("");
      const box = document.createElement("div");
      box.className = "rs-curve-box";
      const legendParts = [
        `Final 8-seed: ${{Number(finalSr || 0).toFixed(2)}}%`,
        "solid line: eval success",
      ];
      if (probePts.length) legendParts.push("diamonds: sub-probes");
      if (tl.length > 1) legendParts.push("dashed line: relative loss");
      const noteHtml = cv.note ? `<div class="sub" style="margin:6px 0 0;">${{cv.note}}</div>` : "";
      box.innerHTML = `<h4>${{cv.label}}</h4>
        <div class="sub">${{legendParts.join(" &middot; ")}}</div>
        <svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:auto; display:block;" xmlns="http://www.w3.org/2000/svg">
          ${{grid}}${{lossOverlay}}${{linePts.length > 1 ? `<polyline fill="none" stroke="${{col}}" stroke-width="2.3" points="${{poly}}" />` : ""}}${{probeMarks}}${{fullDots}}
          <text x="${{PL}}" y="${{H - 7}}" font-size="9.5" fill="#64748B">0%</text>
          <text x="${{(PL + W - PR) / 2}}" y="${{H - 7}}" font-size="9.5" fill="#64748B" text-anchor="middle">Training progress</text>
          <text x="${{W - PR}}" y="${{H - 7}}" font-size="9.5" fill="#64748B" text-anchor="end">100%</text>
        </svg>${{noteHtml}}`;
      curvesEl.appendChild(box);
    }});
  }}

  async function refreshBrainHint() {{
    const litCount = brain.cur.reduce((a, b) => a + b, 0);
    if (litCount === 0) {{
      brain.bestBtn = -1;
      brain.rankings = new Array(24).fill(0);
      document.getElementById("brain-status").textContent = brain.moves > 0 ? `Solved in ${{brain.moves}} moves` : "Board clear: click Scramble";
      renderBrainSvg();
      return null;
    }}
    const res = await fetch("/api/puzzle_hint", {{
      method: "POST",
      headers: apiHeaders({{"Content-Type": "application/json"}}),
      body: JSON.stringify({{cur_lights: brain.cur, goal_lights: brain.goal}}),
    }});
    const data = await res.json();
    if (!res.ok || data.error) {{
      document.getElementById("brain-status").textContent = data.error || "Hint unavailable";
      renderBrainSvg();
      return null;
    }}
    brain.bestBtn = data.best_button;
    brain.rankings = data.rankings;
    document.getElementById("brain-lat").textContent = `${{Number(data.latency_ms || 0).toFixed(1)}} ms`;
    document.getElementById("brain-status").textContent = "W0 optimal move highlighted in green";
    renderBrainSvg();
    return data;
  }}

  async function scrambleBrain(nPresses = 9) {{
    brain.solving = false;
    brain.cur = new Array(24).fill(0);
    brain.moves = 0;
    const picked = new Set();
    while (picked.size < nPresses) picked.add(Math.floor(Math.random() * 24));
    picked.forEach(idx => applyLightsPress(brain.cur, idx));
    await refreshBrainHint();
  }}

  document.getElementById("btn-brain-scramble").addEventListener("click", () => scrambleBrain(9));
  document.getElementById("btn-brain-clear").addEventListener("click", () => {{
    brain.solving = false;
    brain.cur = new Array(24).fill(0);
    brain.moves = 0;
    refreshBrainHint();
  }});
  document.getElementById("btn-brain-autosolve").addEventListener("click", async () => {{
    if (brain.solving) {{ brain.solving = false; return; }}
    if (brain.cur.reduce((a, b) => a + b, 0) === 0) await scrambleBrain(9);
    brain.solving = true;
    const btn = document.getElementById("btn-brain-autosolve");
    btn.textContent = "Stop";
    let guard = 0;
    while (brain.solving && brain.cur.reduce((a, b) => a + b, 0) > 0 && guard < 30) {{
      const h = await refreshBrainHint();
      if (!h || !brain.solving) break;
      await new Promise(r => setTimeout(r, 210));
      if (!brain.solving) break;
      applyLightsPress(brain.cur, h.best_button);
      brain.moves += 1;
      guard += 1;
    }}
    brain.solving = false;
    btn.textContent = "Auto-Solve";
    await refreshBrainHint();
  }});

  loadCubePreset("smiley", 8);
  loadPuzzlePreset("smiley");
  scrambleBrain(8);
}})();
</script>
</body>
</html>"""


def _sse_stream(run: RolloutRun) -> Generator[bytes, None, None]:
    try:
        while True:
            try:
                item = run.events.get(timeout=15.0)
            except queue.Empty:
                if run.done:
                    break
                yield b": keepalive\n\n"
                continue
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n".encode("utf-8")
    finally:
        run.stop_event.set()


async def _sse_stream_async(run: RolloutRun, request: Any) -> AsyncGenerator[bytes, None]:
    """Async SSE generator that immediately sets `run.stop_event` on client disconnect / tab close."""
    last_ping = time.monotonic()
    try:
        while True:
            if await request.is_disconnected():
                break
            try:
                item = await asyncio.to_thread(run.events.get, True, 0.25)
            except queue.Empty:
                if run.done:
                    break
                if (time.monotonic() - last_ping) >= 15.0:
                    last_ping = time.monotonic()
                    yield b": keepalive\n\n"
                continue
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n".encode("utf-8")
    finally:
        run.stop_event.set()


# ---------------------------------------------------------------------------
# FastAPI Production App (HF Docker Space: uvicorn app:app --port 7860)
# ---------------------------------------------------------------------------
try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse

    app = FastAPI(title="W0 Live Demo", docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": "Invalid request payload."}, status_code=400)

    @app.exception_handler(Exception)
    async def _generic_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse({"error": "Internal server error."}, status_code=500)

    @app.get("/", response_class=HTMLResponse)
    def index_route() -> HTMLResponse:
        return HTMLResponse(render_index_html())

    @app.get("/api/health")
    def health_route() -> Dict[str, Any]:
        return {
            "status": "ok",
            "mock": bool(DEMO_MOCK),
            "api_configured": _is_api_configured(),
        }

    @app.get("/api/status")
    def status_route() -> Dict[str, Any]:
        return {
            "mock_mode": DEMO_MOCK,
            "api_configured": _is_api_configured(),
            "official_envs": list(OFFICIAL_ENVS.keys()),
        }

    async def _read_bounded_v1_json(request: Request) -> Tuple[Optional[Any], Optional[JSONResponse]]:
        raw = await request.body()
        if len(raw) > _V1_MAX_BODY_BYTES:
            return None, JSONResponse({"detail": "Payload too large."}, status_code=413)
        try:
            def _reject_const(_tok: str) -> Any:
                raise ValueError("non-finite JSON constant")

            return json.loads(raw.decode("utf-8") if raw else "{}", parse_constant=_reject_const), None
        except Exception:
            return None, JSONResponse({"detail": "Invalid request."}, status_code=400)

    @app.post("/v1/reset")
    async def v1_reset_proxy_route(request: Request) -> JSONResponse:
        body, err = await _read_bounded_v1_json(request)
        if err is not None:
            return err
        payload, code = await asyncio.to_thread(
            handle_v1_proxy,
            "/v1/reset",
            body,
            auth_header=request.headers.get("authorization"),
            access_token_header=request.headers.get("x-access-token"),
        )
        return JSONResponse(payload, status_code=code, headers=_v1_provenance_headers(payload, code))

    @app.post("/v1/act")
    async def v1_act_proxy_route(request: Request) -> JSONResponse:
        body, err = await _read_bounded_v1_json(request)
        if err is not None:
            return err
        payload, code = await asyncio.to_thread(
            handle_v1_proxy,
            "/v1/act",
            body,
            auth_header=request.headers.get("authorization"),
            access_token_header=request.headers.get("x-access-token"),
        )
        return JSONResponse(payload, status_code=code, headers=_v1_provenance_headers(payload, code))

    @app.post("/v1/puzzle_hint")
    async def v1_puzzle_hint_proxy_route(request: Request) -> JSONResponse:
        body, err = await _read_bounded_v1_json(request)
        if err is not None:
            return err
        payload, code = await asyncio.to_thread(
            handle_v1_proxy,
            "/v1/puzzle_hint",
            body,
            auth_header=request.headers.get("authorization"),
            access_token_header=request.headers.get("x-access-token"),
        )
        return JSONResponse(payload, status_code=code, headers=_v1_provenance_headers(payload, code))

    @app.get("/api/results_data")
    def results_data_route() -> Dict[str, Any]:
        return _load_results_data()

    @app.get("/api/presets/cube")
    def cube_preset_route(name: str = "smiley", n: int = 8, seed: int = 42) -> Dict[str, Any]:
        return get_cube_preset(name, n_cubes=n, seed=seed)

    @app.get("/api/presets/puzzle")
    def puzzle_preset_route(name: str = "smiley", seed: int = 42) -> Dict[str, Any]:
        return get_puzzle_preset(name, seed=seed)

    @app.post("/api/gf2_count")
    async def gf2_count_route(request: Request) -> Dict[str, int]:
        body = await request.json()
        return {"gf2_presses": gf2_min_presses(body.get("init_bits", [0] * 24), body.get("goal_bits", [0] * 24))}

    @app.post("/api/puzzle_hint")
    async def puzzle_hint_route(request: Request) -> JSONResponse:
        body = await request.json()
        payload, code = await asyncio.to_thread(
            compute_puzzle_hint_response,
            body,
            raw_access_token=request.headers.get("x-access-token"),
        )
        return JSONResponse(payload, status_code=code)

    @app.post("/api/run/start")
    async def start_run_route(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid rollout parameters."}, status_code=400)
        client_ip = _extract_client_ip(
            request.headers.get("x-forwarded-for"),
            request.client.host if request.client else None,
        )
        payload, code = await asyncio.to_thread(
            handle_start_run,
            body,
            client_ip=client_ip,
            raw_access_token=request.headers.get("x-access-token"),
        )
        return JSONResponse(payload, status_code=code)

    @app.post("/api/run/{run_id}/poke")
    def poke_route(run_id: str) -> Dict[str, Any]:
        return {"ok": MANAGER.trigger_poke(run_id)}

    @app.post("/api/run/{run_id}/jitter")
    async def jitter_route(run_id: str, request: Request) -> Dict[str, Any]:
        body = await request.json()
        val = MANAGER.set_jitter(run_id, float(body.get("sigma_cm", 0.0)))
        if val is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return {"ok": True, "sigma_cm": val}

    @app.post("/api/run/{run_id}/stop")
    def stop_route(run_id: str) -> Dict[str, Any]:
        return {"ok": MANAGER.stop(run_id)}

    @app.get("/api/run/{run_id}/stream")
    async def stream_route(run_id: str, request: Request) -> StreamingResponse:
        run = MANAGER.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return StreamingResponse(
            _sse_stream_async(run, request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/download/verify_remote.py")
    def download_verify_route() -> PlainTextResponse:
        return PlainTextResponse(
            VERIFY_SCRIPT_PATH.read_text(encoding="utf-8"),
            headers={"Content-Disposition": 'attachment; filename="verify_remote.py"'},
        )

    @app.get("/videos/{rel_path:path}")
    def video_file_route(rel_path: str) -> Any:
        vp = _safe_video_path(rel_path)
        if vp is not None:
            return FileResponse(str(vp), media_type="video/mp4")
        redir = _safe_video_redirect_url(rel_path)
        if redir is not None:
            return RedirectResponse(url=redir, status_code=307)
        raise HTTPException(status_code=404, detail="Video not found")

except ImportError:
    app = None  # type: ignore[assignment]


class _LocalHTTPHandler(BaseHTTPRequestHandler):
    """Stdlib fallback server exposing identical routes for local CPU preview."""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_bytes(self, data: bytes, ctype: str, status: int = 200, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = 200, extra: Optional[Dict[str, str]] = None) -> None:
        self._send_bytes(json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8", status=status, extra=extra)

    def _read_json(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        p = parsed.path

        if p == "/":
            self._send_bytes(render_index_html().encode("utf-8"), "text/html; charset=utf-8")
            return
        if p == "/api/health":
            self._send_json({"status": "ok", "mock": bool(DEMO_MOCK), "api_configured": bool(_get_policy_api_url())})
            return
        if p == "/api/status":
            self._send_json({"mock_mode": DEMO_MOCK, "api_configured": bool(_get_policy_api_url()), "official_envs": list(OFFICIAL_ENVS.keys())})
            return
        if p == "/api/results_data":
            self._send_json(_load_results_data())
            return
        if p == "/api/presets/cube":
            self._send_json(get_cube_preset(qs.get("name", ["smiley"])[0], n_cubes=int(qs.get("n", ["8"])[0]), seed=int(qs.get("seed", ["42"])[0])))
            return
        if p == "/api/presets/puzzle":
            self._send_json(get_puzzle_preset(qs.get("name", ["smiley"])[0], seed=int(qs.get("seed", ["42"])[0])))
            return
        if p == "/download/verify_remote.py":
            self._send_bytes(
                VERIFY_SCRIPT_PATH.read_bytes(),
                "text/plain; charset=utf-8",
                extra={"Content-Disposition": 'attachment; filename="verify_remote.py"'},
            )
            return
        if p.startswith("/videos/"):
            rel = p[len("/videos/"):]
            vp = _safe_video_path(rel)
            if vp is None:
                redir = _safe_video_redirect_url(rel)
                if redir is not None:
                    self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
                    self.send_header("Location", redir)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json({"error": "Video not found"}, status=404)
                return
            data = vp.read_bytes()
            total = len(data)
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                try:
                    spec = rng_hdr[6:].split(",")[0].strip()
                    s_str, e_str = (spec.split("-", 1) + [""])[:2]
                    start = int(s_str) if s_str else 0
                    end = int(e_str) if e_str else total - 1
                    start = max(0, min(start, total - 1))
                    end = max(start, min(end, total - 1))
                except ValueError:
                    start = -1
                if start >= 0:
                    chunk = data[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
            self._send_bytes(data, "video/mp4", extra={"Accept-Ranges": "bytes"})
            return
        if p.startswith("/api/run/") and p.endswith("/stream"):
            run_id = p.split("/")[3]
            run = MANAGER.get(run_id)
            if run is None:
                self._send_json({"error": "Run not found"}, status=404)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for chunk in _sse_stream(run):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        p = urllib.parse.urlparse(self.path).path
        if p in ("/v1/reset", "/v1/act", "/v1/puzzle_hint"):
            n_bytes = int(self.headers.get("Content-Length", "0"))
            if n_bytes > _V1_MAX_BODY_BYTES:
                self._send_json({"detail": "Payload too large."}, status=413)
                return
            try:
                body = self._read_json()
            except Exception:
                self._send_json({"detail": "Invalid request."}, status=400)
                return
            payload, code = handle_v1_proxy(
                p,
                body,
                auth_header=self.headers.get("Authorization"),
                access_token_header=self.headers.get("X-Access-Token"),
            )
            self._send_json(payload, status=code, extra=_v1_provenance_headers(payload, code))
            return
        if p == "/api/gf2_count":
            body = self._read_json()
            self._send_json({"gf2_presses": gf2_min_presses(body.get("init_bits", [0] * 24), body.get("goal_bits", [0] * 24))})
            return
        if p == "/api/puzzle_hint":
            try:
                body = self._read_json()
            except Exception:
                self._send_json({"error": "Invalid puzzle hint payload."}, status=400)
                return
            payload, code = compute_puzzle_hint_response(
                body,
                raw_access_token=self.headers.get("X-Access-Token"),
            )
            self._send_json(payload, status=code)
            return
        if p == "/api/run/start":
            try:
                body = self._read_json()
            except Exception:
                self._send_json({"error": "Invalid rollout parameters."}, status=400)
                return
            client_ip = _extract_client_ip(
                self.headers.get("X-Forwarded-For"),
                self.client_address[0] if self.client_address else None,
            )
            payload, code = handle_start_run(
                body,
                client_ip=client_ip,
                raw_access_token=self.headers.get("X-Access-Token"),
            )
            self._send_json(payload, status=code)
            return
        parts = p.strip("/").split("/")
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "run":
            run_id, action = parts[2], parts[3]
            if action == "poke":
                self._send_json({"ok": MANAGER.trigger_poke(run_id)})
                return
            if action == "jitter":
                val = MANAGER.set_jitter(run_id, float(self._read_json().get("sigma_cm", 0.0)))
                self._send_json({"ok": val is not None, "sigma_cm": val or 0.0}, status=200 if val is not None else 404)
                return
            if action == "stop":
                self._send_json({"ok": MANAGER.stop(run_id)})
                return
        self._send_json({"error": "Not found"}, status=404)


def run_server(host: str = "0.0.0.0", port: int = 7860) -> None:
    if app is not None:
        try:
            import uvicorn

            uvicorn.run(app, host=host, port=port)
            return
        except ImportError:
            pass
    srv = ThreadingHTTPServer((host, port), _LocalHTTPHandler)
    print(f"W0 Public Space listening on http://{host}:{port} (mock={DEMO_MOCK})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    run_server(host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "7860")))
