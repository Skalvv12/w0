"""Open-Source Modal CPU Web Endpoint for W0 Interactive OGBench Verifier UI.

Pure-CPU simulator & web frontend (ZERO model weights, ZERO secrets in code):
  - Runs unmodified `ogbench==1.2.2` MuJoCo physics (OSMesa CPU rendering) inside a
    sticky hard-capped CPU container (`cpu=2`, `memory=2048`, `min_containers=0`, `max_containers=1`,
    `scaledown_window=60`, `@modal.concurrent(max_inputs=16)`).
  - Forwards action requests to the remote GPU policy backend configured via Modal Secret
    `w0-verifier-ui-secrets` (`POLICY_API_URL`, `POLICY_API_KEY`, `REVIEWER_KEYS`).
  - W0 neural inference NEVER executes on CPU here; all policy inference runs remotely on GPU.

Deploy:
  1. Create Modal Secret `w0-verifier-ui-secrets` with `POLICY_API_URL`, `POLICY_API_KEY`, `REVIEWER_KEYS`.
  2. modal deploy modal_ui_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import modal

_THIS_FILE = Path(__file__).resolve()
_SPACE_DIR = _THIS_FILE.parent if (_THIS_FILE.parent / "app.py").is_file() else Path("/app")

APP_NAME = "w0-verifier"
SECRET_NAME = "w0-verifier-ui-secrets"
QUOTA_DICT_NAME = "w0-daily-quota"
PUBLIC_SPACE_FILES = (
    "app.py",
    "sim_envs.py",
    "verify_remote.py",
    "results_data.json",
)

app = modal.App(APP_NAME)
quota_dict = modal.Dict.from_name(QUOTA_DICT_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "libosmesa6",
        "libosmesa6-dev",
        "libgl1",
        "libglfw3",
        "libglib2.0-0",
    )
    .pip_install(
        "ogbench==1.2.2",
        "mujoco>=3.1.6",
        "gymnasium>=0.29.0",
        "numpy>=1.26.0,<3.0",
        "pillow>=10.0.0",
        "httpx>=0.27.0",
        "fastapi>=0.115.0,<1.0",
        "uvicorn>=0.32.0,<1.0",
    )
    .env(
        {
            "PYTHONPATH": "/app",
            "PYTHONUNBUFFERED": "1",
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "VIDEO_BASE_URL": "https://huggingface.co/datasets/skalvv/w0-videos/resolve/main/videos/",
            "W0_DEMO_MOCK": "0",
            "PUBLIC_DAILY_EPISODE_CAP": "5",
            "PUBLIC_GLOBAL_DAILY_CAP": "300",
        }
    )
)

for _fname in PUBLIC_SPACE_FILES:
    image = image.add_local_file(
        str(_SPACE_DIR / _fname),
        remote_path=f"/app/{_fname}",
        copy=True,
    )


@app.cls(
    image=image,
    cpu=2.0,
    memory=2048,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=300,
    secrets=[modal.Secret.from_name(SECRET_NAME)],
)
@modal.concurrent(max_inputs=16)
class W0VerifierUI:
    @modal.enter()
    def startup(self) -> None:
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        # Import AFTER Modal injects `w0-verifier-ui-secrets` into os.environ.
        import app as verifier_app

        verifier_app.DAILY_QUOTA.attach_store(quota_dict)
        verifier_app.warm_initial_preview(force=True)
        self._asgi = verifier_app.app

    @modal.asgi_app()
    def web(self):
        return self._asgi
