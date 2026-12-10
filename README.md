# W0 — Public Verifier & Audited 8-Seed Results

**Author:** Valentin · [Website](https://w0-world-model.pages.dev) · [Technical Note](https://w0-world-model.pages.dev/technical-note.html) · [GitHub](https://github.com/Skalvv12/w0) · [X](https://x.com/Skalvv) · [Live Demo](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run) · [Video Archive](https://huggingface.co/datasets/skalvv/w0-videos)

## Quick Links — What's What

- **Project Website & Visual Essay:** **[https://w0-world-model.pages.dev](https://w0-world-model.pages.dev)** ([Technical Note](https://w0-world-model.pages.dev/technical-note.html)) — Full project overview, interactive 3D `4×6` & `8-Cube` latent maps, all 15 official task videos, failure breakdowns, and the Technical Note.
- **Live Interactive Demo (Open to Everyone — No Login Needed):** **[https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run)** — try W0 live in your browser on real NVIDIA L4 GPU + unmodified `ogbench==1.2.2` MuJoCo physics (`5` free runs/day per IP; pick any 4-Cube / 8-Cube / 4×6 task & random seed, test custom 2–12 cube layouts, poke cubes mid-run, or browse all 53 videos).
- **53-Clip Video Archive (Hugging Face):** **[https://huggingface.co/datasets/skalvv/w0-videos](https://huggingface.co/datasets/skalvv/w0-videos)** — all 53 unedited 1080p 60fps rollout videos, zero-shot structures, random play data, and failure clips.
- **This GitHub Repository (Verifier & Raw 8-Seed Data):** Open-source `ogbench==1.2.2` verification code (`verify_remote.py`, `app.py`, `sim_envs.py`, `modal_ui_app.py`) and all 9 audited 8-seed evaluation JSON logs (`results/` and `results_data.json`). No model weights or training code live here.

---

**W0** is a ~20M-parameter object-centric world model trained from **5M undirected offline play transitions** on Google Colab (no demonstrations, no online interaction, no tree search, no task-specific heuristics). During live evaluation, unmodified `ogbench==1.2.2` MuJoCo physics queries the action-only policy API (`POST /v1/reset`, `POST /v1/act`, `POST /v1/puzzle_hint`).

---

## Official 8-Seed OGBench Results (`N = 400` Episodes per Benchmark)

All official runs use unmodified **`ogbench==1.2.2`** (`info["success"] > 0.5`) across **8 pre-registered seeds** (`3` fixed `[42, 100, 2024]` + `5` untouched blind `[1279456, 9347396, 4106720, 4105037, 6174731]`, `50` episodes per seed):

| Method | Offline Data | `cube-quadruple` (`1k`) | `cube-octuple` (`1.5k`) | `puzzle-4x6` (`1k`) |
|---|---:|---:|---:|---:|
| **OGBench Best** *(ICLR 2025)* | `5M` *(1M on 8-Cube)* | `0%` | `0%` | `12 ± 1%` |
| **SHARSA** *(NeurIPS 2025)* | `1M / 10M / 100M / 1B` | — | `0% → 16% → 36% → 21%` | — |
| **DQC** *(ICLR 2026, 10 seeds)* | `100M` / `1B` | `92%` *(100M)* | `34%` *(1B)* | `83%` *(1B)* |
| **W0 (Ours, 8 seeds, N = 400)** | **`5M`** | **`92.25 ± 3.11%`** | **`87.00 ± 5.76%`** | **`92.50 ± 3.16%`** |

- *8-Cube uses OGBench's official 1,500-step cap (`SR@1000 = 55.75 ± 7.36%`, still `+21.8 pp` above 1B DQC); an independent 5M from-scratch 8-seed replication scores `86.50 ± 3.96%` (`Blind-5 = 87.60%`).*
- *4-Cube `92.25%` uses two-stage refinement from an intermediate checkpoint; pure from-scratch training reaches `90.00 ± 3.10%` (6-seed `5M`) and `89.75 ± 1.28%` (8-seed `1.0M`).*
- *On `puzzle-4x6`, candidate plans are scored on discrete board outcomes; the value model recovers `284/284 (100.0%)` exact `GF(2)` optimal moves across press depths `k = 1..24` (`Spearman = 0.994` vs `0.508` Hamming).*

---

## Audited 8-Seed Zero-Shot Object-Count Scaling (`N = 2, 4, 8, 12, 16`)

Evaluating the **single frozen `8-Cube` checkpoint** (`0` retraining) across all 8 pre-registered seeds (`400` episodes per count):

| Benchmark (`N`, Max Steps) | Suite Type | All-8 Full-Task SR (`ok/400`) | Strict `0/N` `T2–T5` (`ok/320`) | Mean Cubes |
|---|---|---:|---:|---:|
| **`N = 2`** (`cube-double`, `500`) | Official OGBench (Zero-Shot) | **`95.50 ± 2.33%`** (`382/400`) | **`94.38 ± 2.91%`** (`302/320`) | `1.93/2` |
| **`N = 4`** (`cube-quadruple`, `1000`) | Official OGBench (Zero-Shot) | **`93.75 ± 2.49%`** (`375/400`) | **`92.19 ± 3.12%`** (`295/320`) | `3.90/4` |
| **`N = 8`** (`cube-octuple`, `1500`) | Official OGBench (Train Count) | **`87.00 ± 5.76%`** (`348/400`) | **`83.75%`** (`268/320`) | `7.66/8` |
| **`N = 12`** (`Cube12Env`, `2500`) | Custom 5-Task (Zero-Shot) | **`62.00 ± 3.38%`** (`248/400`) | **`53.75 ± 4.43%`** (`172/320`) | `10.71/12` |
| **`N = 16`** (`Cube16Env`, `3000`) | Custom 5-Task (Zero-Shot) | **`27.00 ± 4.54%`** (`108/400`) | **`10.94 ± 4.42%`** (`35/320`) | `12.08/16` |
| *Ref: `16-Cube 10M` (Fine-Tuned)* | Custom 5-Task (Fine-tuned from 8-Cube on `10M` steps) | `26.00 ± 2.62%` (`104/400`) | `11.56 ± 2.29%` (`37/320`) | `12.15/16` |

- **Zero-shot `N = 4` matches/edges dedicated 4-Cube:** `93.75 ± 2.49%` vs. `92.25 ± 3.11%` (paired `Δ = +1.50 ± 2.98 pp`, 95% CI `[-0.99, +3.99] pp`; mixed hardware: `7` NVIDIA T4 seeds at `93.14%` + `1` NVIDIA L4 seed at `98.0%`).
- **16-Cube ceiling is capacity & tight-clutter wrist precision, not count transfer:** On the exact same `400/400` `Cube16Env` seeds, frozen 8-Cube weights (`27.00%` All-5; `10.94%` `T2–T5`) match our 16-Cube model fine-tuned from the 8-Cube checkpoint on 10M 16-Cube steps (`26.00%` All-5; `11.56%` `T2–T5`; paired All-5 `Δ = +1.00 ± 5.24 pp`, paired `T2–T5` `Δ = -0.62 ± 4.17 pp`).

---

## Independent Verification (Run on Your Own Machine)

### 1. Live Interactive Browser Verifier
Run live unmodified `ogbench==1.2.2` rollouts directly in your browser (any Task 1–5, any integer seed, custom 2–12 cube sandbox with mid-episode `+15 cm` pokes and 3D pose noise, clickable `4×6` Lights-Out board, 8-seed tables, and 53 rollout videos):

- **Live Verifier UI:** `https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run`
- **53-Clip Video Archive:** `https://huggingface.co/datasets/skalvv/w0-videos`

Technical reviewers with an access token can append `?r=<YOUR_TOKEN>` to the verifier URL to bypass public daily quotas.

### 2. Local Verification Script (`verify_remote.py`)
Verify W0 directly against unmodified `ogbench==1.2.2` on your own CPU (only observations and 8-step action chunks cross HTTPS):

```bash
pip install ogbench==1.2.2
python verify_remote.py cube-octuple-play-v0 5 987654 \
  --url https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run \
  --token <YOUR_REVIEWER_TOKEN>
```

Supported environments: `cube-quadruple-play-v0`, `cube-octuple-play-v0`, `puzzle-4x6-play-v0` (any `task_id` in `1..5`, any integer `seed`).

### 3. Local UI Preview Mode (CPU Only)

```bash
pip install -r requirements.txt
W0_DEMO_MOCK=1 python app.py
# Open http://127.0.0.1:7860
```

---

## Repository Contents (`16` Files)

| Path | Description |
|---|---|
| `verify_remote.py` | Minimal ~60-line standalone verifier running stock `ogbench==1.2.2` locally against the action-only API |
| `app.py` & `sim_envs.py` | Open-source FastAPI + MuJoCo verifier UI & custom OGBench-parity sandbox wrapper (`2–12` cubes, pokes, noise) |
| `modal_ui_app.py` | Serverless CPU deployment wrapper hosting the public verifier UI (`w0-verifier`) |
| `requirements.txt` | Minimal CPU runtime dependencies (`ogbench==1.2.2`, `mujoco`, `fastapi`, `uvicorn`) |
| `results_data.json` | Combined audited 9-model 8-seed benchmark tables & logged training curves |
| `results/*.json` (`9` files) | Individual per-benchmark sanitized 8-seed evaluation JSONs (`4c 5M`, `4c 1M`, `8c 5M`, `4x6 5M`, `16c 10M`, and zero-shot `N = 2, 4, 12, 16`) |

Weights and training code aren't public yet. Meanwhile, the unmodified ogbench==1.2.2 verifier (verify_remote.py), all 8-seed logs, and the live verifier endpoint are open so anyone can verify random seeds directly (reach out for a reviewer token).
