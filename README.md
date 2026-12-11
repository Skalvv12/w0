# W0

Trained a ~20M-parameter **offline model-based RL** world model (learned object-centric world model + offline value model) on a single Google Colab A100 from 5M steps of **undirected scripted play** across `cube-quadruple`, `cube-octuple`, and `puzzle-4x6` in OGBench — full writeup, demos, and interactive 3D maps: **[w0-world-model.pages.dev](https://w0-world-model.pages.dev)**

**[Interactive Live Demo](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run)** *(5 free runs/day, no login)* · **[Technical Note](https://w0-world-model.pages.dev/technical-note.html)** · **[Video Archive](https://huggingface.co/datasets/skalvv/w0-videos)** · **[X (@Skalvv)](https://x.com/Skalvv)**

---

## Results (`ogbench==1.2.2`, 8 Evaluation Seeds, 400 Episodes Each)

All headline W0 runs evaluate unmodified `ogbench==1.2.2` (`info["success"] > 0.5`) across **8 evaluation seeds** (**3 fixed dev seeds** `[42, 100, 2024]` + **5 untouched blind OS-entropy seeds** `[1279456, 9347396, 4106720, 4105037, 6174731]`, 50 episodes per seed, **1,200 official episodes total [400 per benchmark]**), trained on the official 5M undirected scripted play datasets (`cube-quadruple-play-v0`, `cube-octuple-play-v0` (first 5,000 episodes / 5M steps of `cube-octuple-play-100m-v0`), and `puzzle-4x6-play-v0`). Published baselines are cited from their papers; `DQC + W0 Object Encoder` was run in-house on the exact same 5M play datasets (`results/ablation_dqc_object_encoder.json`):

| Method | Data | `cube-quadruple` (`1,000`) | `cube-octuple` (`1,500`) | `puzzle-4x6` (`1,000`) |
|---|---:|---:|---:|---:|
| **OGBench Best** *(ICLR 2025)* | `5M` *(1M on 8-Cube)* | `0%` | `0%` | `12 ± 1%` |
| **SHARSA** *(NeurIPS 2025)* | `100M / 1B` | — | `up to 36% at 100M, 21% at 1B` *(Park et al., 2025: 1M: 0% → 10M: 16% → 100M: 36% → 1B: 21%; Li et al., 2026: 34% at 1B; Jeon & Lee, 2026: 15% at 1B)* | — |
| **DQC** *(ICLR 2026, 10 seeds)* | `100M` / `1B` | `92% [90, 93]` *(100M)* | `34% [33, 35]` *(1B)* | `83% [80, 86]` *(1B)* |
| **NS (n-step TD)** *(ICLR 2026)* | `1B` | — | — | `91%` *(1B)* |
| **DCRL** *(Jeon & Lee, 2026, `arXiv:2609.02237`)* | `100M` / `1B` | `37%` *(100M)* | `5%` *(1B)* | `87%` *(1B)* |
| **DQC + W0 Object Encoder** *(in-house ablation, 3 evaluation seeds)* | `5M` | — | `24.0%` *(peak `31.3%` at 27,000 steps)* | `61.3%` *(at 34,392 steps)* |
| **W0 (8 evaluation seeds, N = 400)** | **`5M`** | **`92.25 ± 3.11%`** | **`87.00 ± 5.76%`** | **`92.50 ± 3.16%`** |

- **Error-bar comparability:** W0's `±` reflects evaluation-seed rollout spread on one locked checkpoint, whereas DQC and DCRL report spread across multiple independently trained models; independent from-scratch W0 retraining scores `86.50 ± 3.96%` on 8-Cube (`8` evaluation seeds) and `90.00 ± 3.10%` on 4-Cube (`5M`, `6` evaluation seeds) / `89.75 ± 1.28%` (`1.0M`, `8` evaluation seeds).
- `cube-octuple` uses OGBench's 1,500-step limit (`55.75 ± 7.36%` at 1,000 steps). 4-Cube `92.25%` froze the early dynamics backbone and refined the action head after slight late overfitting (`93.3% → 85.7%`); 8-Cube (`87.00%`) and `puzzle-4x6` (`92.50%`) evaluate final end-of-training checkpoints directly.
- Zero simulator rollouts and zero Lights-Out board rules are used at inference; on `puzzle-4x6`, candidate future button states are predicted purely by W0's learned neural world model and scored at the terminal predicted state by the offline value model. Offline value probe across `284` held-out depth-stratified test boards (`k = 1..24`): `284/284 (100.0%)` exact `GF(2)` optimal moves (`Spearman ρ = 0.994` vs. `Spearman ρ = 0.508` Hamming on the `2,000`-board random manifold sample); closed-loop robot execution: `92.50%`.
- **Controlled ablation (`results/ablation_dqc_object_encoder.json`, compute- and sample-matched to W0):** W0 trains from scratch in `~2.5 hrs` (4-Cube), `~5.5 hrs` (8-Cube), and `~6.3 hrs` (`puzzle-4x6`) on a single Google Colab A100 (`~30–60M` seen transitions). Giving model-free DQC (`~20.1M` params) W0's exact object encoder at matched single-A100 scale (`61.4M` samples / `60,000` steps on 8-Cube; `35.2M` samples / `34,392` steps on `4×6`) also reaches `284/284` (`Spearman ρ = 0.996` vs. `Spearman ρ = 0.554` Hamming) in the offline `4×6` value probe, yet closed-loop robot solve rates drop to `61.3%` (`puzzle-4x6`, `3` evaluation seeds; `+31.2 pp` behind W0 All-8 `92.5%`), `24.0%` (`8-Cube`, peak `31.3%` at `27,000` steps, `3` evaluation seeds; `+55.7` to `+63.0 pp` behind W0 All-8 `87.0%`), `20.0% / 2.0% / 0.0%` (zero-shot `N = 4 / 12 / 16`; `+73.8 / +60.0 / +27.0 pp` behind W0 All-8 `93.8% / 62.0% / 27.0%`), and `30.0%` (`+15 cm` hand-poke full recovery vs. W0's `80.0%`, `+50.0 pp`) — consistent with W0's world model driving the gain.

![Controlled Ablation: DQC + W0 Object Encoder vs W0](./fig5_controlled_ablation.png)

## Zero-Shot Object-Count Scaling (`N = 2, 4, 8, 12, 16`)

Same frozen 8-Cube checkpoint evaluated across all 8 evaluation seeds (`400` episodes per count). Full standalone source code for the custom 12-Cube and 16-Cube environments and play collector is open-sourced in [`envs/`](./envs):

| Benchmark (`N`, Cap) | Suite | All-8 SR (`ok/400`) | Strict `0/N` `T2–T5` (`ok/320`) | Mean Cubes |
|---|---|---:|---:|---:|
| **`N = 2`** (`cube-double`, `500`) | Official OGBench (Zero-Shot) | **`95.50 ± 2.33%`** (`382/400`) | **`94.38 ± 2.91%`** (`302/320`) | `1.93/2` |
| **`N = 4`** (`cube-quadruple`, `1,000`) | Official OGBench (Zero-Shot) | **`93.75 ± 2.49%`** (`375/400`) | **`92.19 ± 3.12%`** (`295/320`) | `3.90/4` |
| **`N = 8`** (`cube-octuple`, `1,500`) | Official OGBench (Train Count) | **`87.00 ± 5.76%`** (`348/400`) | **`83.75%`** (`268/320`) | `7.66/8` |
| **`N = 12`** (`Cube12Env`, `2,500`) | Custom 5-Task (Zero-Shot) | **`62.00 ± 3.38%`** (`248/400`) | **`53.75 ± 4.43%`** (`172/320`) | `10.71/12` |
| **`N = 16`** (`Cube16Env`, `3,000`) | Custom 5-Task (Zero-Shot) | **`27.00 ± 4.54%`** (`108/400`) | **`10.94 ± 4.42%`** (`35/320`) | `12.08/16` |
| *Ref: `16-Cube 10M`* (`3,000`) | Fine-tuned from 8-Cube (`10M` steps) | `26.00 ± 2.62%` (`104/400`) | `11.56 ± 2.29%` (`37/320`) | `12.15/16` |

Frozen 8-Cube weights match and slightly edge the dedicated 4-Cube model zero-shot (`93.75%` vs `92.25%`; 7 NVIDIA T4 seeds at `93.14%` + 1 L4 seed at `98.0%`) and match the 16-Cube model fine-tuned from the 8-Cube checkpoint on 10M 16-Cube steps (`27.00%` vs `26.00%` on the exact same 400 seeds), suggesting 20M capacity and layout density may be the 16-Cube bottleneck.

## Run `verify_remote.py` Locally

`verify_remote.py` executes unmodified official `ogbench==1.2.2` MuJoCo physics locally on your own machine and checks `info["success"]` locally (the remote server returns 5-dim motor actions only; server internals stay opaque until release).

Want to verify on unmodified `ogbench==1.2.2` on your own machine? Reach out on [X (@Skalvv)](https://x.com/Skalvv) for a reviewer token, then run:

```bash
pip install ogbench==1.2.2
python verify_remote.py cube-octuple-play-v0 5 987654 \
  --url https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run \
  --token <YOUR_TOKEN>
```

Supported environments: `cube-quadruple-play-v0`, `cube-octuple-play-v0`, `puzzle-4x6-play-v0`.

Local UI preview (mock mode, CPU):

```bash
pip install -r requirements.txt
W0_DEMO_MOCK=1 python app.py   # http://127.0.0.1:7860
```

## Files

- `envs/` — standalone 12-Cube and 16-Cube OGBench-parity MuJoCo environments and undirected scripted play collector:
  - `envs/cube12_env.py` — 12-Cube 5-task OGBench-parity environment (`Cube12Env`, `2,500`-step limit)
  - `envs/cube16_env.py` — 16-Cube 5-task OGBench-parity environment (`Cube16Env`, `3,000`-step limit)
  - `envs/collect_cube16_play.py` — undirected scripted play collector for `Cube16Env` (`0` goal overlap with `T1–T5`)
- `verify_remote.py` — standalone `ogbench==1.2.2` local verifier client
- `app.py`, `sim_envs.py` — interactive web verifier UI and MuJoCo sandbox wrapper
- `modal_ui_app.py`, `requirements.txt` — Modal web deployment wrapper and dependencies
- `results_data.json`, `results/` — per-seed and per-task (`T1–T5`) JSON logs across all 8 evaluation seeds, plus `results/ablation_dqc_object_encoder.json` (controlled `DQC + W0 Object Encoder` ablation)
- `fig5_controlled_ablation.png` — controlled ablation comparison chart (`DQC + W0 Object Encoder` vs `W0`)

---

Weights and training code aren't public yet during active scaling.
