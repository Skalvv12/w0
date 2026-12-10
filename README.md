# W0

Trained a ~20M-parameter world model on Google Colab from 5M steps of random offline play that beats SOTA across `cube-quadruple`, `cube-octuple`, and `puzzle-4x6` in OGBench — full writeup, demos, and interactive 3D maps: **[w0-world-model.pages.dev](https://w0-world-model.pages.dev)**

**[Interactive Live Demo](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run)** *(5 free runs/day, no login)* · **[Technical Note](https://w0-world-model.pages.dev/technical-note.html)** · **[Video Archive](https://huggingface.co/datasets/skalvv/w0-videos)** · **[X (@Skalvv)](https://x.com/Skalvv)**

---

## Results (`ogbench==1.2.2`, 8 Seeds, 400 Episodes Each)

All official runs use unmodified `ogbench==1.2.2` (`info["success"] > 0.5`) across 8 seeds (`[42, 100, 2024]` fixed + `[1279456, 9347396, 4106720, 4105037, 6174731]` held-out blind, 50 episodes per seed):

| Method | Data | `cube-quadruple` (`1k`) | `cube-octuple` (`1.5k`) | `puzzle-4x6` (`1k`) |
|---|---:|---:|---:|---:|
| **OGBench Best** *(ICLR 2025)* | `5M` *(1M on 8-Cube)* | `0%` | `0%` | `12 ± 1%` |
| **SHARSA** *(NeurIPS 2025)* | `1M / 10M / 100M / 1B` | — | `0% → 16% → 36% → 21%` | — |
| **DQC** *(ICLR 2026, 10 seeds)* | `100M` / `1B` | `92%` *(100M)* | `34%` *(1B)* | `83%` *(1B)* |
| **DCRL** *(Jeon & Lee, 2026, `arXiv:2609.02237`)* | `100M` / `1B` | `37%` *(100M)* | `5%` *(1B)* | `87%` *(1B)* |
| **W0 (8 seeds, N = 400)** | **`5M`** | **`92.25 ± 3.11%`** | **`87.00 ± 5.76%`** | **`92.50 ± 3.16%`** |

- `cube-octuple` uses OGBench's 1,500-step limit (`55.75 ± 7.36%` at 1,000 steps); an independent 5M from-scratch 8-seed replication scores `86.50 ± 3.96%`.
- 4-Cube `92.25%` uses two-stage refinement from an intermediate checkpoint (from-scratch controls: `90.00 ± 3.10%` at 5M across 6 seeds, `89.75 ± 1.28%` at 1M across 8 seeds).
- On `puzzle-4x6`, candidate plans are scored on discrete board outcomes; the value model gets `284/284` (`100%`) exact `GF(2)` optimal moves across press depths `k = 1..24` (`Spearman = 0.994` vs `0.508` Hamming).

## Zero-Shot Object-Count Scaling (`N = 2, 4, 8, 12, 16`)

Same frozen 8-Cube checkpoint evaluated across all 8 seeds (`400` episodes per count):

| Benchmark (`N`, Cap) | Suite | All-8 SR (`ok/400`) | Strict `0/N` `T2–T5` (`ok/320`) | Mean Cubes |
|---|---|---:|---:|---:|
| **`N = 2`** (`cube-double`, `500`) | Official OGBench (Zero-Shot) | **`95.50 ± 2.33%`** (`382/400`) | **`94.38 ± 2.91%`** (`302/320`) | `1.93/2` |
| **`N = 4`** (`cube-quadruple`, `1k`) | Official OGBench (Zero-Shot) | **`93.75 ± 2.49%`** (`375/400`) | **`92.19 ± 3.12%`** (`295/320`) | `3.90/4` |
| **`N = 8`** (`cube-octuple`, `1.5k`) | Official OGBench (Train Count) | **`87.00 ± 5.76%`** (`348/400`) | **`83.75%`** (`268/320`) | `7.66/8` |
| **`N = 12`** (`Cube12Env`, `2.5k`) | Custom 5-Task (Zero-Shot) | **`62.00 ± 3.38%`** (`248/400`) | **`53.75 ± 4.43%`** (`172/320`) | `10.71/12` |
| **`N = 16`** (`Cube16Env`, `3k`) | Custom 5-Task (Zero-Shot) | **`27.00 ± 4.54%`** (`108/400`) | **`10.94 ± 4.42%`** (`35/320`) | `12.08/16` |
| *Ref: `16-Cube 10M`* (`3k`) | Fine-tuned from 8-Cube (`10M` steps) | `26.00 ± 2.62%` (`104/400`) | `11.56 ± 2.29%` (`37/320`) | `12.15/16` |

Frozen 8-Cube weights match and slightly edge the dedicated 4-Cube model zero-shot (`93.75%` vs `92.25%`; 7 NVIDIA T4 seeds at `93.14%` + 1 L4 seed at `98.0%`) and match the 16-Cube model fine-tuned from the 8-Cube checkpoint on 10M 16-Cube steps (`27.00%` vs `26.00%` on the exact same 400 seeds), pointing to model capacity and tight-clutter wrist precision as the 16-Cube bottleneck.

## Run `verify_remote.py` Locally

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

- `verify_remote.py` — standalone `ogbench==1.2.2` local verifier client
- `app.py`, `sim_envs.py` — interactive web verifier UI and MuJoCo sandbox wrapper
- `modal_ui_app.py`, `requirements.txt` — Modal web deployment wrapper and dependencies
- `results_data.json`, `results/` — per-seed and per-task (`T1–T5`) JSON logs across all 8 seeds

---

Weights and training code aren't public yet.
