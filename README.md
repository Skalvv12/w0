# W0

W0 is a ~20M-parameter offline model-based RL world model (a learned object-centric dynamics model paired with an offline value model) trained on a single Google Colab A100 from 5M steps of undirected scripted play. It is evaluated on three long-horizon benchmarks in UC Berkeley's OGBench manipulation and puzzle suite (`cube-quadruple`, `cube-octuple`, and `puzzle-4x6`). Full writeup and video demos: **[w0-world-model.pages.dev](https://w0-world-model.pages.dev)**.

**[Interactive Live Demo](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run)** *(5 free runs per day, no login)* · **[Technical Note](https://w0-world-model.pages.dev/technical-note.html)** · **[Video Archive](https://huggingface.co/datasets/skalvv/w0-videos)** · **[X (@Skalvv)](https://x.com/Skalvv)**

## Results (`ogbench==1.2.2`, 8 Evaluation Seeds, 400 Episodes Each)

All headline W0 runs evaluate unmodified `ogbench==1.2.2` using the official binary success flag (`info["success"] > 0.5`). Each benchmark averages 8 evaluation seeds: 3 fixed dev seeds (`42, 100, 2024`) and 5 untouched blind OS-entropy seeds (`1279456, 9347396, 4106720, 4105037, 6174731`), with 50 episodes per seed for 400 episodes per benchmark and 1,200 official episodes in total. Models train offline on 5M steps of undirected scripted play from `cube-quadruple-play-v0`, the first 5,000 episodes (5M steps) of `cube-octuple-play-100m-v0`, and `puzzle-4x6-play-v0`. Published baselines are taken from their papers; `DQC + W0 Object Encoder` was run in-house on the exact same 5M play datasets.

| Method | Data | 4-Cube (`1,000` steps) | 8-Cube (`1,500` steps) | 4×6 Lights-Out (`1,000` steps) |
|---|---:|---:|---:|---:|
| **OGBench Best** *(ICLR 2025)* | `5M` *(1M on 8-Cube)* | `0%` | `0%` | `12 ± 1%` |
| **SHARSA** *(NeurIPS 2025)* | `100M / 1B` | - | `36% (100M) / 21% (1B)` | - |
| **DQC** *(ICLR 2026, 10 seeds)* | `100M` or `1B` | `92% [90, 93]` *(100M)* | `34% [33, 35]` *(1B)* | `83% [80, 86]` *(1B)* |
| **NS (n-step TD)** *(ICLR 2026)* | `1B` | - | - | `91%` *(1B)* |
| **DCRL** *(Jeon & Lee, 2026, `arXiv:2609.02237`)* | `100M` or `1B` | `37%` *(100M)* | `5%` *(1B)* | `87%` *(1B)* |
| **DQC + W0 Object Encoder** *(in-house, 3 eval seeds)* | `5M` | - | `24.0%` *(peak `31.3%`)* | `61.3%` |
| **W0 (8 evaluation seeds, N = 400)** | **`5M`** | **`92.25 ± 3.11%`** | **`87.00 ± 5.76%`** | **`92.50 ± 3.16%`** |

- **SHARSA reproductions on 8-Cube:** Park et al. (NeurIPS 2025) report 0% at 1M steps, 16% at 10M steps, 36% at 100M steps, and 21% at 1B steps. Later reproductions at 1B steps report 34% (Li et al., ICLR 2026) and 15% (Jeon & Lee, 2026).
- **Error-bar comparability:** W0's `±` spread reflects evaluation-seed rollout variance on a single locked checkpoint, whereas DQC and DCRL report spread across multiple independently trained models. Independent from-scratch W0 retrainings score `86.50 ± 3.96%` on 8-Cube across 8 evaluation seeds, `90.00 ± 3.10%` on 4-Cube at 5M steps across 6 evaluation seeds, and `89.75 ± 1.28%` on 4-Cube at 1M steps across 8 evaluation seeds.
- **Horizons and checkpoints:** 8-Cube uses OGBench's official 1,500-step limit, scoring `55.75 ± 7.36%` if cut off at 1,000 steps. On 4-Cube, late training slightly overfits from `93.3%` down to `85.7%`, so the `92.25%` checkpoint froze the early dynamics backbone and refined the action head. Both 8-Cube (`87.00%`) and 4×6 Lights-Out (`92.50%`) evaluate final end-of-training checkpoints directly.
- **4×6 Lights-Out inference and offline math test:** At inference, W0 uses zero simulator rollouts and zero Lights-Out board rules; its neural world model predicts candidate future button states and its offline value model scores the terminal predicted state. To check whether the value model learned the underlying modulo-2 linear algebra, known as `GF(2)`, instead of memorizing the five evaluation tasks, I tested it offline with no robot motion on 284 held-out random scrambles spanning optimal depths from 1 to 24 moves. W0 ranked a mathematically shortest-path button first on all 284 boards (`100.0%`), reaching a Spearman ρ of `0.994` against true minimum moves compared to `0.508` for raw bit-count distance on a 2,000-board random sample.

## Controlled Ablation (`DQC + W0 Object Encoder` vs. `W0`)

Flat-MLP baselines differ from W0 in both input representation and planning algorithm, so I gave model-free DQC (~20.1M parameters) W0's exact object-centric encoder on the same 5M undirected scripted play datasets, compute- and sample-matched to W0's own single-A100 training budget (roughly 2.5 to 6.3 hours and 30M to 60M seen transitions; DQC trained for 60,000 gradient steps on 8-Cube and 34,392 gradient steps on 4×6 Lights-Out). Adding W0's object encoder enabled DQC's value network to pick a shortest-path button on all 284 held-out Lights-Out boards (`Spearman ρ = 0.996` vs. `0.554` for raw bit-count distance), yet its closed-loop robot solve rate, zero-shot cube scaling, and disturbance recovery still dropped far behind W0, consistent with W0's world model driving the gain.

| Evaluation | `DQC + W0 Object Encoder` (`5M`) | `W0` (`5M`, All-8) | W0 Advantage |
|---|---:|---:|---:|
| **8-Cube** (`1,500` steps) | `24.0%` *(peak `31.3%` at 27,000 steps)* | **`87.0%`** | `+55.7 to +63.0 pp` |
| **4×6 Lights-Out** (`1,000` steps) | `61.3%` *(at 34,392 steps)* | **`92.5%`** | `+31.2 pp` |
| **Zero-Shot 4-Cube** (`1,000` steps) | `20.0%` | **`93.8%`** | `+73.8 pp` |
| **Zero-Shot 12-Cube** (`2,500` steps) | `2.0%` | **`62.0%`** | `+60.0 pp` |
| **Zero-Shot 16-Cube** (`3,000` steps) | `0.0%` | **`27.0%`** | `+27.0 pp` |
| **Mid-Episode Poke Recovery** (`+15 cm`, 8-Cube) | `30.0%` | **`80.0%`** | `+50.0 pp` |

Native 8-Cube and 4×6 ablation runs used 3 evaluation seeds (150 episodes each), zero-shot probes used 50 episodes per cube count on seed 42, and mid-episode poke recovery tested the exact same 20 episodes where a placed cube was pushed 15 cm away mid-run. Raw logs are in `results/ablation_dqc_object_encoder.json`.

![Controlled Ablation: DQC + W0 Object Encoder vs W0](./fig5_controlled_ablation.png)

## Zero-Shot Object-Count Scaling (2 to 16 Cubes)

Because W0 represents each cube as a weight-shared object token, the same frozen 8-Cube checkpoint can run directly on smaller or larger cube counts with zero retraining. Each cube count below was evaluated across all 8 evaluation seeds (400 episodes per count). Task 1 leaves some cubes pre-placed as stationary obstacles, so the table reports both overall 5-task success and `Full Scramble (T2–T5)` across the 320 episodes where every cube starts displaced. Standalone code for the custom 12-Cube and 16-Cube environments and play collector is open-sourced in [`envs/`](./envs).

| Benchmark (Cube Count, Step Cap) | Suite | All-8 Success (`ok/400`) | Full Scramble (`T2–T5`, `ok/320`) | Mean Cubes Placed |
|---|---|---:|---:|---:|
| **2-Cube** (`cube-double`, `500`) | Official OGBench (Zero-Shot) | **`95.50 ± 2.33%`** (`382/400`) | **`94.38 ± 2.91%`** (`302/320`) | `1.93 / 2` |
| **4-Cube** (`cube-quadruple`, `1,000`) | Official OGBench (Zero-Shot) | **`93.75 ± 2.49%`** (`375/400`) | **`92.19 ± 3.12%`** (`295/320`) | `3.90 / 4` |
| **8-Cube** (`cube-octuple`, `1,500`) | Official OGBench (Train Count) | **`87.00 ± 5.76%`** (`348/400`) | **`83.75%`** (`268/320`) | `7.66 / 8` |
| **12-Cube** (`Cube12Env`, `2,500`) | Custom 5-Task (Zero-Shot) | **`62.00 ± 3.38%`** (`248/400`) | **`53.75 ± 4.43%`** (`172/320`) | `10.71 / 12` |
| **16-Cube** (`Cube16Env`, `3,000`) | Custom 5-Task (Zero-Shot) | **`27.00 ± 4.54%`** (`108/400`) | **`10.94 ± 4.42%`** (`35/320`) | `12.08 / 16` |
| *Ref: 16-Cube Fine-Tuned* (`3,000`) | Fine-tuned from 8-Cube on `10M` steps | `26.00 ± 2.62%` (`104/400`) | `11.56 ± 2.29%` (`37/320`) | `12.15 / 16` |

Frozen 8-Cube weights match and slightly edge the dedicated 4-Cube specialist zero-shot (`93.75%` vs. `92.25%`, across 7 NVIDIA T4 seeds at `93.14%` and 1 NVIDIA L4 seed at `98.0%`). They also match the 16-Cube model fine-tuned from the 8-Cube checkpoint on 10M custom 16-Cube steps (`27.00%` vs. `26.00%` on the exact same 400 seeds), suggesting 20M capacity and tight-clutter layout density may be the 16-Cube bottleneck.

## Run `verify_remote.py` Locally

`verify_remote.py` runs unmodified official `ogbench==1.2.2` MuJoCo physics locally on your own machine and checks `info["success"]` locally. The remote server returns 5-dimensional motor actions only, while server internals stay opaque until release.

To run your own seeds on unmodified `ogbench==1.2.2`, reach out on [X (@Skalvv)](https://x.com/Skalvv) for a reviewer token, then run:

```bash
pip install ogbench==1.2.2
python verify_remote.py cube-octuple-play-v0 5 987654 \
  --url https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run \
  --token <YOUR_TOKEN>
```

Supported environments: `cube-quadruple-play-v0`, `cube-octuple-play-v0`, and `puzzle-4x6-play-v0`.

Local UI preview in mock mode (CPU only):

```bash
pip install -r requirements.txt
W0_DEMO_MOCK=1 python app.py   # http://127.0.0.1:7860
```

## Files

- `envs/`: standalone 12-Cube and 16-Cube OGBench-parity MuJoCo environments and undirected scripted play collector
  - `envs/cube12_env.py`: 12-Cube 5-task OGBench-parity environment (`Cube12Env`, 2,500-step limit)
  - `envs/cube16_env.py`: 16-Cube 5-task OGBench-parity environment (`Cube16Env`, 3,000-step limit)
  - `envs/collect_cube16_play.py`: undirected scripted play collector for `Cube16Env` with zero goal overlap with evaluation tasks
- `verify_remote.py`: standalone `ogbench==1.2.2` local verifier client
- `app.py`, `sim_envs.py`: interactive web verifier UI and MuJoCo sandbox wrapper
- `modal_ui_app.py`, `requirements.txt`: Modal web deployment wrapper and Python dependencies
- `results_data.json`, `results/`: per-seed and per-task (`T1–T5`) JSON logs across all 8 evaluation seeds, plus `results/ablation_dqc_object_encoder.json` for the controlled `DQC + W0 Object Encoder` ablation
- `fig5_controlled_ablation.png`: controlled ablation comparison chart comparing `DQC + W0 Object Encoder` against `W0`

Weights and training code are withheld during active scaling.
