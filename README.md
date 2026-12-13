# W0

W0 is a ~20M-parameter offline model-based RL world model (a learned object-centric dynamics model paired with an offline value model) trained on a single Google Colab A100 from 5M steps of undirected scripted play. It is evaluated on three long-horizon benchmarks across UC Berkeley's OGBench (`cube-quadruple`, `puzzle-4x6`) and Horizon Reduction (`cube-octuple`). Full writeup and video demos: **[w0-world-model.pages.dev](https://w0-world-model.pages.dev)**.

**[Interactive Live Demo](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run)** *(5 free runs per day, no login)* · **[Technical Note](https://w0-world-model.pages.dev/technical-note.html)** · **[Video Archive](https://huggingface.co/datasets/skalvv/w0-videos)** · **[X (@Skalvv)](https://x.com/Skalvv)**

## Results (`ogbench==1.2.2`, 1 Locked Model, 8 Evaluation Seeds)

All headline W0 runs evaluate 1 locked model on unmodified `ogbench==1.2.2` using the official binary success flag (`info["success"] > 0.5`). Each benchmark averages 8 evaluation seeds: 3 fixed dev seeds (`42, 100, 2024`) and 5 untouched blind OS-entropy seeds (`1279456, 9347396, 4106720, 4105037, 6174731`), with 50 episodes per seed for 400 episodes per benchmark and 1,200 official episodes in total. Models train offline on 5M steps of undirected scripted play from `cube-quadruple-play-v0`, the first 5,000 episodes (5M steps) of `cube-octuple-play-100m-v0`, and `puzzle-4x6-play-v0`. W0, SHARSA, DQC, NS, QC-NS, and DCRL all use OGBench's official `-oraclerep-` goal representations, whereas original OGBench Table 2 conditioned on full raw state vectors.

| Method | Data | 4-Cube (`1,000` steps) | 8-Cube (`1,500` steps) | 4×6 Lights-Out (`1,000` steps) |
|---|---:|---:|---:|---:|
| **GCIQL / HIQL** *(OGBench Table 2; 8c: Horizon Reduction)* | `5M` *(1M on 8-Cube)* | `0%` | `0%` | `12 ± 1%` (`GCIQL`) / `3%` (`HIQL`) |
| **SHARSA** *(NeurIPS 2025)* | `100M / 1B` | `64–74%` *(100M)* | `36% (100M) / 21% (1B)` | `71%` *(1B)* |
| **DQC** *(ICLR 2026, 10 seeds)* | `100M` or `1B` | `92% [90, 93]` *(100M)* | `34% [33, 35]` *(1B)* | `83% [80, 86]` *(1B)* |
| **NS (n-step TD)** *(ICLR 2026)* | `100M` or `1B` | `27%` *(100M)* | `9%` *(1B)* | `91%` *(1B)* |
| **QC-NS** *(ICLR 2026)* | `100M` or `1B` | `53%` *(100M)* | `18%` *(1B)* | **`95% [93, 97]`** *(1B)* |
| **DCRL** *(Jeon & Lee, 2026, `arXiv:2609.02237`)* | `100M` or `1B` | `37%` *(100M)* | `5%` *(1B)* | `87%` *(1B)* |
| **DQC + W0 Object Encoder** *(in-house, 3 eval seeds, `k = 5`)* | `5M` | - | `24.0%` *(peak `31.3%`; `11.3%` iso)* | `90.7%` *(iso)* / `61.3%` *(cap)* |
| **W0 (1 locked model, 8 eval seeds, N = 400)** | **`5M`** | **`92.25 ± 3.11%`** | **`87.00 ± 5.76%`** | **`92.50 ± 3.16%`** |

- **Baseline citations and SHARSA reproductions:** `cube-octuple` was introduced in Horizon Reduction (Park et al., NeurIPS 2025, `arXiv:2506.04168`), where all 9 prior methods scored `0%` at 1M steps and `HFBC` (`27%`) and `HIQL` (`22%`) beat SHARSA (`21%`) at 1B steps. Park et al. report SHARSA at `0%` (1M), `16%` (10M), `36%` (100M), and `21%` (1B) on 8-Cube, plus `71%` (`DSHARSA 72%`) at 1B on `puzzle-4x6`. Later papers report SHARSA at `64%` (Li et al., ICLR 2026) and `74%` (Jeon & Lee, 2026) on 4-Cube at 100M, and `34%` (Li et al.) and `15%` (Jeon & Lee) on 8-Cube at 1B. On `puzzle-4x6`, W0 (`92.5%` at 5M) sits inside the `83–95%` 1B flat-MLP frontier (`DQC 83%`, `DCRL 87%`, `NS 91%`, `QC-NS 95%`) using `200×` less data.
- **Error bars and retraining provenance:** W0's `±` spread reflects evaluation-seed rollout variance on 1 locked model across 8 evaluation seeds, whereas DQC, QC-NS, and DCRL report spread across multiple independently trained models. Truly end-to-end from-scratch W0 runs (fresh value model plus fresh world model) score `89.75 ± 1.28%` on 1.0M 4-Cube across 8 eval seeds, `94.25 ± 1.98%` (`377/400`, 8 eval seeds) on pure isotropic 5M 4-Cube, and `91.00 ± 3.85%` (`364/400`, 8 eval seeds) with `284/284` exact `GF(2)` optimal moves on pure isotropic 5M `puzzle-4x6`, with pure isotropic end-to-end 8-Cube training in progress. Earlier 5M world-model-only retrainings reusing the cached seed-42 value model scored `85.00 ± 2.83%` on 4-Cube (8 eval seeds) and `86.50 ± 3.96%` on 8-Cube (8 eval seeds). On 4-Cube, late training slightly overfits from `93.3%` down to `85.7%`, so the `92.25%` headline froze the early dynamics backbone and refined the action head. 8-Cube uses OGBench's official 1,500-step limit (`55.75 ± 7.36%` at 1,000 steps).
- **4×6 Lights-Out inputs, inference, and offline math test:** Each of the 24 button tokens carries calibrated 3D MuJoCo workspace coordinates aligned with the robot end-effector frame, with zero toggle or XOR rules coded in. At inference, W0 uses zero simulator rollouts and zero board rules; its neural world model predicts candidate future button states and its offline value model scores the terminal predicted state. On an offline probe of 284 held-out random scrambles spanning optimal depths from 1 to 24 moves with no robot motion, W0 ranked a mathematically shortest-path button first on all 284 boards (`100.0%`, `Spearman ρ = 0.994` vs. `0.508` raw bit-count distance on a 2,000-board random sample).
- **3D point-cloud prototype and runtime:** A simulated single-camera 3D foreground point-cloud prototype reaches `86.7%` on 4-Cube (2M) and `65.7%` on 8-Cube (5M) across 6 evaluation seeds, vs. `0.0%` for JEPA4R on the same 3D foreground point-cloud `cube-quadruple` setup (JEPA4R scores `78.4%` single, `41.6%` double, and `18.4%` triple). On raw RGB pixels, OGBench Table 2 baselines reach `14 ± 1%` (`HIQL` `visual-cube-quadruple`) and `15 ± 1%` (`GCIVL` `visual-puzzle-4x6`), and LeWM was evaluated only on `cube-single` (`~74%`). This prototype uses JEPA4R's `PointCloudWrapper` with privileged simulator inputs (ground-truth MuJoCo foreground segmentation, `25%` ground-truth cube-ID stratified point sampling, noiseless synthetic depth, ground-truth 19-D proprioception, pulled-back camera, and sim-rendered goal point clouds) and has early tokenizer collapse issues to fix next. Amortized batched (`B = 25`) A100 latency is `4.8–15.5 ms/env` per 8-step chunk; live single-stream (`B = 1`) latency on Modal L4 is `~49 ms/chunk`.

## Controlled Ablation (`DQC + W0 Object Encoder` vs. `W0`)

Flat-MLP baselines differ from W0 in both input representation and planning algorithm, so I gave model-free DQC (~20.1M parameters, `k = 5`) W0's exact object-centric encoders on the same 5M undirected scripted play datasets. Summing value and world-model stages on one A100, W0 saw `~83M` transitions (`~2.5 hrs`) on 4-Cube, `~96.0M` transitions (`~5.5 hrs`) on 8-Cube, and `~38.4M` transitions (`~6.3 hrs`) on `puzzle-4x6`, while the single-GPU DQC runs saw `61.4M` transitions (`~2.4 hrs`, 60,000 steps at `B = 1,024`) on 8-Cube, `35.2M` (`~2.1 hrs`, 34,392 steps, wall-capped) on `puzzle-4x6` with the original encoder, and `~23.0M` (44,900 steps at `B = 512`) with W0's pure isotropic encoder. These runs are not strictly sample-matched, and DQC ran at `B = 1,024` or `512` (vs. `B = 4,096` recommended by Li et al.) with `obs_noise = 0` (vs. W0's `0.05`) and `k = 5` on `4×6` (vs. `h_a = 1` in Li et al., where `k = 5` drops flat-MLP DQC by `-15 pp` even at 1B).

On `puzzle-4x6`, the completed pure isotropic-encoder DQC run (`k = 5`, 44,900 steps) scored `90.7 ± 4.6%` (`136/150`, `T1–T3 = 100%`, `T4 = 96.7%`, `T5 = 56.7%`) with `284/284` exact `GF(2)` optimal moves, statistically close to W0 (`92.5%`, gap concentrated on 24-move `T5`: `56.7%` vs. `75.0%`), whereas the wall-capped original-encoder run stopped at `61.3%`. The world-model gap holds decisively on 8-Cube manipulation, zero-shot cube scaling, and mid-episode poke recovery, consistent with W0's world model driving the gain on those tasks.

| Evaluation | `DQC + W0 Object Encoder` (`5M`, `k = 5`) | `W0` (`5M`, All-8) | W0 Advantage |
|---|---:|---:|---:|
| **8-Cube** (`1,500` steps) | `24.0%` *(peak `31.3%` at 27,000 steps; `11.3%` iso)* | **`87.0%`** | `+55.7 to +63.0 pp` *(`+75.7` vs. iso)* |
| **4×6 Lights-Out** (`1,000` steps) | **`90.7%`** *(iso, 44,900 steps)* / `61.3%` *(orig cap)* | **`92.5%`** | Statistically close *(`T5`: `75.0%` vs. `56.7%`)* |
| **Zero-Shot 4-Cube** (`1,000` steps) | `20.0%` *(orig & iso)* | **`93.8%`** | `+73.8 pp` |
| **Zero-Shot 12-Cube** (`2,500` steps) | `2.0%` *(orig)* / `4.0%` *(iso)* | **`62.0%`** | `+58.0 to +60.0 pp` |
| **Zero-Shot 16-Cube** (`3,000` steps) | `0.0%` *(orig & iso)* | **`27.0%`** | `+27.0 pp` |
| **Mid-Episode Poke Recovery** (`+15 cm`, 8-Cube) | `30.0%` | **`80.0%`** | `+50.0 pp` |

Native 8-Cube and 4×6 ablation runs used 3 evaluation seeds (150 episodes each), zero-shot probes used 50 episodes per cube count on seed 42, and mid-episode poke recovery tested the exact same 20 episodes where a placed cube was pushed 15 cm away mid-run. Raw logs are in `results/ablation_dqc_object_encoder.json`.

![Controlled Ablation: DQC + W0 Object Encoder vs W0](./fig5_controlled_ablation.png)

## Zero-Shot Object-Count Scaling (2 to 16 Cubes)

Because W0 represents each cube as a weight-shared object token, the same frozen 8-Cube checkpoint can run directly on smaller or larger cube counts with zero retraining. Each cube count below was evaluated across all 8 evaluation seeds (400 episodes per count). Task 1 leaves some cubes pre-placed as stationary obstacles (for example, 12 of 16 cubes start already matched on 16-Cube Task 1), so the table reports both overall 5-task success and `Full Scramble (T2–T5)` across the 320 episodes where every cube starts displaced. Standalone code for the custom 12-Cube and 16-Cube environments and play collector is open-sourced in [`envs/`](./envs).

| Benchmark (Cube Count, Step Cap) | Suite | All-8 Success (`ok/400`) | Full Scramble (`T2–T5`, `ok/320`) | Mean Cubes Placed |
|---|---|---:|---:|---:|
| **2-Cube** (`cube-double`, `500`) | Official OGBench (Zero-Shot) | **`95.50 ± 2.33%`** (`382/400`) | **`94.38 ± 2.91%`** (`302/320`) | `1.93 / 2` |
| **4-Cube** (`cube-quadruple`, `1,000`) | Official OGBench (Zero-Shot) | **`93.75 ± 2.49%`** (`375/400`) | **`92.19 ± 3.12%`** (`295/320`) | `3.90 / 4` |
| **8-Cube** (`cube-octuple`, `1,500`) | Official OGBench (Train Count) | **`87.00 ± 5.76%`** (`348/400`) | **`83.75%`** (`268/320`) | `7.66 / 8` |
| **12-Cube** (`Cube12Env`, `2,500`) | Custom 5-Task (Zero-Shot) | **`62.00 ± 3.38%`** (`248/400`) | **`53.75 ± 4.43%`** (`172/320`) | `10.71 / 12` |
| **16-Cube** (`Cube16Env`, `3,000`) | Custom 5-Task (Zero-Shot) | **`27.00 ± 4.54%`** (`108/400`) | **`10.94 ± 4.42%`** (`35/320`) | `12.08 / 16` |
| *Ref: 16-Cube Fine-Tuned* (`3,000`) | Fine-tuned from 8-Cube on `10M` steps | `26.00 ± 2.62%` (`104/400`) | `11.56 ± 2.29%` (`37/320`) | `12.15 / 16` |

Frozen 8-Cube weights match and slightly edge the dedicated 4-Cube specialist zero-shot (`93.75%` vs. `92.25%`, across 7 NVIDIA T4 seeds at `93.14%` and 1 NVIDIA L4 seed at `98.0%`). On 16-Cube, frozen 8-Cube zero-shot (`27.00%` All-5, `10.94%` Full Scramble `T2–T5`) matches the 16-Cube model fine-tuned from the 8-Cube checkpoint on 10M custom 16-Cube steps (`26.00%` All-5, `11.56%` `T2–T5` on the exact same 400 seeds), suggesting 20M capacity and tight-clutter layout density may be the 16-Cube bottleneck.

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
- `results_data.json`, `results/`: per-seed and per-task (`T1–T5`) JSON logs across all 8 evaluation seeds, plus `results/ablation_dqc_object_encoder.json` for the controlled `DQC + W0 Object Encoder` ablations
- `fig5_controlled_ablation.png`: controlled ablation comparison chart comparing `DQC + W0 Object Encoder` against `W0`

I'm not publishing the weights and training code yet.

Private W0 v1 source & config archive SHA-256 timestamp (2026-12-13 UTC): 3989a97e49550d588a5dfaea2065356cf5d071b1ba501411f879efef5ce88415
