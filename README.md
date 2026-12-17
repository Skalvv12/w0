# W0: Offline World Model (Verifier, Environments, and Logs)

W0 is an offline model-based RL world model (~31M total parameters: ~24M dynamics world-model backbone, ~2.1M action-chunk head, and ~5.2M offline value model, with zero learned tokenizer parameters) trained on a single Google Colab A100 from 5M transitions of undirected scripted play per task. Across 8 evaluation seeds on unmodified `ogbench==1.2.2`, it reaches 92.3% on 4-Cube, 87.0% on 8-Cube, and 92.5% on 4×6 Lights-Out without task demonstrations, online interaction, or tree search.

**[Project Page & Videos](https://w0-world-model.pages.dev)** · **[Interactive Live Demo](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run)** (5 free runs per day, no login) · **[Technical Note](https://w0-world-model.pages.dev/technical-note.html)** · **[Video Archive (HF)](https://huggingface.co/datasets/skalvv/w0-videos)** · **[X (@Skalvv)](https://x.com/Skalvv)**

> [!NOTE]
> This repository contains the local `ogbench==1.2.2` verifier client (`verify_remote.py`), standalone 12-Cube and 16-Cube MuJoCo environments (`envs/`), the interactive verifier web UI (`app.py`), and full 8-seed JSON logs (`results/`). I'm not publishing the weights and training code yet.

## Main Benchmark Results

All headline W0 runs evaluate 1 locked checkpoint across 8 evaluation seeds (400 official episodes per benchmark, 1,200 official episodes total) on unmodified `ogbench==1.2.2` scoring `info["success"] > 0.5`. Models train offline on 5M transitions of undirected scripted play from `cube-quadruple-play-v0`, the first 5,000 episodes (1,000 steps per play episode, totaling 5M transitions) of `cube-octuple-play-100m-v0`, and `puzzle-4x6-play-v0`.

| Method | Source | Data | 4-Cube (1,000 steps) | 8-Cube (1,500 steps) | 4×6 Lights-Out (1,000 steps) |
|---|---|---:|---:|---:|---:|
| GCIQL / HIQL [1] | Park et al., 2025 | 5M | 0% | - | 12% [2] |
| Horizon Reduction (best of 9) [3] | Park et al., 2025 | 1M | - | 0% | 13% |
| SHARSA [4] | Park et al., 2025 / Li et al., 2026 | 100M / 1B | 64% (100M) | 36% (100M) | 71% (1B) |
| DQC [5] | Li et al., 2026 | 100M / 1B | 92% (100M) | 34% (1B) | 83% (1B) |
| NS (n-step TD) [5] | Li et al., 2026 | 100M / 1B | 27% (100M) | 9% (1B) | 91% (1B) |
| QC-NS [5] | Li et al., 2026 | 100M / 1B | 53% (100M) | 18% (1B) | 95% (1B) |
| DCRL [6] | Jeon & Lee, 2026 | 100M / 1B | 37% (100M) | 5% (1B) | 87% (1B) |
| DQC + W0 Object Encoder [7] | In-house control | 5M | - | 24.0 ± 6.9% | 90.7 ± 4.6% |
| **W0** [8] | **This work** | **5M** | **92.3 ± 3.1%** | **87.0 ± 5.8%** | **92.5 ± 3.2%** |

- **Evaluation variance vs. training variance:** W0's ± spread reflects rollout variance across 8 evaluation seeds on 1 locked checkpoint, whereas DQC, QC-NS, and DCRL report spread across multiple independently trained models. Published baselines are shown at paper-reported integer precision, and a dash (`-`) marks tasks not evaluated in that source.
- **Goal representations:** W0, SHARSA, DQC, NS, QC-NS, and DCRL all use OGBench's official `-oraclerep-` goal channels, whereas OGBench Table 2 conditioned on full raw state vectors. On `puzzle-4x6`, each of the 24 button tokens carries calibrated 3D MuJoCo workspace coordinates aligned with the robot end-effector frame on contact, with zero XOR or toggle rules coded in.
- **Horizons, checkpoints, and 4×6 frontier:** 8-Cube uses OGBench's official 1,500-step limit (W0 scores 55.8 ± 7.4% if truncated at 1,000 steps). On 4-Cube, the 92.3% headline froze an early dynamics backbone and refined the action head. On 4×6 Lights-Out, W0 at 5M transitions matches the 83% to 95% frontier of 1B-transition flat-MLP baselines using 200× less data.

<details>
<summary>Full protocol notes, seed list, multi-paper citations, retraining provenance, and 3D prototype</summary>

- **Evaluation seeds:** 3 fixed seeds (42, 100, 2024) and 5 held-out random seeds (1279456, 9347396, 4106720, 4105037, 6174731), 50 episodes per seed. Held-out seed means stay within 1.6 points of the fixed seeds on every official benchmark and within 2.8 points across zero-shot suites.
- **Multi-paper baseline citations:**
  - [1] OGBench Table 2 (Park et al., ICLR 2025, arXiv:2410.20092).
  - [2] At 5M transitions on `puzzle-4x6`, GCIQL scored 12 ± 1% and HIQL scored 3%.
  - [3] Horizon Reduction (Park et al., NeurIPS 2025, arXiv:2506.04168) introduced `cube-octuple`, where all 9 evaluated methods scored 0% at 1M transitions and IQL scored 13% on `puzzle-4x6`.
  - [4] SHARSA results span three papers: 4-Cube at 100M reports 64% from Li et al. (2026) and 74% from Jeon & Lee (2026). On 8-Cube, Park et al. report 36% at 100M (shown in table, 20× more data than W0) and 21% at 1B (200× more data than W0, where HFBC scored 27% and HIQL scored 22%), while reproductions at 1B report 34% in Li et al. and 15% in Jeon & Lee. On 4×6 at 1B, SHARSA scored 71% (DSHARSA 72%) in Park et al. Table 6, 64% in Li et al., and 55% in Jeon & Lee.
  - [5] Li et al. (ICLR 2026), Table 2 and Appendix Table 3 in arXiv:2512.10926v2 (Table 1 and Appendix Table 2 in ICLR 2026): DQC used action chunk length 5 on cubes and action chunk length 1 on 4×6; NS reached 91% (95% CI 86 to 94) and QC-NS reached 95% (95% CI 93 to 97).
  - [6] Jeon & Lee (2026, arXiv:2609.02237): 37 ± 4% on 4-Cube, 5 ± 1% on 8-Cube, and 87 ± 5% on 4×6.
  - [7] In-house DQC control detailed in Controlled Ablation below.
  - [8] Exact 2-decimal W0 headlines: 92.25 ± 3.11% on 4-Cube, 87.00 ± 5.76% on 8-Cube, and 92.50 ± 3.16% on 4×6.
- **Parameter budget and inference protocol:** Each locked W0 checkpoint totals ~31M parameters (~24M dynamics backbone, ~2.1M action-chunk head, and ~5.2M offline value model, zero learned tokenizer parameters). W0 executes closed-loop receding-horizon control with action chunk length 8 (`k = 8` environment steps per replanning call), sampling a small fixed batch of candidate multi-horizon futures (4 on 4-Cube, 8 on 8-Cube and 4×6, up to roughly 500 steps ahead), scoring candidates with the frozen offline value model, and selecting an 8-step chunk from scored action proposals using the learned action-value model with zero simulator rollouts or tree search. Parallel evaluation mode predicts all horizon checkpoints simultaneously; sequential mode (used by all three locked headline checkpoints) predicts long-horizon waypoints first and then predicts finer intermediate states conditioned on them.
- **From-scratch retraining provenance:** On 5M 4-Cube, an unrefined value-model swap scored 90.0% across 6 eval seeds in parallel mode (87.7% sequential), and a world-model-only retraining reusing the cached seed-42 value model scored 85.0 ± 2.8% across 8 seeds. On 5M 8-Cube, a world-model-only retraining reusing the cached seed-42 value model scored 86.5 ± 4.0% across 8 seeds. Truly end-to-end from-scratch runs (fresh value model plus fresh world model) score 89.8 ± 1.3% on 1.0M 4-Cube across 8 seeds, plus ongoing purely isotropic end-to-end 5M runs scoring 94.3 ± 2.0% on 4-Cube (377/400) and 91.0 ± 3.9% on 4×6 Lights-Out (364/400, 284/284 GF(2)), alongside 88.7 ± 4.6% across 3 evaluation seeds (133/150) on 8-Cube from an isotropic value-model swap only on top of the existing 8-Cube dynamics backbone (not yet an end-to-end from-scratch isotropic run).
- **Offline 4×6 Lights-Out algebra check:** Tested offline with no robot motion on 284 held-out random scrambles spanning optimal depths 1 to 24, where the probe harness constructs the 24 candidate next states deterministically from the known 4×6 toggle matrix (XORing each single-button cross-flip mask with a fixed neutral rest robot proprioception vector, without physics or world-model rollouts) and ranks them purely with W0's offline value network. W0 ranked a shortest-path button first on all 284 boards (100.0%). Across 2,000 held-out 4×6 boards spanning 0 to 24 optimal moves, predicted distance from W0's value network correlates with true minimal GF(2) presses at Spearman rho 0.994, compared with 0.042 against raw Hamming bit mismatch (and 0.992 versus -0.020 on uniformly sampled random boards).
- **Exploratory 3D point-cloud prototype:** Using JEPA4R's `PointCloudWrapper`, an early prototype reaches 86.7% on 4-Cube (2M) and 65.7% on 8-Cube (5M) across 6 eval seeds, with early 3D tokenizer collapse remaining to fix. This setup relies on privileged simulator inputs: noiseless depth, ground-truth MuJoCo foreground segmentation, 25% cube-ID stratified sampling, ground-truth robot joint angles, a pulled-back camera, and sim-rendered goal point clouds. It compares strictly against 0.0% for JEPA4R (Dong et al., 2026, arXiv:2611.19771), which trained on 6M steps including expert demos on the same 3D foreground `cube-quadruple` setup (78.4% single, 41.6% double, 18.4% triple). On raw RGB pixels, OGBench Table 2 baselines reach 14 ± 1% for HIQL on `visual-cube-quadruple` (GCIVL 0%) and 15 ± 1% for GCIVL on `visual-puzzle-4x6`, while LeWM (Maes et al., 2026, arXiv:2603.19312) was evaluated only on `cube-single` (~74%).
- **Inference latency:** Batched A100 inference throughput (batch size 25 environments) is 4.8 to 15.5 ms per environment per 8-step action chunk; live single-stream Modal L4 latency is roughly 49 ms per 8-step action chunk.

</details>

## Controlled Ablation

Flat-MLP baselines differ from W0 in both input representation and planning algorithm. To separate those factors, I trained a model-free DQC baseline (~20.1M trainable parameters, ~26.5M including target EMA networks, action chunk length 5) with W0's object encoders on the exact same 5M undirected scripted play datasets (`results/ablation_dqc_object_encoder.json`).

![Controlled Ablation: DQC + W0 Object Encoder vs W0](./fig5_controlled_ablation.png)

*Figure 1: Model-free DQC using W0's object encoders (each bar tagged `orig` or `iso` for original vs. isotropic encoder) versus W0 across native 5M benchmarks, zero-shot cube-count transfer from the frozen 8-Cube checkpoint, and mid-episode +15 cm hand-poke full-episode solve. Figure 1 plots W0's full 8-seed means (plus dashed Full Scramble T2 to T5 markers at 53.8% on 12-Cube and 10.9% on 16-Cube), whereas Table 2 lists W0 on the exact matched seeds evaluated for DQC (88.0%, 93.3%, 92.0%, 64.0%, and 26.0%). Solid whiskers show ±1 SD across evaluation seeds on W0 (8 seeds) and native DQC (3 seeds); dashed whiskers (†) show 95% Wilson confidence intervals on single-seed DQC zero-shot (50 episodes) and both hand-poke bars (20 episodes).*

| Evaluation | Protocol | DQC + W0 Object Encoder | W0 (Matched Seeds) | Delta (pp) |
|---|---|---:|---:|---:|
| 8-Cube (1,500 steps) [1] | 3 seeds (150 eps) | 24.0 ± 6.9% (orig) | 88.0 ± 5.3% | +64.0 |
| 4×6 Lights-Out (1,000 steps) [2] | 3 seeds (150 eps) | 90.7 ± 4.6% (iso) | 93.3 ± 1.2% | +2.6 |
| Zero-Shot 4-Cube (1,000 steps) | Seed 42 (50 eps) | 20.0% (orig/iso) | 92.0% | +72.0 |
| Zero-Shot 12-Cube (2,500 steps) [3] | Seed 42 (50 eps) | 4.0% (iso) | 64.0% | +60.0 |
| Zero-Shot 16-Cube (3,000 steps) | Seed 42 (50 eps) | 0.0% (orig/iso) | 26.0% | +26.0 |
| Hand-Poke: Poked cube re-placed (+15 cm) | 20 episodes | 95.0% (orig) | 100.0% | +5.0 |
| Hand-Poke: Full episode solved (+15 cm) | 20 episodes | 30.0% (orig) | 80.0% | +50.0 |

[1] DQC with W0's original encoder peaked at 31.3 ± 8.1% at 27,000 gradient updates before drifting to 24.0 ± 6.9% at 60,000 updates; the isotropic encoder variant scored 11.3 ± 4.6%.

[2] The isotropic-encoder DQC run (wall-capped at 200 minutes after 44,871 gradient updates and 23.0M seen transitions) scored 90.7 ± 4.6% and 284/284 on the offline GF(2) optimal-move probe. An earlier wall-capped original-encoder run (34,392 updates, 35.2M seen transitions) stopped at 61.3 ± 1.2%.

[3] On Zero-Shot 12-Cube, the isotropic-encoder DQC variant scored 4.0% overall (2/50) and the original-encoder variant scored 2.0% overall (1/50); both scored 0.0% on Full Scramble Tasks 2 to 5.

Object-centric encoding largely closes 4×6 Lights-Out inside model-free DQC, while the world-model gap holds decisively on 8-Cube manipulation (+64.0 pp), zero-shot cube scaling (+72.0 pp on 4-Cube, +60.0 pp on 12-Cube, +26.0 pp on 16-Cube), and full-episode poke completion (+50.0 pp). On the +15 cm hand-poke test, both metrics matter together: DQC re-placed the single pushed cube in 19 of 20 episodes (95.0% versus 100.0% for W0, +5.0 pp), so its 30.0% versus 80.0% full-episode solve reflects its lower native 8-Cube completion rate. Two confounds apply: W0 processed ~38.4M to ~96.0M seen transitions across value and world-model stages versus 23.0M to 61.4M for single-GPU DQC (not strictly compute- or sample-matched), and single-GPU DQC trained at batch size 1,024 or 512 instead of 4,096, with zero observation noise instead of W0's 0.05, and with action chunk length 5 on 4×6 instead of the official action chunk length 1.

## Zero-Shot Object-Count Scaling

Because W0 represents each cube as a weight-shared object token, the frozen 8-Cube checkpoint runs directly on smaller or larger cube counts with zero retraining across all 8 evaluation seeds (400 episodes per count). Across both official `ogbench==1.2.2` (2-, 4-, and 8-Cube) and the custom 12- and 16-Cube suites, only Task 1 starts with part of the board already matched (1/2 on 2-Cube, 2/4 on 4-Cube, 4/8 on 8-Cube, 8/12 on 12-Cube, and 12/16 on 16-Cube), while Tasks 2 to 5 start with every cube displaced (0/N matched). The table reports both overall 5-task success and Full Scramble across those 320 episodes in Tasks 2 to 5. Standalone code for the custom 12-Cube and 16-Cube environments is open-sourced in [`envs/`](./envs).

| Benchmark (Step Cap) | Setting | All 5 Tasks (400 eps) | Full Scramble T2 to T5 (320 eps) | Mean Cubes Placed |
|---|---|---:|---:|---:|
| 2-Cube (500 steps) | Zero-shot | 95.5 ± 2.3% | 94.4 ± 2.9% | 1.93 / 2 |
| 4-Cube (1,000 steps) | Zero-shot | 93.8 ± 2.5% | 92.2 ± 3.1% | 3.90 / 4 |
| 8-Cube (1,500 steps) | Trained | 87.0 ± 5.8% | 83.8 ± 7.2% | 7.66 / 8 |
| 12-Cube (2,500 steps) | Zero-shot | 62.0 ± 3.4% | 53.8 ± 4.4% | 10.71 / 12 |
| 16-Cube (3,000 steps) | Zero-shot | 27.0 ± 4.5% | 10.9 ± 4.4% | 12.08 / 16 |
| 16-Cube 10M (3,000 steps) | Fine-tuned | 26.0 ± 2.6% | 11.6 ± 2.3% | 12.15 / 16 |

On 4-Cube, frozen 8-Cube weights match and slightly edge the dedicated 4-Cube model (93.8% versus 92.3%). On 16-Cube, frozen 8-Cube zero-shot matches a 16-Cube model fine-tuned from the 8-Cube checkpoint on 10M custom 16-Cube transitions on the exact same 400 seeds (27.0% versus 26.0% overall, and 10.9% versus 11.6% on Full Scramble), suggesting dynamics capacity (~24M backbone, ~31M total) and tight-clutter layout density may be the bottleneck.

## Verification

### 1. Browser Demo (Zero Install)

Run official Tasks 1 to 5, custom cube layouts, mid-episode pokes, and interactive 4×6 Lights-Out boards directly in the **[Interactive Live Demo](https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run)** (5 free runs per day, no login).

### 2. Local `ogbench==1.2.2` CLI (`verify_remote.py`)

`verify_remote.py` executes unmodified official `ogbench==1.2.2` MuJoCo physics locally on your machine, masks goal vectors client-side down to official `-oraclerep-` channels (zeroing robot proprioception and unactuated entity channels before HTTPS serialization so external verifiers can inspect every transmitted byte, with an idempotent server-side mirror for backward compatibility), clips returned 5-dimensional motor actions to `[-1.0, 1.0]`, and checks `info["success"]` locally. Every reset and action response returns `X-W0-Checkpoint-Id` and `X-W0-Checkpoint-Sha` headers plus matching `checkpoint_id` and `checkpoint_sha` JSON fields (`w0-4cube`, `w0-8cube`, `w0-puzzle4x6`), which `verify_remote.py` logs and verifies against mid-episode drift (with optional `--expect-sha`). Pass `--checkpoint` (alias `--pin-checkpoint`) to explicitly pin `w0-8cube` across zero-shot 2-, 4-, 12-, and 16-cube runs. To request a reviewer token, email [valentin.skalenchuk@gmail.com](mailto:valentin.skalenchuk@gmail.com) or message [@Skalvv on X](https://x.com/Skalvv).

```bash
git clone https://github.com/Skalvv12/w0.git && cd w0
pip install ogbench==1.2.2
# Native 8-Cube verification (client-side -oraclerep- masking + provenance checks)
python verify_remote.py cube-octuple-play-v0 5 987654 \
  --url https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run \
  --token <REVIEWER_TOKEN>
# Zero-shot 12-Cube verification pinned explicitly to the 8-Cube checkpoint
python verify_remote.py cube-duodecuple-play-v0 2 987654 \
  --checkpoint w0-8cube \
  --url https://skalvv12--w0-verifier-w0verifierui-web.us-east.modal.run \
  --token <REVIEWER_TOKEN>
```

Supported environments: `cube-double-play-v0`, `cube-quadruple-play-v0`, `cube-octuple-play-v0`, `cube-duodecuple-play-v0`, `cube-hexadecuple-play-v0`, and `puzzle-4x6-play-v0` (pin `--checkpoint w0-8cube` explicitly for zero-shot 2-, 4-, 12-, and 16-cube evaluations).

### 3. Offline Logs, Custom Environments, and Local UI Preview

All per-seed and per-task evaluation logs live in [`results/`](./results). To instantiate the standalone 12-Cube or 16-Cube environments locally:

```python
import sys
sys.path.insert(0, "envs")
from cube16_env import make_cube16_env

env = make_cube16_env()
obs, info = env.reset(seed=42, options={"task_id": 2})
```

Local verifier UI preview in mock mode (CPU only):

```bash
pip install -r requirements.txt
W0_DEMO_MOCK=1 python app.py   # http://127.0.0.1:7860
```

## Repository Contents

**Verification & Web UI**
- `verify_remote.py`: standalone `ogbench==1.2.2` local verifier client
- `app.py`, `sim_envs.py`: interactive verifier UI and MuJoCo sandbox wrapper
- `modal_ui_app.py`, `requirements.txt`: Modal web deployment wrapper and Python dependencies

**Custom Multi-Cube Environments**
- `envs/cube12_env.py`: standalone 12-Cube 5-task OGBench-compatible environment (`Cube12Env`, 2,500-step cap)
- `envs/cube16_env.py`: standalone 16-Cube 5-task OGBench-compatible environment (`Cube16Env`, 3,000-step cap)
- `envs/collect_cube16_play.py`: undirected scripted play collector for `Cube16Env` with zero goal overlap with evaluation tasks

**Evaluation Logs & Figures**
- `results_data.json`, `results/`: per-seed and per-task JSON logs across all 8 evaluation seeds, plus `results/ablation_dqc_object_encoder.json`
- `fig5_controlled_ablation.png`: controlled ablation comparison chart comparing DQC + W0 Object Encoder against W0

## Provenance & Contact

- **Private W0 source and config archive SHA-256 (committed 2026-12-13 UTC):** `3989a97e49550d588a5dfaea2065356cf5d071b1ba501411f879efef5ce88415`
- **Author:** Valentin Skalenchuk · [valentin.skalenchuk@gmail.com](mailto:valentin.skalenchuk@gmail.com) · [X (@Skalvv)](https://x.com/Skalvv) · 14 December 2026
