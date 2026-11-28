<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NeuralMTI

NeuralMTI is a learned clutter suppressor for range-Doppler maps, a small U-Net with windowed attention that cleans each CPI's map after the rank-1 SVD clutter suppression, removing the residue near zero Doppler and keeping the movers. This package holds the network, the detection stage, and the tools to generate training data with this SDK's ray tracer and to train and evaluate the network.

> **Early access: NeuralMTI v0.1.0.** v0.1.0 was trained on simulation only, with metallic-sphere targets on boresight-cone trajectories (3–8.4 m/s, plus slow 0.5–2 m/s walks) in the SF 8-site scene, with simulated receiver impairments (timing and phase drift, carrier offset, clutter decorrelation). It carries over to TR 38.901 targets, whose maps look alike, but other trajectories, scenes and captures are untested. Interfaces and checkpoints may change.

[`examples/neural_mti_model_walkthrough.ipynb`](../../../../examples/neural_mti_model_walkthrough.ipynb) walks through all of what follows on one site, with figures.

## Architecture and references

NeuralMTI is a learned denoiser fed with aligned history, a convolutional U-Net [1] with a shifted-window (Swin) transformer bottleneck [2], an arrangement in the family of Swin-Unet [3]. It aligns its history with the Doppler shear, which every range-Doppler map carries exactly ([`warp`](warp.py)), so it needs no motion estimate or track. The network is trained from scratch, in this case using synthetic sensing data. It can also be trained with measured captures, assuming accurate tracking data for the moving targets is available.

1. O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
2. Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows," ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
3. H. Cao et al., "Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation," ECCV Workshops 2022. [arXiv:2105.05537](https://arxiv.org/abs/2105.05537)

## How the model works

The design follows from what a range-Doppler (RD) map made by this SDK looks like after rank-1 SVD clutter suppression. SVD removes the static scene, but two things are left. Timing jitter and phase decorrelation across the CPI raise the rank of the static clutter, so a residue remains around zero Doppler. And a slow mover sits close to the clutter subspace, so the projection removes it too. A network that saw only the suppressed map would have to tell residue from a mover by shape alone. NeuralMTI is given more evidence, and is trained against a target that is exact.

### What the network sees

Each window becomes a stack of maps in dB above that window's own noise floor (the median magnitude outside the zero-Doppler notch), clipped to −10 to +50 dB. Every channel is relative to its window's floor, so the network cannot learn an absolute gain. v0.1.0 reads seven channels ([`input_stack`](inference.py)):

| ch | name | what it carries |
|---|---|---|
| 0 | `svd` | the SVD k=1 map, what a detector uses today; the output is built on it |
| 1 | `raw` | the unsuppressed map, which still holds the evidence SVD removed |
| 2 | `temporal_mean` | mean of the current SVD map and its shear-aligned predecessors (up to `temporal_span` = 8) |
| 3 | `temporal_std` | per-cell standard deviation of that same aligned stack |
| 4, 5 | `raw_temporal_mean`, `raw_temporal_std` | the same two statistics on the raw maps |
| 6 | `temporal_count` | a constant plane, the share of the predecessors that are real windows |

The alignment is the Doppler shear ([`warp`](warp.py)). A scatterer's range changes at its own radial velocity, and every Doppler row of an RD map is a velocity, so an earlier map is aligned onto the current one by translating each row in range by that row's velocity times the time difference. This needs no tracker, no detections and no label, and it holds for any number of movers, including none. After alignment, a mover whose velocity matches its row stays in the same range bin, so its standard deviation over the stack is low. Clutter residue sits in a row whose velocity is not its own, so the shear displaces it from frame to frame and its standard deviation is high. That contrast is what lets the network separate the two, and it costs one extra standard deviation on the stack the mean already needs. The frames are aligned in position, not phase, so they are combined in power, and noise falls as the square root of the number of frames. The shear is also first order in the time difference, exact for a constant velocity; a strongly manoeuvring mover drifts off its own velocity row over the span.

The raw statistics (channels 4 and 5) are there because SVD can partly cancel a slow mover; its evidence survives in the unsuppressed maps. The count plane (channel 6) is there because at the start of a segment, or after a gap, fewer than `temporal_span` predecessors exist. With the `real` fallback (v0.1.0's) only existing predecessors are stacked, so a standard deviation built from the current window alone is zero in every cell, which would look like a mover everywhere; the count tells the network how far channels 2 to 5 can be trusted.

### What it predicts

The output is channel 0 plus a learned correction in dB. In v0.1.0's attenuation-only form the correction is `−softplus(head)`, so the network can lower any cell of the SVD map but can never raise one, so it cannot invent a target the SVD map did not show. The last layer of the head starts near zero, a correction of about 0.05 dB, so an untrained network is close to the identity, and every departure from the SVD map has to be paid for by the loss.

The network is a U-Net with two downsamples (widths 40, 80, 160), two shifted-window attention blocks at the bottleneck (8 × 8 windows, 4 heads, a relative position bias) and 1.35 M parameters ([`model`](model.py)). The receptive field is tens of cells, not thousands, because a point target in these maps is several cells wide and its sidelobes sit at fixed offsets from the main lobe; attention lets a sidelobe be matched to the main lobe that produced it. Its normalization is over the channels at each cell and uses no spatial statistics, so the response to a target does not depend on how much empty map surrounds it; training on crops therefore agrees with inference on full maps.

![NeuralMTI v0.1.0 architecture: the 7-channel input stack, a U-Net with two downsamples and two shifted-window attention blocks at the bottleneck, and an attenuation-only head added to channel 0](../../../../examples/assets/neural_mti_architecture.png)

### Where the training target comes from

A real capture holds movers and clutter together, so a "movers only" map to learn from does not exist. The ray tracer provides one. [`export_training_data`](export_training_data.py) traces each run once and splits the solved paths into those that touch a target and the rest. It sounds the same CPIs three ways:

- `full`: every path, plus the link's receiver noise;
- `clean`: the target paths only;
- `clutter`: the noiseless `full` minus `clean`, so that `clean + clutter` is the noiseless full channel by construction (`export_training_data check` compares it with the sounding of the non-target paths).

The receiver impairments of the run (timing walk, phase walk, carrier offset) are applied to all three alike. The data-driven inter-slot phase correction is estimated once, on `full`, and applied to all three. Estimated on the target stream it would read the mover's own Doppler as phase drift and remove it, dragging the target to zero. The training target of a window is its `clean` RD map plus noise matched to the floor of the network's input (`--clean-target-noise matched`, the default). A run with no mover has a target that is only that floor, so the network is also trained not to make targets appear. None of this depends on how many targets there are.

![The training pipeline. The network sees the full stream through impairments, DSP chain and 7-channel stack, and the target is the clean stream through the same impairments and DSP chain](../../../../examples/assets/neural_mti_pipeline.png)

### The training objective

Write `y` for the target map and `o` for the network's output, both in dB above the floor, and `e = o − y`, with `e⁺ = max(e, 0)` (clutter left standing) and `e⁻ = max(−e, 0)` (signal taken away). The loss ([`train`](train.py)) is

```math
L = T_f(e^+) + T_f(e^-) + \lambda_{floor}\,\mathrm{mean}(e^+) + \lambda_{keep}\,\mathrm{mean}\big(\sigma\big(\tfrac{y-\theta}{3}\big)\,e^-\big) + \lambda_{cons}\,L_{cons}
```

where `T_f(d)` is the mean of the largest `f·N` values of `sqrt(d² + ε²)` over all `N` cells of the batch (a Charbonnier error, a smooth L1, in dB). v0.1.0 uses `f` = 0.05, `ε` = 10⁻³, `λ_floor` = 0.10, `λ_keep` = 0.30, `θ` = 5 dB and `λ_cons` = 0.10 (`--cvar-frac`, `--lambda-floor`, `--traj-weight`, `--traj-threshold-db`, `--consistency`).

**A tail, not a mean.** About 87% of the cells of an RD map are floor, so a mean is mostly a mean over the floor. The first network trained on a weighted mean learned to emit the floor everywhere. Stratifying the mean fixed that and produced a network that smoothed the floor while leaving a 34 dB error on a clutter ridge covering 1% of the map, enough to take detection to zero and not enough to matter to an average. Reweighting cannot escape this, because however large a multiplier the bright cells get, they stay a small share of a mean, and the multiplier and the threshold that selects them have no source outside the data they were tuned on. So the main terms average only the worst 5% of cells, in dB because the useful dynamic range spans about 50 of them. Whatever is failing worst sets the gradient, and as it improves, the next failure takes its place, so the movers need no term of their own.

**Split by the sign of the error.** A single tail was not enough. Residual clutter costs about 30 dB and a lost mover about 16, so clutter fills the tail. In the worst 5% cells of a network trained that way, 98.1% were clutter and 0.63% were mover, and the objective could not see what it was destroying. A lost mover is the output below the target and surviving clutter is the output above it, so taking the tail of each side separately, `T_f(e⁺) + T_f(e⁻)`, gives each failure its own budget. No threshold is needed, since the sign is in the data. On the same network the movers go from 0.63% of one tail to 22% of the under-prediction tail. The two are summed, not maximized, so that neither branch is let drift while the other is worked on, and both use the same denominator (every cell in the batch), so `f` means the same thing in each.

**Floor term.** `λ_floor·mean(e⁺)` pulls every cell that is above the target down, not only those in the tail, which keeps noise and residue above the target down everywhere.

**Keep term.** `λ_keep·mean(σ((y−θ)/3)·e⁻)` penalizes suppression where the target has energy. The sigmoid gate opens for cells more than `θ` above the floor (a mover's main lobe) and is closed at the floor, so it protects movers without asking the network to reproduce target speckle. It is off by default (`--traj-weight 0`) and on in v0.1.0's recipe.

**Shear consistency.** The network is run over `--rollout` consecutive windows. The output for one window, warped forward onto the next by the same analytic shear as the input channels, should agree with the next window's output, over the cells the warp validly covers (the mask `shear_map` returns, which is also the validity the dataset gives the network as a channel). `L_cons` is the Charbonnier error between them. It is weighted low on purpose, because pushed hard it buys consistency by making the output constant in time, which scores perfectly and denoises nothing. v0.1.0's recipe uses `--rollout 2`; the default is 8, the whole temporal span.

The trainer also has three further optional terms (a near-zero-Doppler keep term, a peak-preservation term and a per-window tail); all are off by default and off in v0.1.0. During training it logs diagnostics that are read and not optimized, `keep_bias_db` (the mean signed error over the cells that must survive; strongly negative means a collapse in progress) and the share of each tail made of movers and of bright clutter. v0.1.0's recipe stops training early on the validation score (`--patience 40`; off by default).

## Using a checkpoint in the detection chain

A detection config turns the stage on by naming its block:

```json
"neural_mti": {"checkpoint": "checkpoints/neural_mti_v0.1.0.pt"}
```

`device` (`"auto"`, `"cpu"`, `"cuda"`) and `n_integrated` are optional. Every detection command also takes `--neural-mti CHECKPOINT`, which sets the checkpoint over the config's, and `--no-neural-mti`, which drops the block. Without the block the chain is the plain one. With it, both the ray-traced and the measured application put each CPI's antenna-combined map through the network (`aerial_isac.pipeline.detection.neural_mti_map`) before the detector. The run refuses a radar chain the checkpoint was not trained on. For v0.1.0 that is 400 slots/s, 40-slot CPIs, 128 × 4096 FFTs (`oversampling_doppler` 3.2, `oversampling_delay` 2.5), and a rank-1 SVD with no Doppler band and no spatial null. The antennas are combined as the chain does, by summed power; v0.1.0 was trained on the mean of the antennas' magnitudes (`ant_combine=magnitude_avg`). The two agree up to a constant when the antennas respond alike; on the walkthrough runs v0.1.0's target-to-clutter ratio (TCR) stayed within 0.7 dB. A checkpoint trained for the power sum avoids the difference.

```bash
P=examples/simulation/parking-lot
aerial-isac detect-simulated -n $P/network.json \
    -w $P/walk-world.json --sim $P/neural-mti-sim.json --cpi-slots 40 \
    -c $P/neural-mti.json -o run_on
```

The same command with `--no-neural-mti` is the baseline without the network.

`neural-mti.json` expects the checkpoint at `checkpoints/neural_mti_v0.1.0.pt` under the directory the command runs in. The v0.1.0 weights are on Hugging Face, [`nvidia/aerial-isac-neural-mti`](https://huggingface.co/nvidia/aerial-isac-neural-mti). `python -c "from aerial_isac.pipeline.neural_mti.weights import download_weights; download_weights()"` puts them there (the walkthrough does it on its first run; `HF_TOKEN` if the repository needs one), or train a checkpoint as below and point `neural_mti.checkpoint` at its file. A run whose checkpoint is missing stops before it traces or opens a capture, and names `download_weights()`.

## Training a checkpoint

Five steps, all `aerial-isac neural-mti <tool>` (`aerial-isac neural-mti --help` lists the tools). This is v0.1.0's recipe on its own training set. Run them from the repository root; `$DS` is any directory with room for the dataset.

```bash
NM="aerial-isac neural-mti"
DS=<out>/nmti_sf8_sphere

# 1. plan: every site of the SF 8-site scene, v0.1.0's 352 runs, targets as metallic spheres
#    (--target-model tr38901 for TR 38.901 targets instead)
$NM plan --scene neural-mti-training --target-model sphere --out $DS/plan

# 2. trace and export every run, one shard per GPU
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g $NM export --dataset $DS --impair rx_drift --shard $g/8 &
done; wait
$NM index --dataset $DS       # dataset.json, window split 0.8/0.1/0.1 in every run
$NM check --dataset $DS       # split residual, truth-cell hit rate, corpus load

# 3. the variant cache of every exported link
for d in $DS/export/*/link*/; do
  $NM cache --export $d --build --span 5 --variants 2 --temporal-span 8 \
      --temporal-fallback real --precompute-temporal --no-report
done

mkdir -p checkpoints
# 4. train (v0.1.0's recipe: slow-mover runs thinned to every 4th training window)
$NM train --dataset $DS --span 5 --channels 7 --temporal-span 8 \
    --epochs 240 --batch 32 --lr 8e-4 --workers 16 --rollout 2 \
    --consistency 0.10 --lambda-floor 0.10 --traj-weight 0.30 \
    --attenuate-only --patience 40 --thin-runs _ped_ --thin-stride 4 \
    --out checkpoints/neural_mti.pt

# 5. evaluate on the test windows, on the checkpoint's own processing
$NM eval --dataset $DS --split test --span 5 --own-processing --checkpoint checkpoints/neural_mti.pt
```

Then set `neural_mti.checkpoint` to the new file and run `detect-simulated` as above.

**What it costs.**
- **Data.** Step 2 ray-traces 352 runs (8 sites, 1–3 targets each or none). It is the long step, sharded over the GPUs; the slow-mover runs take longest, as their targets walk for up to about a minute.
- **Training.** Training v0.1.0 on the resulting 31,188 windows takes about 70 minutes on one A100.

**What it reads.** This repository and the installed Sionna RT:
- the scene, `examples/simulation/neural-mti-training/scene`: Sionna RT's `san_francisco` on flat ground plus the meshes included there, its `scene.xml` built on first use;
- the sites, targets and run composition, `examples/simulation/neural-mti-training`.

The tracing uses this SDK's ray tracer, `aerial_isac.pipeline.rt`. `aerial-isac neural-mti plan --scene parking-lot` plans runs of the smaller parking-lot scene instead, with random TR 38.901 targets.

## The modules

| module | what it is |
|---|---|
| `cli` | `aerial-isac neural-mti` with the tools `plan`, `export`, `index`, `check`, `cache`, `train`, `eval` |
| `model`, `config`, `inference` | the network, its DSP config, and its input stack (7 channels: suppressed and raw maps, their shear-aligned temporal mean and STD, the share of real predecessors) |
| `stage` | the network as a causal per-link stage of the detection chain, with the checks against the trained chain |
| `plan_runs` | plans the runs to trace |
| `export_training_data` | traces a plan and exports each run (CSI streams full / clean / clutter, RD maps, truth) |
| `export` | the run format the other tools read (`write_run`, `load_run`) |
| `dataset`, `corpus` | the per-run variant cache and the dataset of all runs, with its leak-free window split |
| `train`, `eval`, `metrics`, `baselines` | training, scoring against the SVD / MTI baselines, the metrics |
| `weights` | `download_weights()`, the v0.1.0 checkpoint from Hugging Face at a pinned revision, checked against its SHA-256 |
| `rdchain`, `warp`, `impair` | the range-Doppler chain, the temporal shear, the receiver impairment model, the TA / phase corrections (libraries with no command of their own) |

## Known limitations

- **Simulation only.** v0.1.0 was trained on ray-traced data. The `rx_drift` impairments model a receive chain's timing and phase drift but are not a measured chain, and the per-scatterer clutter decorrelation of v0.1.0's training data is not reproduced by the training-data export. Results against the SVD baselines are on simulation; evaluation on captures is future work.
- **The training-data export and the detection chain render maps differently.** The export (`export_training_data`) applies its own impairments, timing and phase corrections, a mean-of-magnitudes antenna combination and a 65 m crop; `detect-simulated` does not. With impairments in the simulation it feeds the model residue it was not trained on, and `check_chain` does not flag the difference. v0.1.0's reported results describe the training path; a shared path is planned.
- **One numerology.** The training-data export and the detection stage assume v0.1.0's chain (400 slots/s, 30 kHz, 40-slot CPIs, 4 receive antennas, SRS config 61 on comb 2) and refuse another.
- **Path lengths from 0 to about 129 m.** The stage sees the span v0.1.0 was trained on and drops the map outside it, negative path lengths included. A run whose reporting window (`plot.min_range_plot` to `plot.max_range_plot`) reaches outside it is refused at start-up; `neural-mti.json` reports from 0 to 125 m, with and without `--no-neural-mti`, so the two runs compare like with like. A measured run with the stage loses the returns its synchronisation puts just below zero.
