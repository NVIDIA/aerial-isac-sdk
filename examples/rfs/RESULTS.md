<!--
SPDX-FileCopyrightText: 2026 Liping Bai
SPDX-License-Identifier: MIT
-->

# Local validation of the 3D tracking extensions

The [reproduction commands](README.md) use the detection pipeline from
[SDK v1.1.0](https://github.com/NVIDIA/aerial-isac-sdk/tree/c8c4f2ceadddccd744165030de7ed379a9ad0db8).
The measurements, benchmark scores and limitations below are from local runs
with Python 3.12 and an NVIDIA GeForce RTX 3080 Ti Laptop GPU.

## Range, azimuth and elevation

Two point targets start at heights of 2 m and 8 m. Their vertical velocities
are +0.40 and −0.42 m/s. One calibrated receiver estimates direction from
complex antenna samples. Tracking uses full path length and the two angles
without a Doppler update or a height prior. Each case uses seed 92, 32 frames
and report score 8.

| Signal source | Detected peaks | PMB matches / target-frames | False reports | Horizontal RMSE | Vertical RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic CSI with additive noise | 64 | 62 / 64 | 0 | 0.177 m | 0.240 m |
| Sionna RT with the SDK link budget | 63 | 61 / 64 | 0 | 0.025 m | 0.017 m |

All seven added estimators had the same match and false-report counts in
these two cases. Both targets need an initialization frame. The ray-traced
case also has one missed target-frame. Its detection records match an
independent invocation of `aerial-isac detect-simulated` on the same inputs.
Removing truth from the tracking inputs leaves the estimates unchanged.

These simple geometries check a moving vertical state. They do not measure
the accuracy of a real array in multipath.

## Measured range and Doppler

The two [NVIDIA Scene B recordings](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq/tree/5f575b892cad598732cf8ef2d75ed31fa6eded8b)
contain no calibrated per-peak angle estimates in the SDK detector output.
The tracker uses the SDK's height prior on these runs. Detection is performed
once per run. Each estimator then reads exactly the same observations.

- **003** contains two walking pedestrians, 13,191 detections, 353 scored
  frames and 532 target-frames. The causal report score is 8.
- **006** contains a car and a pedestrian, 11,224 detections, 302 scored frames
  and 419 target-frames. The causal report score is 10. The clutter map uses
  3,593 detections from the first 65 s of empty-scene run 008.
- **Window** reports with a 3 s delay and scores 12 and 18, respectively.
  The other estimators report with zero lag. All runs follow the
  [SDK comparison settings](../ota/README.md), including offline range offsets.

The SDK's 3 m horizontal assignment cutoff defines a match. False reports
are averaged per scored frame. GOSPA is the mean frame distance in metres
with order 2, cutoff 3 m and α = 2. Lower GOSPA is better.

| Estimator | 003 matched | 003 false/frame | 003 GOSPA | 006 matched | 006 false/frame | 006 GOSPA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNN/EKF | 72.2% | 0.300 | 2.005 | 67.1% | 0.669 | 2.511 |
| GNN-PMB | 71.4% | 0.266 | 1.933 | 64.0% | 0.712 | 2.658 |
| PMB | 79.7% | 0.235 | 1.775 | 63.0% | 0.725 | 2.605 |
| PMBM | 72.2% | 0.241 | 1.881 | 63.2% | 0.709 | 2.626 |
| GM-PHD | 72.4% | 0.170 | 1.811 | 58.5% | 0.593 | 2.473 |
| GM-CPHD | 66.4% | 0.164 | 1.829 | 63.5% | 0.672 | 2.556 |
| PDA | 72.9% | 0.258 | 1.938 | 40.1% | 0.914 | 2.934 |
| JPDA | 78.6% | 0.272 | 1.865 | 70.2% | 0.679 | 2.459 |
| Window (3 s) | 87.8% | 0.224 | 1.614 | 99.5% | 0.722 | 2.210 |

On 003, PMB matched 40 more target-frames than GNN/EKF and produced 23
fewer false reports. On 006, PMB matched 17 fewer target-frames and
produced 17 more false reports. The classical JPDA comparison had the
highest zero-lag coverage on 006. The stock window tracker had the best
coverage in both recordings with its three-second lag.

On the SDK's two-person parking-lot simulation, GNN/EKF matched 249 of 254
target-frames, PMB matched 247 and the window estimator matched 250.
All three produced zero false reports.

## Checks and limitations

- An isolated copy of the SDK release gave the same GNN/EKF and window
  track IDs, observations, scores, states and covariances on both measured
  recordings. On run 006, the window file repeats observation key
  `(link 1, snapshot 180, index 0)` in tracks 308 and 1. This also happens
  in the original release. Its saved scores are included above. The
  SDK's strict association replay rejects that window file.
- The seven new estimators passed the exclusive-key check in all five
  experiments. Covariances were finite, symmetric and positive semidefinite
  within numerical tolerance. The saved states reproduced the reported
  coverage and false counts.
- Small association and cardinality problems are tested against exhaustive
  enumeration. Another 500 randomized local checks compared the numerical
  routines with [RFS Filters at d338512](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b),
  adding the transmitter leg to that project's single-receiver range model.
  The ranked assignments agreed exactly. Maximum absolute differences in the
  measurement Jacobian, matched moments and PMB marginals were below 1e-12.
- Only two labeled recordings were evaluated. This is a feasibility study.
  The results support keeping the estimators selectable and retaining the
  SDK default.
