<div align="center">

# PacePlanner

### Progress-Guided Noise Optimization for Diffusion and Flow-Matching Autonomous Vehicle Trajectory Planners

[**Implementation**](pace_planner/) · [**PGNO demo**](#pgno-demo) · [**All seven tables**](evaluation/RESULTS.md) · [**Getting started**](#getting-started)

</div>

PacePlanner improves route progress at inference time by adjusting the initial noise of a pretrained planner. It works with **FlowDrive** and **Diffusion Planner** without retraining either model.

<p align="center">
  <img src="assets/pgno.png" width="100%" alt="PacePlanner generates an original trajectory, differentiates its score with respect to the initial noise, decodes a second candidate and selects a plan.">
</p>

## Contents

- [Method](#method)
- [Closed-loop performance](#closed-loop-performance)
- [Qualitative results](#qualitative-results)
- [Getting started](#getting-started)
  - [PGNO demo](#pgno-demo)
  - [Reproduce Tables I–VII](#reproduce-the-tables)
  - [Planner integration](#planner-integration)
- [Acknowledgments](#acknowledgments)

## Method

[Progress-Guided Noise Optimization (PGNO)](pace_planner/pgno.py) runs once per replan.

1. **Generate the original plan.** The frozen planner decodes an initial noise sample given the current scene.
2. **Update the noise.** Backpropagate a two-second objective through the planner. The objective rewards route progress and penalizes route departure, short time to collision and insufficient braking distance. Normalize the gradient by its root mean square and take one step of size $\eta$.
3. **Select a trajectory.** Decode the updated noise through the same planner. Compare both candidates using the modified PDM scorer, keeping the original available as a fallback.

| Implementation | Source |
| --- | --- |
| PGNO, intermediate guidance and random edits | [pgno.py](pace_planner/pgno.py) |
| Route reward and safety penalties | [objective.py](pace_planner/objective.py) |
| Candidate selection | [selection.py](pace_planner/selection.py) |
| FlowDrive and gradient guidance | [flowdrive.py](pace_planner/flowdrive.py) |
| Diffusion Planner and classifier guidance | [diffusion.py](pace_planner/diffusion.py) · [CUDA sampler](pace_planner/diffusion_cuda.py) |
| nuPlan integration | [nuplan_adapter.py](pace_planner/nuplan_adapter.py) |

## Closed-loop performance

### nuPlan Val14

Each traffic mode covers 1,118 scenarios. PGNO uses $\eta = 0.10$ for both planners. Scores range from 0 to 100. Changes use unrounded means.

| Planner | Traffic | Vanilla progress | PGNO progress | Progress gain | Aggregate change |
| --- | --- | ---: | ---: | ---: | ---: |
| FlowDrive | Nonreactive | 95.69 | **98.43** | +2.74 | −0.24 |
| FlowDrive | Reactive | 87.26 | **92.94** | +5.69 | +2.53 |
| Diffusion Planner | Nonreactive | 93.90 | **94.99** | +1.09 | +0.12 |
| Diffusion Planner | Reactive | 85.37 | **87.20** | +1.83 | +0.64 |

### interPlan

For each planner and method, we selected the setting with the highest mean aggregate score on **100 tuning scenarios**. The **235 evaluation scenarios** below share no scenario IDs, base scenes or driving logs with the tuning set.

| Planner | Method | Progress ↑ | Aggregate ↑ | ms/replan ↓ |
| --- | --- | ---: | ---: | ---: |
| FlowDrive | Vanilla | 52.69 | 67.59 | **366.3** |
| FlowDrive | Gradient guidance | 54.76 | 68.07 | 495.9 |
| FlowDrive | **PGNO** ($\eta = 0.10$) | **60.48** | **69.45** | 445.2 |
| Diffusion Planner | Vanilla | 54.83 | 57.94 | **288.7** |
| Diffusion Planner | Classifier guidance | 54.53 | 58.40 | 476.7 |
| Diffusion Planner | **PGNO** ($\eta = 0.25$) | **58.17** | **61.52** | 310.0 |

Timing reflects 32 workers sharing one RTX 4090. [Tables I–VII](evaluation/RESULTS.md) include the full step-size sweep, safety and comfort scores, and the random-edit ablation. The [evaluation protocol](evaluation/) explains which scenarios contribute to each result.

## Qualitative results

### Passing a parked vehicle

<p align="center">
  <img src="assets/parked_vehicle.png" width="100%" alt="Three rows compare Diffusion Planner, standalone classifier guidance and PacePlanner approaching a parked vehicle. The PacePlanner trajectory passes the obstacle.">
</p>

In this reactive interPlan **tuning** scenario, the original Diffusion Planner nearly stops. Standalone classifier guidance at strength 0.00625 leads to an at-fault collision. With $\eta = 0.15$, PacePlanner passes the parked vehicle and scores 99.13 on route progress while passing both collision checks. This example uses different settings from the matched evaluation above.

## Getting started

```bash
git clone https://github.com/xgtdwg/PacePlanner.git
cd PacePlanner
```

### PGNO demo

In a Python environment with PyTorch, install the planner package and run one update on CPU.

```bash
python -m pip install -e .
python demo.py --step 0.10
```

The [demo](demo.py) uses the PGNO objective and noise update with a small synthetic decoder on a straight road. It prints the original and updated candidates’ two-second progress in meters. Try `--step 0` to verify that the candidates coincide. The demo needs no checkpoints or driving data.

### Reproduce the tables

For the seven paper tables, use Python 3.12 and NumPy alone. Run these commands from the repository root in a fresh environment.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The script checks the [recorded metrics](evaluation/data/), recomputes the aggregates and split, and compares all 70 rows with the manuscript. It writes seven CSV files and `build/tables.md`. No GPU, model weights or simulator are needed.

<details>
<summary>Independent reproduction and tests</summary>

```bash
python reproduce.py --no-check --out independent
python -m unittest discover -s tests -v
```

The first command skips the manuscript reference while retaining the data and split checks. The second runs the analysis tests. See [planner tests](pace_planner/README.md#optional-checks) for the separate kernel and solver checks.

</details>

### Planner integration

For new closed-loop experiments, start with the upstream [FlowDrive](https://github.com/einsteinguang/flow_drive_planner) or [Diffusion Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner) environment. The [integration guide](pace_planner/README.md) lists the tested revisions, checkpoints, map and dataset requirements, and PDM dependencies.

For example, after initializing Diffusion Planner for a scenario, create the callable once and invoke it with each new planner input.

```python
from pace_planner.nuplan_adapter import attach

compute = attach(planner, scenario, family="dp", method="pgno", strength=0.25)
trajectory = compute(current_input)
```

This repository provides per-replan integrations for an existing simulation environment. The distributed simulation launcher, raw datasets and pretrained checkpoints are separate.

## Acknowledgments

We thank the authors of [FlowDrive](https://github.com/einsteinguang/flow_drive_planner), [Diffusion Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner), [nuPlan](https://github.com/motional/nuplan-devkit), [tuPlan Garage](https://github.com/autonomousvision/tuplan_garage) and [interPlan](https://github.com/mh0797/interPlan) for their open-source work.
