# PacePlanner results

All score differences use unrounded means. NR and R denote nonreactive and reactive traffic. A and P mark the highest aggregate and progress in the full sweep.

## Table I - PGNO versus vanilla on Val14 and the full interPlan sweep

| Planner | Benchmark | Step | Vanilla aggregate | PGNO aggregate | Delta aggregate | Vanilla progress | PGNO progress | Delta progress |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FlowDrive | Val14 NR | 0.10 | 91.21 | 90.97 | -0.24 | 95.69 | 98.43 | +2.74 |
| FlowDrive | Val14 R | 0.10 | 85.37 | 87.90 | +2.53 | 87.26 | 92.94 | +5.69 |
| FlowDrive | interPlan (A) | 0.20 | 62.46 | 65.66 | +3.20 | 52.35 | 62.52 | +10.17 |
| FlowDrive | interPlan (P) | 0.25 | 62.46 | 63.93 | +1.48 | 52.35 | 63.34 | +10.99 |
| Diffusion Planner | Val14 NR | 0.10 | 89.63 | 89.75 | +0.12 | 93.90 | 94.99 | +1.09 |
| Diffusion Planner | Val14 R | 0.10 | 82.87 | 83.51 | +0.64 | 85.37 | 87.20 | +1.83 |
| Diffusion Planner | interPlan (A) | 0.35 | 52.64 | 56.23 | +3.59 | 54.34 | 57.79 | +3.45 |
| Diffusion Planner | interPlan (P) | 0.40 | 52.64 | 55.25 | +2.61 | 54.34 | 58.02 | +3.69 |

## Table II - Matched comparison on 235 evaluation scenarios

| Planner | Method | Aggregate | Progress | ms/replan or relative change | Time vs. vanilla |
| --- | --- | --- | --- | --- | --- |
| FlowDrive | Vanilla | 67.59 | 52.69 | 366.3 | -- |
| FlowDrive | Gradient guidance (4,0.4) | 68.07 | 54.76 | 495.9 | +35.37% |
| FlowDrive | PGNO 0.10 | 69.45 | 60.48 | 445.2 | +21.53% |
| FlowDrive | PGNO - guidance | +1.38 | +5.72 | -10.22% | -- |
| Diffusion Planner | Vanilla | 57.94 | 54.83 | 288.7 | -- |
| Diffusion Planner | Classifier guidance (0,0.0125) | 58.40 | 54.53 | 476.7 | +65.10% |
| Diffusion Planner | PGNO 0.25 | 61.52 | 58.17 | 310.0 | +7.38% |
| Diffusion Planner | PGNO - guidance | +3.12 | +3.63 | -34.96% | -- |

## Table III - Later guidance on 235 evaluation scenarios

| Planner | Method | NC | TTC | Comfort |
| --- | --- | --- | --- | --- |
| FlowDrive | Gradient guidance (4,0.4) | 93.19 | 92.77 | 59.15 |
| FlowDrive | PGNO 0.10 | 93.19 | 92.77 | 62.13 |
| FlowDrive | PGNO - guidance | 0.00 | 0.00 | +2.98 |
| Diffusion Planner | Classifier guidance (2,0.0125) | 86.38 | 85.53 | 56.17 |
| Diffusion Planner | PGNO 0.25 | 88.72 | 87.23 | 54.04 |
| Diffusion Planner | PGNO - guidance | +2.34 | +1.70 | -2.13 |

## Table IV - Preservation relative to vanilla

| Cohort | Planner | Benchmark | NC and TTC | Both % | NC, TTC and comfort | All three % |
| --- | --- | --- | --- | --- | --- | --- |
| Gain >= 1 point | FlowDrive | Val14 NR | 425/429 | 99.1% | 413/429 | 96.3% |
| Gain >= 1 point | FlowDrive | Val14 R | 504/520 | 96.9% | 484/520 | 93.1% |
| Gain >= 1 point | FlowDrive | interPlan | 166/166 | 100.0% | 161/166 | 97.0% |
| Gain >= 1 point | Diffusion Planner | Val14 NR | 371/372 | 99.7% | 367/372 | 98.7% |
| Gain >= 1 point | Diffusion Planner | Val14 R | 401/406 | 98.8% | 398/406 | 98.0% |
| Gain >= 1 point | Diffusion Planner | interPlan | 136/137 | 99.3% | 130/137 | 94.9% |
| Gain >= 1 point | Combined | All | 2003/2030 | 98.7% | 1953/2030 | 96.2% |
| All paired drives | FlowDrive | Val14 NR | 1095/1118 | 97.9% | 1077/1118 | 96.3% |
| All paired drives | FlowDrive | Val14 R | 1090/1118 | 97.5% | 1043/1118 | 93.3% |
| All paired drives | FlowDrive | interPlan | 235/235 | 100.0% | 228/235 | 97.0% |
| All paired drives | Diffusion Planner | Val14 NR | 1109/1118 | 99.2% | 1104/1118 | 98.7% |
| All paired drives | Diffusion Planner | Val14 R | 1107/1118 | 99.0% | 1097/1118 | 98.1% |
| All paired drives | Diffusion Planner | interPlan | 234/235 | 99.6% | 223/235 | 94.9% |
| All paired drives | Combined | All | 4870/4942 | 98.5% | 4772/4942 | 96.6% |

## Table V - Full interPlan sweep over 335 scenarios

| Step | FlowDrive progress | FlowDrive aggregate | Diffusion Planner progress | Diffusion Planner aggregate |
| --- | --- | --- | --- | --- |
| Vanilla | 52.35 | 62.46 | 54.34 | 52.64 |
| 0.025 | 54.46 | 63.11 | 54.69 | 52.77 |
| 0.05 | 56.13 | 63.83 | 54.96 | 52.95 |
| 0.10 | 58.60 | 64.79 | 55.70 | 53.00 |
| 0.15 | 60.93 | 65.59 | 56.41 | 54.44 |
| 0.20 | 62.52 | 65.66 | 56.74 | 55.24 |
| 0.25 | 63.34 | 63.93 | 57.09 | 55.45 |
| 0.30 | -- | -- | 57.42 | 56.10 |
| 0.35 | -- | -- | 57.79 | 56.23 |
| 0.40 | -- | -- | 58.02 | 55.25 |

## Table VI - Selection on 100 tuning scenarios

| Planner | Method | Index | Step or strength | Progress | Aggregate | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| FlowDrive | Vanilla | -- | -- | 51.54 | 50.39 | -- |
| FlowDrive | PGNO | -- | 0.025 | 52.50 | 50.28 | no |
| FlowDrive | PGNO | -- | 0.05 | 53.05 | 50.50 | no |
| FlowDrive | PGNO | -- | 0.10 | 54.17 | 53.86 | yes |
| FlowDrive | PGNO | -- | 0.15 | 55.14 | 53.49 | no |
| FlowDrive | PGNO | -- | 0.20 | 56.36 | 52.87 | no |
| FlowDrive | PGNO | -- | 0.25 | 56.72 | 53.71 | no |
| Diffusion Planner | Vanilla | -- | -- | 53.18 | 40.17 | -- |
| Diffusion Planner | PGNO | -- | 0.025 | 53.33 | 40.05 | no |
| Diffusion Planner | PGNO | -- | 0.05 | 53.43 | 37.93 | no |
| Diffusion Planner | PGNO | -- | 0.10 | 53.54 | 37.81 | no |
| Diffusion Planner | PGNO | -- | 0.15 | 54.36 | 38.93 | no |
| Diffusion Planner | PGNO | -- | 0.20 | 54.49 | 40.33 | no |
| Diffusion Planner | PGNO | -- | 0.25 | 54.55 | 41.21 | yes |
| FlowDrive | Guidance | 3 | 0.4 | 52.15 | 48.31 | no |
| FlowDrive | Guidance | 3 | 0.8 | 52.64 | 48.57 | no |
| FlowDrive | Guidance | 3 | 1.6 | 52.79 | 50.27 | no |
| FlowDrive | Guidance | 4 | 0.4 | 52.22 | 50.56 | yes |
| FlowDrive | Guidance | 4 | 0.8 | 52.63 | 50.50 | no |
| FlowDrive | Guidance | 4 | 1.6 | 51.10 | 44.12 | no |
| Diffusion Planner | Guidance | 0 | 0.003125 | 53.17 | 40.02 | no |
| Diffusion Planner | Guidance | 0 | 0.00625 | 53.19 | 41.18 | no |
| Diffusion Planner | Guidance | 0 | 0.0125 | 53.18 | 43.37 | yes |
| Diffusion Planner | Guidance | 2 | 0.003125 | 53.32 | 40.20 | no |
| Diffusion Planner | Guidance | 2 | 0.00625 | 53.41 | 40.42 | no |
| Diffusion Planner | Guidance | 2 | 0.0125 | 53.50 | 38.10 | no |

## Table VII - Random edits and paired progress gains on Val14

| Planner | Mode | Vanilla | Random | PGNO | Gain | 95% low | 95% high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FlowDrive | NR | 95.69 | 95.79 | 98.43 | 2.74 | 2.36 | 3.12 |
| FlowDrive | R | 87.26 | 87.45 | 92.94 | 5.69 | 5.04 | 6.38 |
| Diffusion Planner | NR | 93.90 | 93.87 | 94.99 | 1.09 | 0.90 | 1.30 |
| Diffusion Planner | R | 85.37 | 85.49 | 87.20 | 1.83 | 1.52 | 2.17 |
| Mean |  | 90.56 | 90.65 | 93.39 | 2.84 | 2.56 | 3.13 |
