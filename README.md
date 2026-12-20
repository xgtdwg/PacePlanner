# PacePlanner

Reproduce Tables I–VII of *PacePlanner: Progress-guided noise optimization for diffusion-based and flow-matching autonomous vehicle trajectory planners* from the recorded closed-loop drives.

[View all seven tables](RESULTS.md) · [Inspect the data and protocol](PROTOCOL.md) · [Read the planner implementation](planners/README.md)

## Reproduce the tables

Use Python 3.12 in a fresh environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The only analysis dependency is NumPy. After installation the analysis runs offline on CPU. No simulator, model downloads, dataset access or API credentials are needed for the tables.

The script verifies the data checksums, reconstructs every drive's aggregate from its component scores, checks the complete experiment grid and derives the tuning split from driving logs. It recomputes all seven tables and compares them with the [numeric rows extracted from the manuscript](checks/paper.json). A mismatch stops the command with the table and row number. A successful run prints seven PASS lines and writes seven CSV files and a Markdown preview in `build/`.

To generate results without reading the paper reference, run `python reproduce.py --no-check --out independent`. The data and split checks still run. To run the analysis tests, use `python -m unittest discover -s tests -v`.

## What each table uses

| Table | Question | Cases |
| --- | --- | --- |
| I | How does PGNO compare with vanilla? | Val14 and the full 335-scenario interPlan sweep |
| II | How does PGNO compare with matched guidance in score and time? | 235 evaluation scenarios, settings chosen on 100 |
| III | What happens at the later guidance step? | Same 235, same strengths |
| IV | How often does PGNO preserve the vanilla scores? | 2,030 drives gaining at least one point and all 4,942 paired drives |
| V | How does step size affect progress and aggregate? | All 335 interPlan scenarios |
| VI | Which settings maximize mean aggregate? | 100 tuning scenarios, six candidates per method and planner |
| VII | Does the gradient direction matter? | Val14, two planners and two traffic modes, with a paired log bootstrap |

The repository contains **23,131 drive records** from 41 planner, benchmark, traffic and setting combinations. The 100 tuning and 235 evaluation scenarios are completely disjoint by scenario ID, base scene and driving log. Tables I and V describe the full sweep. Their maxima do not determine the settings used for the matched evaluation.

## Scope

The table pipeline starts from per-drive metric and timing records. It reproduces the reported numbers without rerunning the original 4,803,930 replans. The optional [planner code](planners/) contains PGNO, matched guidance, the random-edit control and the two planner integrations. A new simulation campaign requires upstream planners, licensed nuPlan data, maps, checkpoints, and a simulator environment. The original distributed worker infrastructure and raw sensor data are outside this release.
