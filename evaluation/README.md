# Closed-loop evaluation

[All seven tables](RESULTS.md) · [Run configurations](data/runs.csv) · [interPlan split](data/interplan.csv) · [Val14 cases](data/val14.csv)

Run `python reproduce.py` from the repository root to regenerate the tables from 23,131 drive records. The data pipeline uses NumPy and runs offline. The [planner implementation](../pace_planner/) has separate dependencies.

| Tables | Scope |
| --- | --- |
| I and V | Vanilla comparison and full 335-scenario step-size sweep, with Val14 also reported in Table I |
| II and III | Matched and later-step guidance on 235 evaluation scenarios |
| IV | Score preservation on drives gaining at least one point and on all paired drives |
| VI | Setting selection on 100 tuning scenarios |
| VII | Random edits and paired log bootstrap on Val14 |

## Trace one result

1. Find a configuration in [runs.csv](data/runs.csv). The two interPlan batches for a setting together cover all 335 scenarios.
2. Join its shard IDs to [drives.csv](data/drives.csv). Join tokens to [interplan.csv](data/interplan.csv) or [val14.csv](data/val14.csv) within that benchmark. Preserve tokens as strings.
3. For Table VI, keep only tuning tokens. Rank the six eligible settings for each planner and method using the arithmetic mean of the unrounded aggregate scores.
4. For Table II, keep the winning settings and vanilla, then compute the means on evaluation tokens only. Multiply mean scores by 100. Subtract before rounding.

For example, FlowDrive selects PGNO 0.10 and gradient guidance at index 4 with strength 0.4. Their evaluation progress scores round to 60.48 and 54.76. The difference computed before rounding is +5.72 points.

## Data dictionary

| File | Contents |
| --- | --- |
| `data/runs.csv` | 102 experimental batches. Each row gives the planner, traffic mode, method, strength or PGNO step, zero-based guidance index where applicable, drive count, worker count and hashes of the original score receipt and run package. Shard IDs are release-local identifiers. |
| `data/drives.csv` | One row per shard and token. Fields include the number of replans, cumulative planner time in seconds, recorded aggregate and the component scores on a 0–1 scale. Blank metric cells are inapplicable. |
| `data/interplan.csv` | 335 modified scenario tokens, their source scenes, logs, scenario types and split assignments. |
| `data/val14.csv` | 1,118 scenario tokens from 328 logs spanning 14 scenario types. The same tokens recur across both planners and traffic modes. |
| `data/SHA256SUMS` | Checksums of the four exported CSVs. The two hashes in each run row identify original artifacts retained separately. |
| `checks/paper.json` | Displayed numbers and missing-value markers parsed from the seven manuscript tables. Each count fraction becomes two integers. Table II associates the guidance setting in each planner heading with its guidance row. |

The export retains only the scalar results, timings and scenario metadata needed for this analysis. Original metric extraction used official per-scenario scores. Each run passed its completion and scenario membership checks. The export checks the log name, scenario token and type against membership, verifies that comfort repair was disabled for each edited method, and checks the PGNO step or guidance strength and index against the run code. No failed drives or missing cells were imputed. The 13,416 Val14 and 9,715 interPlan observations have complete paired coverage within each comparison.

## Splits and selection

The recorded execution batches predate the analysis split. Never infer tuning membership from shard numbers, sizes or row order. The split function enumerates whole-log subsets totaling exactly 100 cases. Of the two possible subsets it chooses the lexicographically first sorted tuple of log names, using no performance values. The tuning set spans four base scenes in three logs. The evaluation set spans ten other scenes in five other logs. The sets have no overlapping tokens, scenes or logs. No evaluation scores enter the matched ranking. The descriptive sweeps use all 335 cases.

| Method | FlowDrive | Diffusion Planner |
| --- | --- | --- |
| Eligible PGNO steps | 0.025, 0.05, 0.10, 0.15, 0.20, 0.25 | Same six |
| Extra PGNO steps for Tables I and V | None | 0.30, 0.35, 0.40 |
| Matched guidance | Indices 3 and 4 crossed with 0.4, 0.8, 1.6 | Indices 0 and 2 crossed with 0.003125, 0.00625, 0.0125 |
| Later guidance in Table III | Index 4 | Index 2 |
| Val14 PGNO and random edit | 0.10 | 0.10 |

Table VI's CSV uses one row per setting, including a selection flag. The check restores the paper's side-by-side layout. The extended Diffusion Planner sweep is excluded from selection. Table IV uses the selected PGNO steps on interPlan and 0.10 on Val14.

## Scoring and timing

The [loader](metrics.py) recomputes each drive's score by multiplying its metric gates by a weighted mean. Val14 uses progress and TTC with weight 5 each, speed compliance with weight 4 and comfort with weight 2. The gates are no at-fault collisions (NC), drivable area compliance, making progress and driving direction compliance.

interPlan adds lane changes to goal with weight 4. Construction and parked or crashed vehicle scenarios replace the direction gate with their scenario-specific gate and include direction in the mean with weight 1. Jaywalking adds a pedestrian gate and retains the direction gate. Every reconstructed aggregate must agree with its recorded value to within 1e-12.

[Table calculations](tables.py) use equal drive weights for mean scores. Table II divides total planner seconds by total replan calls and multiplies by 1,000. It uses actual calls because some drives end early. Time changes are 100 times the ratio of unrounded times minus 100. All timing measurements reflect 32 workers sharing a single RTX 4090. They are workload dependent.

## Preservation and uncertainty

Table IV counts a drive if every metric in the indicated group matched or exceeded vanilla. Ties count, including ties below a passing score. These are preservation rates. The first panel requires a raw progress increase of at least 0.01, equivalent to one displayed point. The second includes the first panel and all remaining paired drives. Combined rates divide the summed counts by the summed denominators. The 4,942 comparisons are 1,118 × 2 planners × 2 Val14 traffic modes plus 235 × 2 interPlan planners.

Table VII pairs by token within each planner and traffic mode. The bootstrap samples 328 whole logs with replacement 10,000 times using NumPy's default generator with seed 17 and sorted log names. Each draw preserves the number of drives in each sampled log. The interval endpoints are the 2.5th and 97.5th percentiles with linear interpolation. The mean row first averages each token across both planners and modes, then resamples the same logs. This keeps repeated observations together.
