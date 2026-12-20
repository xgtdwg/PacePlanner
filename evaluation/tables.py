"""Reconstruct all seven tables from individual drives, before display rounding."""

from collections import defaultdict
from statistics import mean
from typing import NamedTuple

import numpy as np

from .metrics import EXTRA, GUIDES, PLANNERS, STEPS, Run, require


class Summary(NamedTuple):
    aggregate: float
    progress: float
    ms: float
    nc: float
    ttc: float
    comfort: float


def summarize(group, ids):
    rows = [group[i] for i in ids]

    def points(field):
        return 100 * mean(getattr(r, field) for r in rows)

    return Summary(
        points("aggregate"),
        points("progress"),
        1000 * sum(r.seconds for r in rows) / sum(r.calls for r in rows),
        points("nc"),
        points("ttc"),
        points("comfort"),
    )


def select(groups, tune):
    """Only use the six eligible PGNO steps and six guidance pairs per planner."""
    choices = {}
    grid = {}
    for key, group in groups.items():
        if key.dataset == "interplan" and (key.method != "pgno" or key.strength in STEPS):
            grid[key] = summarize(group, tune)
    for pl in PLANNERS:
        for method in ("pgno", "guidance"):
            candidates = [k for k in grid if k.planner == pl and k.method == method]
            require(len(candidates) == 6, f"Expected six candidates for {pl} {method}")
            choices[pl, method] = max(candidates, key=lambda k: grid[k].aggregate)
    return choices, grid


def preservation(base, edited, ids, threshold):
    counts = [0, 0, 0]
    for i in ids:
        a, b = base[i], edited[i]
        if threshold is not None and b.progress - a.progress < threshold:
            continue
        both = b.nc >= a.nc and b.ttc >= a.ttc
        counts[0] += 1
        counts[1] += int(both)
        counts[2] += int(both and b.comfort >= a.comfort)
    return counts


def log_interval(val, gains):
    """Paired log bootstrap. Each sampled log contributes all its cases."""
    by_log = defaultdict(list)
    for token, gain in gains.items():
        by_log[val[token]["log_name"]].append(gain)
    logs = sorted(by_log)
    sizes = np.array([len(by_log[l]) for l in logs])
    sums = np.array([sum(by_log[l]) for l in logs])
    draws = np.random.default_rng(17).integers(0, len(logs), size=(10000, len(logs)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return np.percentile(boot, [2.5, 97.5], method="linear")


def fmt(x):
    return f"{x:.2f}"


def delta(x):
    return f"{x:+.2f}" if abs(x) > 1e-10 else "0.00"


def pct(x, ref):
    return delta(100 * (x / ref - 1)) + "%"


def eta(x):
    return "0.025" if x == 0.025 else fmt(x)


def vanilla(pl):
    return Run("interplan", pl, "R", "vanilla")


def val_runs(pl, mode):
    return [
        Run("val14", pl, mode, m, 0.1 if m != "vanilla" else 0)
        for m in ("vanilla", "pgno", "random")
    ]


def table_i(groups, val, full):
    table = [
        [
            "Planner",
            "Benchmark",
            "Step",
            "Vanilla aggregate",
            "PGNO aggregate",
            "Delta aggregate",
            "Vanilla progress",
            "PGNO progress",
            "Delta progress",
        ]
    ]
    for pl, name in PLANNERS.items():

        def append(label, step, v, p, name=name):
            table.append(
                [
                    name,
                    label,
                    eta(step),
                    fmt(v.aggregate),
                    fmt(p.aggregate),
                    delta(p.aggregate - v.aggregate),
                    fmt(v.progress),
                    fmt(p.progress),
                    delta(p.progress - v.progress),
                ]
            )

        for mode in ("NR", "R"):
            v, p, _ = val_runs(pl, mode)
            append(
                "Val14 " + mode, p.strength, summarize(groups[v], val), summarize(groups[p], val)
            )
        eligible = [k for k in full if k.planner == pl and k.method == "pgno"]
        for label, metric in [("A", "aggregate"), ("P", "progress")]:
            best = max(eligible, key=lambda k: getattr(full[k], metric))
            append(f"interPlan ({label})", best.strength, full[vanilla(pl)], full[best])
    return table


def matched(groups, chosen, test):
    ii = [
        [
            "Planner",
            "Method",
            "Aggregate",
            "Progress",
            "ms/replan or relative change",
            "Time vs. vanilla",
        ]
    ]
    iii = [["Planner", "Method", "NC", "TTC", "Comfort"]]
    for pl, name in PLANNERS.items():
        pg, guide = chosen[pl, "pgno"], chosen[pl, "guidance"]
        later = guide._replace(index=max(GUIDES[pl][0]))
        v, p, g, h = [summarize(groups[k], test) for k in (vanilla(pl), pg, guide, later)]
        kind = "Gradient" if pl == "fd" else "Classifier"

        def method(k, kind=kind):
            return f"{kind} guidance ({k.index},{k.strength:g})"

        pg_label = "PGNO " + eta(pg.strength)
        for label, row in [("Vanilla", v), (method(guide), g), (pg_label, p)]:
            ii.append(
                [
                    name,
                    label,
                    fmt(row.aggregate),
                    fmt(row.progress),
                    f"{row.ms:.1f}",
                    "--" if row is v else pct(row.ms, v.ms),
                ]
            )
        ii.append(
            [
                name,
                "PGNO - guidance",
                delta(p.aggregate - g.aggregate),
                delta(p.progress - g.progress),
                pct(p.ms, g.ms),
                "--",
            ]
        )
        for label, row in [(method(later), h), (pg_label, p)]:
            iii.append([name, label, *map(fmt, row[3:])])
        iii.append([name, "PGNO - guidance", *[delta(a - b) for a, b in zip(p[3:], h[3:])]])
    return ii, iii


def table_iv(groups, val, chosen, test):
    table = [
        [
            "Cohort",
            "Planner",
            "Benchmark",
            "NC and TTC",
            "Both %",
            "NC, TTC and comfort",
            "All three %",
        ]
    ]
    for cohort, minimum in [("Gain >= 1 point", 0.01), ("All paired drives", None)]:

        def append(name, benchmark, n, both, three, cohort=cohort):
            table.append(
                [
                    cohort,
                    name,
                    benchmark,
                    f"{both}/{n}",
                    f"{100 * both / n:.1f}%",
                    f"{three}/{n}",
                    f"{100 * three / n:.1f}%",
                ]
            )

        totals = []
        for pl, name in PLANNERS.items():
            for mode in ("NR", "R", "interPlan"):
                if mode == "interPlan":
                    v, p, ids, label = vanilla(pl), chosen[pl, "pgno"], test, mode
                else:
                    v, p, _ = val_runs(pl, mode)
                    ids, label = val, "Val14 " + mode
                result = preservation(groups[v], groups[p], ids, minimum)
                append(name, label, *result)
                totals.append(result)
        append("Combined", "All", *map(sum, zip(*totals)))
    return table


def sweep(scores, steps):
    table = [
        [
            "Step",
            "FlowDrive progress",
            "FlowDrive aggregate",
            "Diffusion Planner progress",
            "Diffusion Planner aggregate",
        ]
    ]
    for step in (0, *steps):
        row = ["Vanilla" if not step else eta(step)]
        for pl in PLANNERS:
            key = Run("interplan", pl, "R", "pgno", step) if step else vanilla(pl)
            summary = scores.get(key)
            row += [fmt(summary.progress), fmt(summary.aggregate)] if summary else ["--", "--"]
        table.append(row)
    return table


def table_vi(grid, chosen):
    table = [
        ["Planner", "Method", "Index", "Step or strength", "Progress", "Aggregate", "Selected"]
    ]
    for method in ("pgno", "guidance"):
        for pl, name in PLANNERS.items():
            keys = sorted(
                (k for k in grid if k.planner == pl and k.method == method),
                key=lambda k: (k.index, k.strength),
            )
            if method == "pgno":
                keys.insert(0, vanilla(pl))
            for k in keys:
                row = grid[k]
                table.append(
                    [
                        name,
                        {"pgno": "PGNO", "guidance": "Guidance", "vanilla": "Vanilla"}[k.method],
                        "--" if k.index < 0 else str(k.index),
                        "--"
                        if not k.strength
                        else eta(k.strength)
                        if k.method == "pgno"
                        else f"{k.strength:g}",
                        fmt(row.progress),
                        fmt(row.aggregate),
                        "--" if not k.strength else "yes" if k == chosen[pl, method] else "no",
                    ]
                )
    return table


def table_vii(groups, val):
    table = [["Planner", "Mode", "Vanilla", "Random", "PGNO", "Gain", "95% low", "95% high"]]
    pooled = defaultdict(list)

    def append(name, mode, triples):
        gains = {i: 100 * (p - v) for i, (v, r, p) in triples.items()}
        means = [100 * mean(col) for col in zip(*triples.values())]
        table.append(
            [
                name,
                mode,
                *map(fmt, means),
                fmt(mean(gains.values())),
                *map(fmt, log_interval(val, gains)),
            ]
        )

    for pl, name in PLANNERS.items():
        for mode in ("NR", "R"):
            v, p, r = val_runs(pl, mode)
            triples = {i: tuple(groups[k][i].progress for k in (v, r, p)) for i in val}
            append(name, mode, triples)
            for i, triple in triples.items():
                pooled[i].append(triple)
    append("Mean", "", {i: tuple(map(mean, zip(*rows))) for i, rows in pooled.items()})
    return table


def build(groups, val, tune, test):
    chosen, grid = select(groups, tune)
    full = {
        k: summarize(rows, sorted(rows))
        for k, rows in groups.items()
        if k.dataset == "interplan" and k.method != "guidance"
    }
    ii, iii = matched(groups, chosen, test)
    return {
        "I": table_i(groups, val, full),
        "II": ii,
        "III": iii,
        "IV": table_iv(groups, val, chosen, test),
        "V": sweep(full, STEPS + EXTRA),
        "VI": table_vi(grid, chosen),
        "VII": table_vii(groups, val),
    }
