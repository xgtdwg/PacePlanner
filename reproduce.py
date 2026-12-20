"""Generate the seven paper tables. No simulator, model or network required."""

import argparse
import csv
import json
import re
from pathlib import Path

from evaluation.metrics import ROOT, load, require
from evaluation.tables import build

TITLES = {
    "I": "PGNO versus vanilla on Val14 and the full interPlan sweep",
    "II": "Matched comparison on 235 evaluation scenarios",
    "III": "Later guidance on 235 evaluation scenarios",
    "IV": "Preservation relative to vanilla",
    "V": "Full interPlan sweep over 335 scenarios",
    "VI": "Selection on 100 tuning scenarios",
    "VII": "Random edits and paired progress gains on Val14",
}


def paper_order(number, rows):
    """Put the tidy CSV into printed row order, splitting counts into numerator and denominator."""
    if number == "VI":
        # The paper prints both planners side by side for vanilla and PGNO.
        pairs = []
        for a, b in zip(rows[:7], rows[7:14]):
            require(a[3] == b[3], "Step mismatch")
            pairs.append(([] if a[1] == "Vanilla" else [a[3]]) + a[4:6] + b[4:6])
        return pairs + [r[2:6] for r in rows[14:]]
    start = {"I": 2, "II": 1, "III": 1, "IV": 3, "V": 0, "VII": 2}[number]
    return [re.findall(r"[+-]?\d+(?:\.\d+)?%?|--", " ".join(r[start:])) for r in rows]


def check(tables):
    reference = json.loads((ROOT / "checks/paper.json").read_text(encoding="utf-8"))
    require(reference.keys() == tables.keys(), "Wrong set of tables")
    for n, target in reference.items():
        actual = paper_order(n, tables[n][1:])
        require(len(actual) == len(target), f"Table {n} length changed")
        for i, (a, b) in enumerate(zip(actual, target), 1):
            require(a == b, f"Table {n}, row {i}: computed {a}, manuscript {b}")
        print(f"PASS  Table {n:3}  {len(actual):2} manuscript rows")


def write_tables(folder, tables):
    folder.mkdir(parents=True, exist_ok=True)
    md = [
        "# PacePlanner results",
        "",
        (
            "All score differences use unrounded means. "
            "NR and R denote nonreactive and reactive traffic. "
            "A and P mark the highest aggregate and progress in the full sweep."
        ),
        "",
    ]
    for n, rows in tables.items():
        with (folder / f"table_{n}.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        md.extend([f"## Table {n} - {TITLES[n]}", ""])
        for i, row in enumerate(rows):
            md.append("| " + " | ".join(row) + " |")
            if i == 0:
                md.append("| " + " | ".join(["---"] * len(row)) + " |")
        md.append("")
    (folder / "tables.md").write_bytes("\n".join(md).encode("utf-8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT.parent / "build", help="Output folder")
    cli.add_argument(
        "--no-check", action="store_true", help="Skip comparison with manuscript values"
    )
    args = cli.parse_args()
    groups, val, tune, test = load()
    print(
        f"{sum(map(len, groups.values())):,} drives, {len(groups)} configurations, "
        f"{len(val)} Val14 cases, {len(tune)} tuning and {len(test)} evaluation cases"
    )
    tables = build(groups, val, tune, test)
    if not args.no_check:
        check(tables)
    write_tables(args.out, tables)
    print(f"Wrote seven CSVs and tables.md to {args.out}")


if __name__ == "__main__":
    main()
