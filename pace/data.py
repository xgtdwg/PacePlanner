"""Read the scalar export. Reject incomplete grids, bad pairings and split leakage."""

import csv
import hashlib
import itertools
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLANNERS = {"fd": "FlowDrive", "dp": "Diffusion Planner"}
STEPS = (0.025, 0.05, 0.10, 0.15, 0.20, 0.25)
EXTRA = (0.30, 0.35, 0.40)
GUIDES = {"fd": ((3, 4), (0.4, 0.8, 1.6)), "dp": ((0, 2), (0.003125, 0.00625, 0.0125))}
P = "ego_progress_along_expert_route"
NC = "no_ego_at_fault_collisions"
TTC = "time_to_collision_within_bound"
CF = "ego_is_comfortable"
DIRECTION = "driving_direction_compliance"
WEIGHTS = {P: 5, TTC: 5, "speed_limit_compliance": 4, CF: 2}
SPECIAL = {
    "approaching_construction_zone": "ego_sorts_construction_zone",
    "overtake_parked_vehicle": "ego_sorts_stopped_vehicle",
    "avoid_crashed_cars": "ego_sorts_stopped_vehicle",
    "nudge_around_parked_vehicle": "ego_sorts_stopped_vehicle",
    "jaywalking_pedestrian": "ego_sorts_jaywalking_pedestrian",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Run(NamedTuple):
    dataset: str
    planner: str
    mode: str
    method: str
    strength: float = 0.0
    index: int = -1


class Drive(NamedTuple):
    aggregate: float
    progress: float
    nc: float
    ttc: float
    comfort: float
    seconds: float
    calls: int


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def index_rows(path, key):
    rows = list(read_csv(path))
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows), f"Duplicate {key} in {path.name}")
    return result


def score(values, case_type, interplan):
    """Rebuild each drive's aggregate using the applicable gates and weights."""
    gates = {NC, "drivable_area_compliance", "ego_is_making_progress", DIRECTION}
    weights = WEIGHTS.copy()
    if interplan:
        weights["lane_changes_to_goal"] = 4
        if case_type in SPECIAL:
            gates.add(SPECIAL[case_type])
            if case_type != "jaywalking_pedestrian":
                gates.remove(DIRECTION)
                weights[DIRECTION] = 1
    require(set(values) == gates | weights.keys(), f"Wrong metrics for {case_type}")
    require(all(0 <= x <= 1 for x in values.values()), "Invalid metric")
    weighted = math.fsum(w * values[k] for k, w in weights.items())
    return math.prod(values[k] for k in gates) * weighted / sum(weights.values())


def split(cases):
    """Derive the exact 100-drive partition by log without looking at scores."""
    counts = Counter(r["log_name"] for r in cases.values())
    require(len(counts) == 8 and len(cases) == 335, "Wrong interPlan coverage")
    options = [
        logs
        for n in range(1, 8)
        for logs in itertools.combinations(sorted(counts), n)
        if sum(counts[l] for l in logs) == 100
    ]
    require(len(options) == 2, "Unexpected log partitions")
    selected = min(options)
    tune = {i for i, r in cases.items() if r["log_name"] in selected}
    test = set(cases) - tune
    require((len(tune), len(test)) == (100, 235), "Bad split size")
    for i, r in cases.items():
        require(i.split("-")[0] == r["base_scene"], f"Bad scene for {i}")
        require(r["set"] == ("tuning" if i in tune else "evaluation"), f"Split mismatch for {i}")
    for field, sizes in [("base_scene", (4, 10)), ("log_name", (3, 5))]:
        a, b = [{cases[i][field] for i in group} for group in (tune, test)]
        require(a.isdisjoint(b) and (len(a), len(b)) == sizes, f"Bad split by {field}")
    return sorted(tune), sorted(test)


def expected_grid():
    for pl in PLANNERS:
        for mode in ["NR", "R"]:
            yield Run("val14", pl, mode, "vanilla")
            for method in ["pgno", "random"]:
                yield Run("val14", pl, mode, method, 0.1)
        yield Run("interplan", pl, "R", "vanilla")
        for eta in STEPS + (EXTRA if pl == "dp" else ()):
            yield Run("interplan", pl, "R", "pgno", eta)
        for index, strength in itertools.product(*GUIDES[pl]):
            yield Run("interplan", pl, "R", "guidance", strength, index)


def load(folder=DATA):
    for entry in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = entry.split()
        require(
            hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest,
            f"Checksum mismatch in {name}",
        )
    cases = {d: index_rows(folder / (d + ".csv"), "token") for d in ["val14", "interplan"]}
    val = cases["val14"]
    require(
        len(val) == 1118
        and len({r["log_name"] for r in val.values()}) == 328
        and len({r["scenario_type"] for r in val.values()}) == 14,
        "Val14 coverage",
    )
    tune, test = split(cases["interplan"])
    shards = index_rows(folder / "runs.csv", "shard")
    keys = {
        s: Run(
            r["benchmark"],
            r["planner"],
            r["mode"],
            r["method"],
            float(r["strength"]),
            int(r["index"] or -1),
        )
        for s, r in shards.items()
    }
    require(set(keys.values()) == set(expected_grid()), "Unexpected experiment grid")
    counts = Counter()
    groups = defaultdict(dict)
    for row in read_csv(folder / "drives.csv"):
        s, token = row.pop("shard"), row.pop("token")
        key = keys[s]
        case = cases[key.dataset][token]
        require(token not in groups[key], f"Duplicate drive {key} {token}")
        calls, seconds = int(row.pop("calls")), float(row.pop("planner_seconds"))
        require(calls > 0 and 0 < seconds < math.inf, f"Invalid timing {s} {token}")
        observed = float(row.pop("aggregate"))
        metrics = {k: float(v) for k, v in row.items() if v != ""}
        agg = score(metrics, case["scenario_type"], key.dataset == "interplan")
        require(abs(agg - observed) < 1e-12, f"Aggregate mismatch {s} {token}: {agg} vs {observed}")
        groups[key][token] = Drive(
            agg, metrics[P], metrics[NC], metrics[TTC], metrics[CF], seconds, calls
        )
        counts[s] += 1
    for s, r in shards.items():
        require(counts[s] == int(r["drives"]) and int(r["workers"]) == 32, f"Incomplete shard {s}")
    for key in expected_grid():
        require(groups[key].keys() == cases[key.dataset].keys(), f"Unpaired cases {key}")
    return dict(groups), val, tune, test
