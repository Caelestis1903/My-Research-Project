"""Recalculate PLE-MTL overall relative errors from the frozen seed receipts."""

import csv
from decimal import Decimal
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
HISTORICAL = HERE.parent / "published_models_20261217" / "raw" / "PLE"
RECHECK = HERE / "raw" / "PLE"
SEEDS = tuple(range(2022, 2027))
METRICS = ("auc", "logloss")
PAPER = {
    "movielens": (Decimal("0.7518"), Decimal("0.5649")),
    "kuairand": (Decimal("0.6274"), Decimal("0.5405")),
}


def summarize(values, paper):
    local_mean = mean(values)
    delta = local_mean - paper
    relative = [100 * (value - paper) / paper for value in values]
    return dict(mean=local_mean, sample_sd=stdev(values), paper=paper, delta=delta,
                relative_pct=100 * delta / paper, seed_relative_pct_min=min(relative),
                seed_relative_pct_max=max(relative), within_abs_1_5_pct=abs(delta) <= paper * Decimal("0.015"))


def read_json(path):
    return json.loads(path.read_text(), parse_float=Decimal)


def read_winner(directory, dataset, winner_key, candidate_key):
    frozen = read_json(directory / "CONFIGURATION_FROZEN.json")
    winner_id = frozen[winner_key]
    winner = next(c for c in frozen["candidates"] if c[candidate_key] == winner_id)
    if (frozen["model"] != "PLE" or frozen["dataset"] != dataset or tuple(frozen["seeds"]) != SEEDS
            or tuple(run["seed"] for run in winner["seeds"]) != SEEDS
            or {p.name for p in directory.glob("seed_*.json")} != {f"seed_{s}.json" for s in SEEDS}):
        raise ValueError(f"{directory}: inconsistent frozen identity or seed coverage")
    values = {metric: [] for metric in METRICS}
    for run in winner["seeds"]:
        path = directory / f"seed_{run['seed']}.json"
        endpoint = read_json(path)
        expected = dict(model="PLE", dataset=dataset, role="test", seed=run["seed"],
                        candidate=winner_id, config=winner["config"], selection=run["selection"])
        if any(endpoint[key] != value for key, value in expected.items()):
            raise ValueError(f"{path}: endpoint differs from the frozen selection")
        for metric in METRICS:
            for scores in (endpoint["metrics"], endpoint["selection"]["validation"]):
                cells = [scores[f"d{d}t{t}_{metric}"] for d in range(3) for t in range(2)]
                macro = scores[f"macro_{metric}"]
                if (not all(math.isfinite(value) for value in (*cells, macro))
                        or not math.isclose(macro, mean(cells), rel_tol=0, abs_tol=1e-14)):
                    raise ValueError(f"{path}: {metric} macro differs from the six-cell mean")
            values[metric].append(endpoint["metrics"][f"macro_{metric}"])
    return frozen, values


def gap_rows(historical=HISTORICAL, recheck=RECHECK):
    scopes = {"EXP092_paper_lr": [], "EXP091_historical": [], "unified": []}
    for dataset, papers in PAPER.items():
        old, old_values = read_winner(historical / dataset, dataset, "winner", "index")
        new, new_values = read_winner(recheck / dataset, dataset, "paper_lr_winner", "id")
        old_id, new_id = f"C{old['winner']}", new["paper_lr_winner"]
        candidates = {old_id: old_values, new_id: new_values}
        selected = {"EXP092_paper_lr": new_id, "EXP091_historical": old_id,
                    "unified": new["unified_winner"]}
        for scope, candidate in selected.items():
            for metric, paper in zip(METRICS, papers, strict=True):
                scopes[scope].append(dict(scope=scope, dataset=dataset, candidate=candidate, metric=metric,
                                          **summarize(candidates[candidate][metric], paper)))
    return [row | {"all_four_status": "PASS" if all(r["within_abs_1_5_pct"] for r in rows) else "FAIL"}
            for rows in scopes.values() for row in rows]


def main():
    rows = gap_rows()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
