"""Summarize independently selected Validation peaks and apply the Step 2 routing rules."""

import argparse
import json
import math
import sys
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.kuairand_diagnosis_20261205 import build_tables as previous

A1, A2, ONLINE = previous.A1, previous.A2, previous.ONLINE
FAST = "ema_fast"
WD, TRUST, PERTURB, BAL_TRUST, BAL_PERTURB = (
    "S2_M3_" + name for name in ("WD", "TRUST", "PERTURB", "DOMBAL_TRUST", "DOMBAL_PERTURB")
)
HG, BAL_HG = "S2_HG_BEST_REG", "S2_HG_DOMBAL_BEST"
BASE = (WD, TRUST, PERTURB, BAL_TRUST)
SEEDS, EPOCHS, METRICS = previous.SEEDS, previous.EPOCHS, previous.METRICS
REPORT = REPO / "research_report/kuairand_step2_20261207"
TIMES = ("training_seconds", "validation_seconds", "wall_seconds")
REFERENCE_HASHES = {
    "validation_epochs.csv": "d5f11d8febb1f0419af2717d2160c801b173b9ef9329ba4d8d8d1ac8d52ae692",
    "trajectory_costs.csv": "cf61137ca6f01a91eb77674e09b5c0d1c3a80b22c2ad6333f88e4ef32594a9c4",
}
require = previous.require


def references(path):
    for name, digest in REFERENCE_HASHES.items():
        require(previous.sha256(path / name) == digest, f"EXP085 source digest differs: {name}")
    groups, costs = {}, {}
    for row in previous.read_csv(path / "validation_epochs.csv"):
        arm, readout = row["arm"], row["readout"]
        if (arm, readout) in ((A1, FAST), (A2, ONLINE), (A2, FAST)):
            row = previous.canonical(row)
            row["source_table"] = "EXP085/validation_epochs.csv"
            groups.setdefault((arm, readout, row["seed"]), []).append(row)
    require(len(groups) == 15 and all(tuple(r["epoch"] for r in rows) == EPOCHS
                                       for rows in groups.values()), "Incomplete EXP085 reference")
    for row in previous.read_csv(path / "trajectory_costs.csv"):
        if row["arm"] in (A1, A2):
            seed = int(row["seed"])
            costs[row["arm"], seed] = dict(
                row, seed=seed, origin="EXP085", wall_time_scope="EXP085 trajectory with three readouts",
                trajectory_id=groups[row["arm"], FAST, seed][0]["trajectory_id"],
                **{field: float(row[field]) for field in TIMES},
            )
    require(len(costs) == 10, "Incomplete EXP085 trajectory costs")
    return groups, costs


def load_arm(runs, arm, regularizer, groups, costs):
    backbone = A2 if arm in (HG, BAL_HG) else A1
    for seed in SEEDS:
        receipts = list((runs / arm / f"s{seed}").glob("attempt*/_SUCCESS.json"))
        require(len(receipts) == 1, f"{arm}/s{seed}: expected one completed attempt, found {len(receipts)}")
        path = receipts[0]
        receipt = previous.read_json(path)
        manifest = previous.read_json(path.with_name("run_manifest.json"))
        csv_path = path.with_name("validation_epochs.csv")
        require(receipt["complete"] is True and receipt["epochs"] == 50 and receipt["row_count"] == 100
                and receipt["csv_sha256"] == previous.sha256(csv_path), f"Invalid completion receipt: {path}")
        require(manifest["config"]["regularizer"] == regularizer and
                manifest["config"]["dombal"] == (arm in (BAL_TRUST, BAL_PERTURB, BAL_HG)),
                f"{path}: run configuration disagrees with route")
        require(receipt["arm"] == arm and receipt["seed"] == seed and receipt["split"] == "validation"
                and receipt["dataset"] == "kuairand" and receipt["test_access_count"] == 0
                and receipt["data_hash"] == previous.CURRENT_DATA_HASH, f"Unexpected run identity: {path}")
        identity = ("arm", "seed", "split", "dataset", "data_hash", "config_hash", "source_hash",
                    "trajectory_id", "init_hash", "test_access_count")
        require(all(receipt[k] == manifest[k] for k in identity), f"Inconsistent manifest: {path}")
        attempt = str(path.parent.relative_to(runs))
        by_readout = {ONLINE: [], FAST: []}
        for raw in previous.read_csv(csv_path):
            require(all(raw[k] == str(receipt[k]) for k in identity) and raw["readout"] in by_readout,
                    f"Validation row identity differs from receipt: {path}")
            row = dict(raw, **previous.metric_values(raw))
            row.update(seed=seed, epoch=int(raw["epoch"]), training_seconds=float(raw["training_seconds"]),
                       source_table=f"runs/{attempt}/validation_epochs.csv")
            by_readout[row["readout"]].append(row)
        for readout, bucket in by_readout.items():
            bucket.sort(key=lambda r: r["epoch"])
            require(tuple(r["epoch"] for r in bucket) == EPOCHS, f"{path}: missing/duplicate {readout} epoch")
            for row, baseline in zip(bucket, groups[backbone, FAST, seed], strict=True):
                require(row["init_hash"] == baseline["init_hash"] and row["row_order_hash"] == baseline["row_order_hash"]
                        and previous.HASH.fullmatch(row["model_hash"]), f"{path}: baseline initialization/order or model identity")
                require(int(row["updates"]) == 1960 and int(row["optimizer_steps"]) == 1960 * row["epoch"]
                        and int(row["exposure_rows"]) == previous.EXPOSURE, f"{path}: training budget")
            groups[arm, readout, seed] = bucket
        shared = ("row_order_hash", "train_objective", "train_seconds", "validation_seconds", "wall_seconds",
                  "optimizer_steps", "updates", "exposure_rows")
        require(all(a[k] == b[k] for a, b in zip(by_readout[ONLINE], by_readout[FAST], strict=True)
                    for k in shared), f"{path}: readouts have different training records")
        require(all(math.isfinite(receipt[k]) and receipt[k] > 0 for k in TIMES), f"{path}: invalid duration")
        online = by_readout[ONLINE]
        require(all(r["training_seconds"] == receipt["training_seconds"] for bucket in by_readout.values() for r in bucket)
                and sum(float(r["train_seconds"]) for r in online) == receipt["training_seconds"]
                and sum(float(r["validation_seconds"]) for r in online) == receipt["validation_seconds"]
                and sum(int(r["exposure_rows"]) for r in online) == receipt["exposure_rows"]
                and int(online[-1]["optimizer_steps"]) == receipt["optimizer_steps"],
                f"{path}: receipt totals differ from epoch records")
        costs[arm, seed] = dict(arm=arm, seed=seed, trajectory_id=receipt["trajectory_id"], origin="Step2",
                                attempt=attempt, validation_readouts_per_epoch=2, wall_time_scope="Step2 trajectory",
                                **{k: receipt[k] for k in (*TIMES, "optimizer_steps", "exposure_rows")})


def chosen_peaks(groups):
    selected = {}
    for key, rows in groups.items():
        winner = previous.peak(rows, "macro_auc")
        for row in rows:
            if row.get("best_epoch", "") != "":
                require(int(row["best_epoch"]) == winner["epoch"], f"Worker selection disagrees at {key}")
            row.update(best_epoch=winner["epoch"], selected=int(row is winner))
        selected[key] = winner
    return selected


def exact(value):
    # Compare gate thresholds at the full precision printed in the source CSV.
    return Decimal(str(value))


def pair(selected, arm, reference_arm, reference_readout=FAST):
    label = dict(arm=arm, readout=FAST, reference_arm=reference_arm, reference_readout=reference_readout)
    rows = []
    for seed in SEEDS:
        candidate, control = selected[arm, FAST, seed], selected[reference_arm, reference_readout, seed]
        rows.append(dict(**label, seed=seed, epoch=candidate["epoch"], reference_epoch=control["epoch"],
                         **{k: exact(candidate[k]) - exact(control[k]) for k in METRICS}))
    deltas = [row["macro_auc"] for row in rows]
    avg, sd = mean(deltas), stdev(deltas)
    width = Decimal("2.776445105") * sd / Decimal(len(SEEDS)).sqrt()
    wins = sum(d > 0 for d in deltas)
    summary = dict(**label, n=len(SEEDS), delta_mean=avg, delta_sd=sd,
                   ci95_lo=avg-width, ci95_hi=avg+width, positive_seed_count=wins, wins=f"{wins}/5",
                   **{f"delta_{k}": mean(row[k] for row in rows) for k in METRICS})
    return rows, summary


def comparisons(arms):
    for arm in arms:
        if arm in (HG, BAL_HG):
            yield arm, A2, ONLINE
            yield arm, A2, FAST
        else:
            yield arm, WD, FAST
            yield arm, A1, FAST
            yield arm, A2, ONLINE
    yield PERTURB, TRUST, FAST
    yield BAL_TRUST, TRUST, FAST
    if BAL_PERTURB in arms:
        yield BAL_PERTURB, PERTURB, FAST
    if BAL_HG in arms:
        yield BAL_HG, HG, FAST


def gate_fields(summary):
    return {key: summary[key] for key in
            ("arm", "readout", "reference_arm", "reference_readout", "delta_mean", "ci95_lo", "ci95_hi", "wins")}


def choose_regularizer(trust_gain, perturb_gain):
    return "perturb" if perturb_gain > trust_gain else "trust"


def perturb_trigger(stats):
    return stats["delta_mean"] >= Decimal("0.0015") and stats["ci95_lo"] > 0


def balance_trigger(stats):
    return stats["delta_mean"] >= Decimal("0.0010")


def route_result(selected, arms, threshold, inclusive):
    peaks = {arm: mean(exact(selected[arm, FAST, s]["macro_auc"]) for s in SEEDS) for arm in arms}
    top = max(peaks.values())
    winners = [arm for arm in arms if peaks[arm] == top]
    rows = []
    for arm in winners:
        _, stats = pair(selected, arm, A2, ONLINE)
        check = (lambda x: x >= threshold) if inclusive else (lambda x: x > threshold)
        result = dict(**gate_fields(stats), macro_auc=top, threshold=threshold, inclusive=inclusive,
                      mean_meets_target=check(stats["delta_mean"]), ci95_meets_target=check(stats["ci95_lo"]))
        if arm in (HG, BAL_HG):
            result["vs_a2_fast"] = gate_fields(pair(selected, arm, A2)[1])
        rows.append(result)
    return rows


def write_products(directory, groups, costs, arms, selected, route):
    seed_rows, summaries = previous.stage_rows(groups, selected)
    for row in seed_rows:
        cost = costs[row["arm"], row["seed"]]
        row.update(full_validation_seconds=cost["validation_seconds"], full_wall_seconds=cost["wall_seconds"],
                   validation_readouts_per_epoch=cost["validation_readouts_per_epoch"],
                   trajectory_id=cost["trajectory_id"])
    for row in summaries:
        arm_costs = [costs[row["arm"], seed] for seed in SEEDS]
        row.update(validation_seconds_mean=mean(r["validation_seconds"] for r in arm_costs),
                   wall_seconds_mean=mean(r["wall_seconds"] for r in arm_costs),
                   validation_readouts_per_epoch=arm_costs[0]["validation_readouts_per_epoch"])
    pairs, statistics = [], []
    for arm, ref, readout in comparisons(arms):
        rows, stats = pair(selected, arm, ref, readout)
        pairs.extend(rows)
        statistics.append(stats)
    directory.mkdir(exist_ok=True, parents=True)
    for name, records in {
        "validation_epochs": [row for rows in groups.values() for row in rows],
        "stage_seed": seed_rows, "stage_summary": summaries,
        "selected_seed": [row for row in seed_rows if row["stage"] == "selected"],
        "selected_summary": [row for row in summaries if row["stage"] == "selected"],
        "paired_seed": pairs, "paired_summary": statistics, "trajectory_costs": list(costs.values()),
    }.items():
        previous.write_csv(directory / f"{name}.csv", records)
    # CSV deltas retain their exact decimal representation. JSON exposes numeric gates to the runner.
    with (directory / "routing.json").open("w") as handle:
        json.dump(route, handle, default=float, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def build(stage, runs, refs, output):
    groups, costs = references(refs)
    arms = list(BASE)
    for arm, reg in zip(BASE, ("none", "trust", "perturb", "trust"), strict=True):
        load_arm(runs, arm, reg, groups, costs)
    selected = chosen_peaks(groups)
    trust = pair(selected, TRUST, WD)[1]
    perturb = pair(selected, PERTURB, WD)[1]
    comparison = pair(selected, PERTURB, TRUST)[1]
    regularizer = choose_regularizer(trust["delta_mean"], perturb["delta_mean"])
    route = dict(stage=stage, seeds=SEEDS, readout=FAST, regularizer=regularizer,
                 trust_minus_wd=gate_fields(trust), perturb_minus_wd=gate_fields(perturb),
                 both_under_wd=max(trust["delta_mean"], perturb["delta_mean"]) < 0,
                 perturb_minus_trust=gate_fields(comparison), run_dombal_perturb=perturb_trigger(comparison),
                 reference_sha256=REFERENCE_HASHES, test_access_count=0)
    if stage != "preoptional":
        if route["run_dombal_perturb"]:
            load_arm(runs, BAL_PERTURB, "perturb", groups, costs)
            arms.append(BAL_PERTURB)
            selected = chosen_peaks(groups)
        bal, ref = (BAL_PERTURB, PERTURB) if regularizer == "perturb" and BAL_PERTURB in arms else (BAL_TRUST, TRUST)
        balance = pair(selected, bal, ref)[1]
        run_hg_dombal = balance_trigger(balance)
        hg_arms = [HG, BAL_HG] if run_hg_dombal else [HG]
        route.update(dombal_comparison=gate_fields(balance), run_hg_dombal=run_hg_dombal,
                     stage22_arms=hg_arms, route_b=route_result(selected, arms, Decimal(0), False))
        if stage == "final":
            published = previous.read_json(output / "stage21/routing.json")
            current = json.loads(json.dumps(dict(route, stage="stage21"), default=float))
            require(current == published, "Recomputed M3 routing differs from published stage 2.1")
            for arm in hg_arms:
                load_arm(runs, arm, regularizer, groups, costs)
                arms.append(arm)
            selected = chosen_peaks(groups)
            route["route_a"] = route_result(selected, hg_arms, Decimal("0.003"), True)
            completed = {path.parents[2].name + "/" + path.parents[1].name
                         for path in runs.glob("*/s*/attempt*/_SUCCESS.json")}
            expected = {f"{arm}/s{seed}" for arm in arms for seed in SEEDS}
            require(completed == expected, f"Completed runs differ from routed matrix: {completed ^ expected}")
    write_products(output if stage == "final" else output / stage, groups, costs, arms, selected, route)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preoptional", "stage21", "final"), required=True)
    parser.add_argument("--runs", type=Path, default=REPORT / "runs")
    parser.add_argument("--output", type=Path, default=REPORT, help="Root for both stage snapshots and final tables")
    parser.add_argument("--references", type=Path, default=previous.REPORT)
    args = parser.parse_args()
    build(args.stage, args.runs, args.references, args.output)


if __name__ == "__main__":
    main()
