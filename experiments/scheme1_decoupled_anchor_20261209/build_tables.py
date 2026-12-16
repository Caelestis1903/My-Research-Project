"""Build the Stage 1.1 Validation tables and emit the preregistered stage decisions on request."""

import argparse
import csv
import json
from decimal import Decimal
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from . import provenance as p

FAST, ONLINE = p.FAST, p.ONLINE
WD, HG, GD0, ON, EMA, CTRL = p.WD, p.HG, p.GD0, p.ON, p.EMA, p.CTRL
ROUTERS = (ON, EMA)
PHASES = {"E10": 10, "selected": None, "E50": 50}
METRICS = ("epoch", *p.METRICS)
SEEDS = p.SEEDS
ONE = Decimal("0.0010")
CELL_METRICS = tuple(f"{cell}_auc" for cell in p.CELLS)
STOP_D2 = Decimal("0.0015")
STAR_D2 = Decimal("0.0020")
NAMES = {WD: "EXP086 M3oE fixed1 WD", HG: "EXP085 A2 HyperGate",
         **dict.fromkeys(p.ARMS, "Scheme 1 M3oE fixed1 WD")}
CI95 = 2.776445105


def paired_stats(values, *, lower_is_better=False):
    average = mean(values)
    sd = stdev(values)
    radius = CI95 * float(sd) / sqrt(len(values))
    improvements = sum(value < 0 if lower_is_better else value > 0 for value in values)
    return dict(mean=average, sd=sd, ci95_low=float(average) - radius, ci95_high=float(average) + radius,
                wins=improvements, n=len(values), **{f"delta_s{seed}": value for seed, value in zip(SEEDS, values)},
                **{f"without_s{seed}": mean(values[:i] + values[i + 1:]) for i, seed in enumerate(SEEDS)})


def endpoint_groups(groups):
    return {
        (arm, readout, seed, phase): rows[epoch - 1] if epoch else p.metrics.peak(rows, "macro_auc")
        for (arm, readout, seed), rows in groups.items() for phase, epoch in PHASES.items()
    }


def comparisons():
    comparisons = [(arm, ref) for arm in p.ARMS for ref in (WD, HG)]
    comparisons.extend(((ON, CTRL), (EMA, CTRL), (EMA, ON), (WD, HG)))
    return [(arm, name, ref, name) for arm, ref in comparisons for name in p.READOUTS] + [
        (arm, FAST, HG, ONLINE) for arm in (*p.ARMS, WD)
    ]


def domain_attributes():
    return [
        dict(dataset="kuairand", domain=d, original_tab=(0, 1, 4)[d], task=t,
             task_name=("click", "long_view")[t], train_rows=p.TRAIN_COUNTS[d],
             train_positives=p.TRAIN_POSITIVES[d][t], train_positive_rate=p.TRAIN_POSITIVES[d][t] / p.TRAIN_COUNTS[d],
             validation_rows=p.VAL_COUNTS[d], validation_positives=p.VAL_POSITIVES[d][t],
             validation_positive_rate=p.VAL_POSITIVES[d][t] / p.VAL_COUNTS[d],
             validation_traffic_weight=p.VAL_COUNTS[d] / sum(p.VAL_COUNTS))
        for d in range(3) for t in range(2)
    ]


def attrs_for_table():
    return {f'd{row["domain"]}t{row["task"]}_{key}': value for row in domain_attributes()
            for key, value in row.items() if key not in ("dataset", "domain", "task")}


def paired_tables(endpoints):
    seed_rows, summaries, stats = [], [], {}
    metadata = dict(dataset="kuairand", split="validation", test_access_count=0, training_stage="1.1")
    attributes = attrs_for_table()
    for arm, name, ref, ref_name in comparisons():
        for phase in PHASES:
            context = dict(**metadata, phase=phase, arm=arm, readout=name, model=NAMES[arm],
                           reference_arm=ref, reference_readout=ref_name, reference_model=NAMES[ref])
            values = {}
            for seed in SEEDS:
                if (arm, name, seed, phase) not in endpoints or (ref, ref_name, seed, phase) not in endpoints:
                    continue
                candidate = endpoints[arm, name, seed, phase]
                reference = endpoints[ref, ref_name, seed, phase]
                delta = {key: Decimal(str(candidate[key])) - Decimal(str(reference[key])) for key in METRICS}
                values[seed] = delta
                seed_rows.append(dict(
                    **context, seed=seed, **{f"candidate_{key}": candidate[key] for key in METRICS},
                    **{f"reference_{key}": reference[key] for key in METRICS},
                    **{f"delta_{key}": delta[key] for key in METRICS}, **attributes,
                ))
            if len(values) != len(SEEDS):
                continue
            for key in METRICS:
                summary = paired_stats([values[seed][key] for seed in SEEDS],
                                       lower_is_better=key.endswith("logloss"))
                stats[arm, name, ref, ref_name, phase, key] = summary
                summaries.append(dict(
                    **context, metric=key, **summary,
                    candidate_metric_mean=mean(endpoints[arm, name, seed, phase][key] for seed in SEEDS),
                    reference_metric_mean=mean(endpoints[ref, ref_name, seed, phase][key] for seed in SEEDS),
                    **{f"reference_{cell}_auc_mean":
                       mean(endpoints[ref, ref_name, seed, phase][f"{cell}_auc"] for seed in SEEDS)
                       for cell in p.CELLS}, **attributes,
                ))
    return seed_rows, summaries, stats


def stage_decisions(stats, endpoints, complete):
    def status(triggered, **details):
        return dict(status="TRIGGERED" if triggered else "NOT_TRIGGERED", **details)

    insufficient = dict(status="DATA_INSUFFICIENT")
    branches = ("stop", "gd0_close", "dose_k005", "full", "star_free", "movielens")
    if not complete:
        return dict.fromkeys(branches, insufficient) | {
            "candidate_gates": {}, "ema_source_threshold": insufficient,
            "internal_holdout": insufficient, "test": insufficient,
        }

    def pair(arm, reference=WD, metric="macro_auc", phase="selected", ref_readout=FAST):
        return stats[arm, FAST, reference, ref_readout, phase, metric]

    def gain(arm, reference=WD, metric="macro_auc", phase="selected", ref_readout=FAST):
        return pair(arm, reference, metric, phase, ref_readout)["mean"]

    def safe(arm, reference, readout=FAST):
        return all(gain(arm, reference, metric, ref_readout=readout) >= -ONE for metric in CELL_METRICS)

    def innovate(arm):
        ctl = pair(arm, CTRL)
        return ctl["mean"] > ONE and ctl["wins"] >= 4

    def value(arm, phase="selected"):
        return mean(Decimal(str(endpoints[arm, FAST, seed, phase]["macro_auc"])) for seed in SEEDS)

    def best(arms):
        return min(arms, key=lambda arm: (-value(arm), arm), default=None)

    stop = (all(gain(arm) <= 0 for arm in p.ARMS)
            and all(gain(arm, metric="domain2_macro_auc") < STOP_D2 for arm in ROUTERS))
    future = {"internal_holdout": status(False), "test": status(False, test_access_count=0)}
    if stop:
        return dict.fromkeys(branches, status(False, reason="stage_1_1_stop")) | dict(
            stop=status(True), candidate_gates={},
            ema_source_threshold=status(False, reason="stage_1_1_stop"), **future,
        )

    gd0_closed = (all(gain(GD0, phase=phase) < 0 for phase in PHASES)
                  or gain(GD0, metric="domain1_macro_auc") < -Decimal("0.0020"))
    k005 = (not gd0_closed and gain(GD0, phase="E10") > 0 and gain(GD0, metric="epoch") <= -8
            and value(GD0, phase="E50") < Decimal("0.690"))
    router_parent = best(arm for arm in ROUTERS if innovate(arm) and gain(arm) > 0 and safe(arm, WD))
    gd0_parent = GD0 if not gd0_closed and gain(GD0) > 0 and safe(GD0, WD) else None
    if router_parent and k005:
        full = insufficient | dict(reason="await_K005", router_parent=router_parent, current_gd0_candidate=gd0_parent)
    else:
        full = status(bool(router_parent and gd0_parent), router_parent=router_parent, gd0_parent=gd0_parent)

    star_parent = None
    if all(gain(arm, metric="domain2_macro_auc") < STAR_D2 for arm in ROUTERS):
        star_parent = best(arm for arm in ROUTERS if gain(arm, metric="domain1_macro_auc") >= -ONE)
    star = status(bool(star_parent), router_parent=star_parent)

    gates = {}
    for arm in p.ARMS:
        sota = pair(arm, HG, ref_readout=ONLINE)
        d2 = pair(arm, WD, "domain2_macro_auc")
        checks = dict(
            gate1_margin=sota["mean"] >= Decimal("0.0030"), gate1_cells=safe(arm, HG, ONLINE),
            gate1_wins=sota["wins"] >= 4, gate1_leave_one_out=all(sota[f"without_s{seed}"] > 0 for seed in SEEDS),
            gate2_wd_fast=gain(arm) > 0, gate2_hg_fast=gain(arm, HG) > 0,
            gate2_d2_margin=d2["mean"] >= Decimal("0.0025"), gate2_d2_wins=d2["wins"] >= 4,
            gate2_d1=gain(arm, metric="domain1_macro_auc") >= -ONE,
            gate2_macro_logloss=gain(arm, HG, "macro_logloss") <= 0,
            gate3_innovation=arm in ROUTERS and innovate(arm),
        )
        gates[arm] = status(all(checks.values()), **checks)

    candidate = best(arm for arm in ROUTERS if gates[arm]["status"] == "TRIGGERED")
    outstanding = [name for name, active in (("K005", k005), ("FULL", full["status"] == "TRIGGERED"),
                                               ("STAR_FREE", star_parent is not None)) if active]
    movielens = (
        insufficient | dict(awaiting=outstanding, current_candidate=candidate)
        if outstanding else status(candidate is not None, candidate=candidate)
    )
    source = pair(EMA, ON)
    source_threshold = Decimal("0.0005")
    return dict(
        stop=status(False), gd0_close=status(gd0_closed), dose_k005=status(k005, kappa=.05, lambda_p=.50),
        full=full, star_free=star, movielens=movielens, candidate_gates=gates, **future,
        ema_source_threshold=status(source["mean"] >= source_threshold, gain=float(source["mean"]),
                                    leave_one_below_threshold=[seed for seed in SEEDS
                                                               if source[f"without_s{seed}"] < source_threshold]),
    )


def checked_attempt(runs, arm, seed, document, sources):
    paths = sorted((runs / arm / f"s{seed}").glob("attempt[0-9]*/_SUCCESS.json"))
    p.require(len(paths) <= 1, f"{arm}/s{seed}: found {len(paths)} successful attempts")
    if not paths:
        return None
    path = paths[0].parent
    reference = document["references"][WD][str(seed)]
    orders = dict(zip(p.EPOCHS, reference["row_order_hashes"], strict=True))
    manifest, receipt, rows = p.validate_trajectory(path, arm, seed, orders)
    p.require(manifest["local_sources"] == sources and manifest["reference_hash"] == p.digest(document)
              and manifest["base_init_hash"] == reference["init_hash"]
              and Path(manifest["data_root"]).resolve() == p.INPUT_ROOT.resolve()
              and manifest["attempt"] == str(path.resolve()),
              f"{path}: source, reference, or initial M3oE state differs")
    p.require(p.metrics.HASH.fullmatch(manifest["base_same_name_hash"])
              and (arm != GD0 or manifest["init_hash"] == reference["init_hash"]),
              f"{path}: unexpected initial model digest")
    from .worker import configuration
    args = SimpleNamespace(**(manifest["config"] | {"arm": arm, "data_root": p.INPUT_ROOT}))
    p.require(p.digest(configuration(args)) == manifest["config_hash"], f"{path}: registered configuration differs")
    return manifest, receipt, rows


def checked_runs(runs, document, sources):
    manifests, groups, costs = {}, {}, {}
    for arm in p.ARMS:
        for seed in SEEDS:
            result = checked_attempt(runs, arm, seed, document, sources)
            if result is None:
                continue
            manifest, costs[arm, seed], readouts = result
            manifests[arm, seed] = manifest
            groups.update({(arm, name, seed): value for name, value in readouts.items()})
    for seed in SEEDS:
        bases = {m["base_same_name_hash"] for (arm, s), m in manifests.items() if s == seed}
        routers = {m["init_hash"] for (arm, s), m in manifests.items() if arm != GD0 and s == seed}
        p.require(len(bases) <= 1 and len(routers) <= 1, f"s{seed}: paired initialization differs")
    return groups, costs


def write_csv(path, rows, empty_fields):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or empty_fields
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def serialize_row(row):
    return {name: json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list)) else value
            for name, value in row.items()}


def write_tables(output, groups, costs, endpoints, seed_rows, summary_rows):
    output.mkdir(parents=True, exist_ok=True)
    attributes = attrs_for_table()
    write_csv(output / "validation_epochs.csv", [serialize_row(row | {"model": NAMES[arm]})
              for (arm, _, _), rows in groups.items() for row in rows], ["arm", "seed", "readout", "epoch"])
    write_csv(output / "endpoints.csv", [serialize_row(row | {"phase": phase, "model": NAMES[arm], **attributes})
              for (arm, _, _, phase), row in endpoints.items()], ["arm", "seed", "readout", "phase"])
    write_csv(output / "paired_seed.csv", seed_rows, ["arm", "seed", "readout", "reference_arm", "phase"])
    write_csv(output / "paired_summary.csv", summary_rows, ["arm", "readout", "reference_arm", "phase", "metric"])
    write_csv(output / "trajectory_costs.csv", [serialize_row(receipt | {"model": NAMES[arm]})
              for (arm, _), receipt in costs.items()], ["arm", "seed"])
    domain_rows = []
    for attr in domain_attributes():
        cell = f'd{attr["domain"]}t{attr["task"]}'
        for ref in (WD, HG):
            for readout in p.READOUTS:
                for phase in PHASES:
                    aucs = {f"baseline_auc_s{seed}": endpoints[ref, readout, seed, phase][f"{cell}_auc"]
                            for seed in SEEDS}
                    domain_rows.append(dict(**attr, split="validation", phase=phase, reference_arm=ref,
                                            reference_readout=readout, reference_model=NAMES[ref], **aucs,
                                            baseline_auc_mean=mean(aucs.values())))
    write_csv(output / "domain_attributes.csv", domain_rows, ["domain", "task", "reference_arm"])


def build(report, output, *, gates=False):
    document, groups, costs = p.preflight()
    p.require(p.read_json(report / "reference_manifest.json") == document,
              "Run preflight receipt differs from the independently authenticated archive")
    candidates, measured_costs = checked_runs(report / "runs", document, p.verify_local_sources())
    groups.update(candidates)
    costs.update(measured_costs)
    endpoints = endpoint_groups(groups)
    seed_rows, summary_rows, stats = paired_tables(endpoints)
    write_tables(output, groups, costs, endpoints, seed_rows, summary_rows)
    missing = [dict(arm=arm, seed=seed) for arm in p.ARMS for seed in SEEDS if (arm, seed) not in measured_costs]
    record = dict(stage="1.1", split="validation", test_access_count=0, reference_hash=p.digest(document),
                  planned_trajectories=len(p.ARMS) * len(SEEDS), accepted_trajectories=len(measured_costs), missing=missing)
    p.write_json(output / "availability.json", record)
    if gates:
        p.write_json(output / "routing.json", record | stage_decisions(stats, endpoints, not missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=p.REPORT)
    parser.add_argument("--output", type=Path, default=p.REPORT / "tables")
    parser.add_argument("--gates", action="store_true", help="Evaluate the preregistered stage conditions")
    args = parser.parse_args()
    build(args.report, args.output, gates=args.gates)


if __name__ == "__main__":
    main()
