"""Authenticate registered endpoints and generate the preregistered raw and paired tables."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from hashlib import sha256
from struct import pack

from . import provenance as p
from .diagnostics import COMPONENTS, DIRECTIONS, DOSES

FAST = "ema_fast"
CELLS = tuple(f"d{d}t{t}" for d, t in product(range(3), range(2)))
SCOPES = ("macro", *CELLS, *(f"domain{d}_macro" for d in range(3)),
          "task0_macro", "task1_macro", "task0_pooled", "task1_pooled")
METRICS = tuple(f"{scope}_{metric}" for scope in SCOPES for metric in ("auc", "logloss")) + (
    "sample_weighted_cell_auc", "pooled_task_mean_auc", "sample_weighted_cell_logloss",
    "pooled_logloss", "worst_cell_auc")
COUNTS = tuple(f"{cell}_{name}" for cell in CELLS for name in ("n", "positives", "negative"))
SETTINGS = ("BASE", "EPS_UP", "LAM_UP")
SEARCH = ("A1", "A2", "A4", "A5")
FIXED = (("A5", "A0"), ("A1", "A0"), ("A2", "A0"), ("A5", "A1"),
         ("A5", "A2"), ("A3", "A2"), ("A6", "A2"), ("A5", "A3"), ("A5", "A6"),
         ("A5", "A4"), ("A5", "A7"), ("A7", "A3"), ("A5", "A8"))
T5 = 2.7764451051977987
TRAIN_FIELDS = (
    "train_seconds", "updates", "optimizer_steps", "backward_calls", "ema_updates",
    "ema_fast_updates", "ema_teacher_updates", "exposure_rows", "covered_rows", "row_order_hash",
    "train_supervised_loss", "train_consistency_loss", "train_total_loss", "lambda_max", "lambda",
    "train_sup_loss", "train_vat_loss", "emb_nd_norm_mean", "probe_target", "consistency_target",
    "embedding_forwards", "embedding_rows", "natural_forwards", "natural_rows",
    "perturbed_forwards", "perturbed_rows", "probe_forwards", "probe_rows",
    "teacher_forwards", "teacher_rows", "student_clean_forwards", "student_clean_rows",
    "teacher_base_forwards", "teacher_base_rows", "autograd_grad_calls", "forward_calls",
)


def validate_metrics(values):
    p.require(set(values) == set((*METRICS, *COUNTS))
              and all(math.isfinite(v) for v in values.values())
              and all(values[k] >= 0 and int(values[k]) == values[k] for k in COUNTS)
              and all(values[f"{cell}_positives"] + values[f"{cell}_negative"] == values[f"{cell}_n"]
                      for cell in CELLS)
              and all(values[f"d{d}t0_n"] == values[f"d{d}t1_n"] for d in range(3)),
              "Malformed six-cell metrics")


def metrics_of(endpoint):
    return endpoint.get("metrics", endpoint)


def hpo_ranking(endpoints):
    """Validate-only rank all complete method grids using independent Fast endpoints."""
    ranking, winners = {}, {}
    for profile in ("KR_R5", "ML_A00"):
        ranking[profile], winners[profile] = {}, {}
        for mechanism in SEARCH:
            rows = []
            for setting in SETTINGS:
                arm = f"{mechanism}_{setting}"
                keys = [(profile, arm, seed, FAST) for seed in p.SEEDS]
                if not all(key in endpoints for key in keys):
                    continue
                metrics = [metrics_of(endpoints[key]) for key in keys]
                rows.append(dict(arm_variant=arm, n=len(p.SEEDS),
                                 macro_auc=math.fsum(m["macro_auc"] for m in metrics) / len(metrics),
                                 macro_logloss=math.fsum(m["macro_logloss"] for m in metrics) / len(metrics)))
            if len(rows) == len(SETTINGS):
                rows.sort(key=lambda row: (-row["macro_auc"], row["macro_logloss"],
                                          SETTINGS.index(row["arm_variant"].split("_", 1)[1])))
                ranking[profile][mechanism], winners[profile][mechanism] = rows, rows[0]
    return ranking, winners


def paired_stats(values, metric):
    p.require(len(values) == 5, "Formal statistics require five matched seeds")
    average, sd = mean(values), stdev(values)
    radius = T5 * sd / math.sqrt(5)
    positive = sum(v > 0 for v in values)
    negative = sum(v < 0 for v in values)
    return dict(n=5, mean=average, sd=sd, ci95_low=average - radius, ci95_high=average + radius,
                positive=positive, negative=negative, ties=5-positive-negative,
                wins=negative if metric.endswith("logloss") else positive,
                losses=positive if metric.endswith("logloss") else negative)


def stage_fields(epoch, selected_epoch):
    delta = epoch - selected_epoch
    return dict(common_epoch=epoch, fast_selected_epoch=selected_epoch, relative_epoch=delta,
                absolute_stage=("warmup_E1_3" if epoch <= 3 else "early_E4_9" if epoch <= 9
                                else "mid_E10_25" if epoch <= 25 else "late_E26_50"),
                selected_stage="before" if delta < 0 else "after" if delta > 0 else "at",
                near_selected=delta in (-1, 0, 1), last_epoch=epoch == 50)


def aggregate_selected(index, split):
    groups = defaultdict(dict)
    for (profile, arm, seed, readout), row in index.items():
        groups[profile, arm, readout][seed] = row
    for (profile, arm, readout), group in sorted(groups.items()):
        if set(group) != set(p.SEEDS):
            continue
        for metric in METRICS:
            values = [group[s][metric] for s in p.SEEDS]
            yield dict(profile=profile, arm_variant=arm, readout=readout, split=split,
                       endpoint_rule="selected", metric=metric, n=5, mean=mean(values), sd=stdev(values))


def comparison_specs(winners):
    configs = {(profile, arm) for profile, arm, _ in p.roster()}
    for profile in p.PROFILES:
        for candidate, reference in FIXED:
            c, r = candidate + "_BASE", reference + "_BASE"
            if (profile, c) in configs and (profile, r) in configs:
                yield profile, c, r, "fixed_BASE"
        if profile in winners:
            for reference in ("A1", "A2", "A4"):
                for setting in ("EPS_UP", "LAM_UP"):
                    yield profile, f"A5_{setting}", f"{reference}_{setting}", "matched_setting"
                group = winners[profile]
                if "A5" in group and reference in group:
                    yield profile, group["A5"]["arm_variant"], group[reference]["arm_variant"], "tuned"


def paired_tables(index, split, winners, fast_epoch_index=None):
    seed_rows, summary_rows = [], []
    specs = [(profile, c, r, readout, readout, kind, "selected", index)
             for profile, c, r, kind in comparison_specs(winners)
             for readout in p.READOUTS]
    for profile, arm in sorted({(key[0], key[1]) for key in p.roster()}):
        for c_read, r_read in ((FAST, "online"), (FAST, "ema_teacher"), ("ema_teacher", "online")):
            specs.append((profile, arm, arm, c_read, r_read, "within_trajectory", "selected", index))
            if fast_epoch_index is not None:
                specs.append((profile, arm, arm, c_read, r_read, "within_trajectory", "fast_selected_common_epoch",
                              fast_epoch_index))
    for profile, c, r, cn, rn, kind, rule, source in specs:
        ckeys = [(profile, c, s, cn) for s in p.SEEDS]
        rkeys = [(profile, r, s, rn) for s in p.SEEDS]
        if not all(k in source for k in ckeys + rkeys):
            continue
        common = dict(profile=profile, arm_variant=c, reference_arm_variant=r,
                      readout=cn, reference_readout=rn, comparison_kind=kind,
                      split=split, endpoint_rule=rule)
        for metric in METRICS:
            ca = [source[k][metric] for k in ckeys]
            ra = [source[k][metric] for k in rkeys]
            deltas = [a-b for a, b in zip(ca, ra)]
            for seed, ckey, rkey, a, b, delta in zip(p.SEEDS, ckeys, rkeys, ca, ra, deltas):
                cr, rr = source[ckey], source[rkey]
                seed_rows.append(dict(**common, metric=metric, seed=seed, candidate=a, reference=b, delta=delta,
                                      candidate_epoch=cr["epoch"], reference_epoch=rr["epoch"],
                                      candidate_hash=cr["model_hash"], reference_hash=rr["model_hash"],
                                      candidate_source=cr.get("source"), reference_source=rr.get("source"),
                                      freeze_hash=cr.get("freeze_hash")))
            summary_rows.append(dict(**common, metric=metric, **paired_stats(deltas, metric),
                                     candidate_mean=mean(ca), reference_mean=mean(ra)))
    return seed_rows, summary_rows


def factorial_effects(a2, a3, a5, a6):
    return dict(direction=((a6-a2)+(a5-a3))/2, target=((a3-a2)+(a5-a6))/2,
                interaction=a5-a3-a6+a2)


def factorial_tables(index, split):
    seed_rows, summary_rows = [], []
    for profile, readout in product(p.PROFILES, p.READOUTS):
        keys = [(profile, f"A{arm}_BASE", seed, readout) for arm in (2, 3, 5, 6) for seed in p.SEEDS]
        if not all(key in index for key in keys):
            continue
        for metric in METRICS:
            observed = defaultdict(list)
            for seed in p.SEEDS:
                endpoints = [index[profile, f"A{arm}_BASE", seed, readout] for arm in (2, 3, 5, 6)]
                values = [row[metric] for row in endpoints]
                common = dict(profile=profile, readout=readout, split=split, metric=metric,
                              endpoint_rule="selected")
                for effect, delta in factorial_effects(*values).items():
                    observed[effect].append(delta)
                    seed_rows.append(dict(**common, seed=seed, effect=effect, delta=delta,
                                          **{f"A{arm}": value for arm, value in zip((2, 3, 5, 6), values)},
                                          **{f"A{arm}_epoch": row["epoch"] for arm, row in zip((2,3,5,6), endpoints)}))
            for effect, values in observed.items():
                summary_rows.append(dict(**common, effect=effect, **paired_stats(values, metric)))
    return seed_rows, summary_rows


def flat(row, prefix=""):
    """Flatten named metric summaries while retaining compound metadata as JSON."""
    result = {}
    for k, value in row.items():
        name = prefix + k
        if isinstance(value, dict):
            result.update(flat(value, name + "_"))
        elif isinstance(value, (tuple, list)):
            result[name] = json.dumps(value, separators=(",", ":"), allow_nan=False)
        else:
            result[name] = value
    return result


class Table:
    """Stream an atomic CSV. Partition oversized gzip tables into bounded shards."""
    def __init__(self, output, filename, rows):
        self.path = output / filename
        self.staged = self.path.with_name(self.path.name + ".tmp")
        self.fields = list(dict.fromkeys(k for row in rows for k in row))
        self.n = 0
        if self.path.suffix == ".gz":
            self.stream = gzip.open(self.staged, "wt", encoding="utf-8", newline="", compresslevel=4)
        else:
            self.stream = self.staged.open("w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.stream, self.fields)
        self.writer.writeheader()

    def add(self, rows):
        self.writer.writerows(rows)
        self.n += len(rows)

    def finish(self):
        self.stream.close()
        self.staged.replace(self.path)
        # Keep each Git-delivered artifact below the single-file size limit.
        if self.path.stat().st_size > 95 * 1024**2:
            records = []
            opener = gzip.open if self.path.suffix == ".gz" else open
            with opener(self.path, "rt", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                target = max(1, self.n // (math.ceil(self.path.stat().st_size / (70 * 1024**2)) + 1))
                shard = None
                for index,row in enumerate(reader):
                    if index % target == 0:
                        if shard is not None:
                            records.extend(shard.finish())
                        filename = self.path.name.removesuffix(".gz").removesuffix(".csv")
                        shard = Table(self.path.parent, filename + f".part{index//target:03}.csv.gz", [row])
                    shard.add([row])
                if shard is not None:
                    records.extend(shard.finish())
            self.path.unlink()
            return records
        return [dict(filename=self.path.name, columns=self.fields, rows=self.n,
                     sha256=p.sha_file(self.path))]


def write_table(output, filename, rows, manifest):
    rows = list(rows)
    if rows:
        table = Table(output, filename, rows)
        table.add(rows)
        manifest.extend(table.finish())


def validate_dose(dose, config):
    """Validate the complete native training dose population and its bins."""
    from .worker import BIN_EDGES

    domains = {v["d"]: v for v in dose}
    p.require(set(domains) == {"all", 0, 1, 2} and len(dose) == 4
              and sum(domains[d]["n"] for d in range(3)) == config["train_rows"]
              and domains["all"]["n"] == config["train_rows"], "Missing full training dose population")
    edges = list(zip(BIN_EDGES, (*BIN_EDGES[1:], None)))
    for v in dose:
        n = v["n"]
        bins = v["relative_radius_bins"]
        p.require(type(n) is int and n > 0
                  and [(b["lower"], b["upper"]) for b in bins] == edges
                  and all(type(b["count"]) is int and b["count"] >= 0 for b in bins)
                  and sum(b["count"] for b in bins) == n
                  and all(math.isfinite(v[k]) and v[k] >= 0 for k in
                          ("radius_mean", "relative_radius_mean", "mean_abs_adv_difference")),
                  "Malformed training dose record")
        fields = ("raw_grad_norm_mean", "zero_count", "zero_frac", "clamped_count", "clamped_frac")
        if config["mechanism"] == "A1":
            p.require(all(v[k] is None for k in fields), "Random dose gradient fields must be undefined")
        else:
            p.require(math.isfinite(v["raw_grad_norm_mean"]) and v["raw_grad_norm_mean"] >= 0
                      and all(type(v[f"{kind}_count"]) is int and 0 <= v[f"{kind}_count"] <= n
                              and v[f"{kind}_frac"] == v[f"{kind}_count"] / n
                              for kind in ("zero", "clamped")), "Malformed dose gradient counts")
    p.require(all(domains["all"]["relative_radius_bins"][i]["count"] ==
                  sum(domains[d]["relative_radius_bins"][i]["count"] for d in range(3))
                  for i in range(len(edges))), "Training dose bins differ from domain totals")
    if config["mechanism"] != "A1":
        p.require(all(domains["all"][field] == sum(domains[d][field] for d in range(3))
                      for field in ("zero_count", "clamped_count")), "Training dose counts differ from domain totals")


def validate_diagnostics(diag, panels, dataset):
    panel = diag["panel"]
    p.require(panel["dataset"] == dataset and panel["n"] == len(panel["row_ids"]) == sum(panel["domain_counts"])
              and len(set(panel["row_ids"])) == panel["n"]
              and len(panel["domain_counts"]) == 3 and all(0 <= v <= 128 for v in panel["domain_counts"])
              and panel["row_id_hash"] == sha256(pack(f"<{panel['n']}q", *panel["row_ids"])).hexdigest(),
              "Diagnostic panel identity differs")
    if dataset in panels:
        p.require(panel == panels[dataset], "Diagnostic panel changed across arm/seed/epoch")
    else:
        panels[dataset] = panel
    support = {row["d"]: row for row in diag["equal_radius_support"]}
    p.require(set(support) == set(range(3)) and len(diag["equal_radius_support"]) == 3,
              "Missing common-support domain")
    for d, row in support.items():
        p.require(row["n"] == panel["domain_counts"][d] and 0 <= row["common_n"] <= row["n"]
                  and set(row["excluded"]) == set(DIRECTIONS)
                  and all(type(n) is int and 0 <= n <= row["n"] - row["common_n"]
                          for n in row["excluded"].values())
                  and sum(row["excluded"].values()) >= row["n"] - row["common_n"],
                  "Invalid common radius support")
    decompositions = {f"HA_local_hist_{s}" for s in ("joint", 0, 1)} | {
        f"{c}_joint_tasks" for c in COMPONENTS}
    p.require(set(diag["decomposition"]) == decompositions, "Diagnostic decomposition coverage differs")
    for residual in diag["decomposition"].values():
        p.require(residual["n"] == panel["n"]
                  and all(type(residual[k]) is int and 0 <= residual[k] <= panel["n"] for k in
                          ("nonzero_count", "expected_nonzero_count", "residual_nonzero_count"))
                  and all(math.isfinite(residual[k]) for k in ("max_abs", "absolute_l2"))
                  and (residual["relative_l2"] is None
                       or math.isfinite(residual["relative_l2"])), "Malformed diagnostic decomposition")
    checks = {
        "components": (("d", "t", "scope"), {(d,t,s) for d,t in product(range(3), range(2)) for s in ("joint",t)}),
        "quality": (("d", "t", "direction", "dose_kind"), set(product(range(3),range(2),DIRECTIONS,DOSES))),
        "task_direction": (("d", "component"), set(product(range(3), COMPONENTS))),
        "pairwise": (("d","direction","reference_direction","dose_kind"),
                     {(d,a,b,dose) for d in range(3) for i,a in enumerate(DIRECTIONS)
                      for b in DIRECTIONS[i+1:] for dose in DOSES}),
    }
    component_fields = {"norm_local", "norm_hist", "norm_HA", "R_hist",
                        "cos_local_hist", "cos_HA_local", "cos_HA_hist", "decomposition_residual_norm"}
    joint_fields = {"clean_abs_p_q", "clean_square_p_q", "clean_KL_q_p", "probe_abs_pr_p",
                    "probe_KL_p_pr", "clean_label_BCE", "teacher_label_BCE"}
    task_fields = {f"task_cos_{a}_{b}" for i, a in enumerate(DIRECTIONS) for b in DIRECTIONS[i+1:]}
    metric_fields = {
        "quality": {"clean_abs_p_q", "clean_KL_q_p", "abs_adv_p", "KL_p_adv", "abs_adv_q", "KL_q_adv",
                    "delta_abs_q", "delta_KL_q", "delta_label_BCE", "actual_radius", "nominal_radius",
                    "relative_radius", "native_direction_norm", "native_clamped", "native_zero"},
        "task_direction": {"cos_t0_t1", "norm0", "norm1", "norm0_over_norm1", "task_sum_residual_norm"},
        "pairwise": {"cos", "norm_first", "norm_second", "norm_ratio"},
    }
    for kind, (fields, expected) in checks.items():
        rows = diag[kind]
        observed = {tuple(row[key] for key in fields) for row in rows}
        p.require(len(rows) == len(expected) and observed == expected, f"Diagnostic coverage differs: {kind}")
        for row in rows:
            group = support[row["d"]]
            expected_n = group["common_n"] if row.get("dose_kind") == "equal_radius" else group["n"]
            expected_fields = (component_fields | (joint_fields if row["scope"] == "joint" else task_fields)
                               if kind == "components" else metric_fields[kind])
            p.require(row["n"] == expected_n and set(row["metrics"]) == expected_fields,
                      f"Diagnostic metric coverage differs: {kind}")
            for m in row["metrics"].values():
                p.require(all(type(m[k]) is int and m[k] >= 0 for k in ("n", "undefined", "zeros"))
                          and m["n"] + m["undefined"] == expected_n and m["zeros"] <= m["n"]
                          and all(m[k] is None if not m["n"] else math.isfinite(m[k])
                                  for k in ("mean", "p05", "p50", "p95"))
                          and (m["sd"] is None if m["n"] < 2 else math.isfinite(m["sd"])),
                          f"Diagnostic sample count or summary differs: {kind}")
    return support


def selected_endpoint(common, name, endpoint, split, source, kernel, **extra):
    return dict(**common, readout=name, epoch=endpoint["selected_epoch"], endpoint_rule="selected",
                selected_epoch=endpoint["selected_epoch"], model_hash=endpoint["selected_model_hash"],
                selected_model_hash=endpoint["selected_model_hash"], component_hashes=json.dumps(endpoint["component_hashes"]),
                split=split, source=source, evaluation_kernel=kernel, **endpoint["metrics"], **extra)


def load_frozen():
    frozen = p.read_json(p.GLOBAL_FREEZE)
    p.require(frozen["freeze_hash"] == p.digest({k:v for k,v in frozen.items() if k != "freeze_hash"})
              and frozen["test_access_count"] == frozen["saved_weights"] == 0
              and frozen["actual_selected_ram_get_hash_verified"] is True
              and tuple(tuple(item["key"]) for item in frozen["trajectories"]) == p.roster()
              and frozen["source_hash"] == p.digest(frozen["sources"]),
              "Global freeze identity differs")
    return frozen


def test_rows(path, key, frozen, common, receipt, selected, kernels):
    record = p.read_json(path / "test_selected.json")
    success = p.read_json(path / "_SUCCESS.json")
    cache_path = p.REPORT / f"test_cache_{common['dataset']}.json"
    cache = p.read_json(cache_path)
    p.require(cache["cache_hash"] == p.digest({k:v for k,v in cache.items() if k != "cache_hash"})
              and cache["freeze_hash"] == frozen["freeze_hash"]
              and cache["session"] == frozen["session"]
              and cache["source_openings"] == cache["test_access_count"] == 1, "Invalid Test cache receipt")
    p.require(record["key"] == list(key) == success["key"]
              and record["split"] == "test" and record["endpoint_rule"] == "selected"
              and record["freeze_hash"] == frozen["freeze_hash"]
              and record["session"] == success["session"] == frozen["session"]
              and record["cache_hash"] == cache["cache_hash"]
              and record["cache_receipt_sha256"] == p.sha_file(cache_path)
              and success["complete"] is True
              and record["saved_weights"] == success["saved_weights"] == 0
              and success["test_receipt_sha256"] == p.sha_file(path / "test_selected.json")
              and success["validation_receipt_sha256"] == p.sha_file(path / "validation_frozen.json")
              and set(record["selected"]) == set(p.READOUTS),
              f"Test receipt identity differs: {key}")
    rows = {}
    for name in p.READOUTS:
        endpoint = record["selected"][name]
        match = selected[name]
        source = endpoint["source"]
        marker = p.read_json(path / f"test_access_{name}.json")
        p.require(p.read_json(path / f"test_result_{name}.json") == endpoint
                  and marker["status"] == "TEST_ENDPOINT_CLAIMED"
                  and marker["key"] == list(key) and marker["session"] == frozen["session"]
                  and all(marker[k] == match[k] for k in ("selected_epoch","selected_model_hash","component_hashes"))
                  and marker["freeze_hash"] == frozen["freeze_hash"]
                  and marker["cache_hash"] == cache["cache_hash"]
                  and marker["source"] == source
                  and marker["inference_passes"] == endpoint["inference_passes"], "Test endpoint claim differs")
        p.require(all(endpoint[k] == match[k] for k in ("selected_epoch", "selected_model_hash", "component_hashes"))
                  and endpoint["evaluation_kernel"] == kernels[name]
                  and source in ("historical_r10", "new_test", "same_state_alias")
                  and endpoint["inference_passes"] == int(source == "new_test"), f"Test endpoint differs: {key}/{name}")
        if source == "historical_r10":
            p.require(key[1] == "A5_BASE" and receipt["incumbent_parity"]["passed"], "Invalid historical reuse")
        if source == "same_state_alias":
            p.require(key[1] == "A8_BASE" and name == "ema_teacher"
                      and all(endpoint[k] == record["selected"][FAST][k]
                              for k in ("metrics","selected_model_hash","selected_epoch")), "Invalid A8 alias")
        validate_metrics(endpoint["metrics"])
        details = json.dumps({k:v for k,v in endpoint.items() if k != "metrics"}, allow_nan=False, sort_keys=True)
        rows[(*key, name)] = selected_endpoint(common, name, endpoint, "test", source, kernels[name],
                                              cache_hash=record["cache_hash"],
                                              inference_passes=endpoint["inference_passes"],
                                              endpoint_receipt=details, test_access_count=endpoint["inference_passes"])
    p.require(sum(row["inference_passes"] for row in rows.values()) == record["test_access_count"],
              f"Test inference count differs: {key}")
    return record, rows


def validate_test_completion(frozen, tests):
    """Reconcile actual cache claims and dispatch completion with authenticated endpoints."""
    markers = sorted(p.REPORT.glob("test_cache_*_claim.json"))
    expected = {p.REPORT / f"test_cache_{dataset}_claim.json" for dataset in p.DATASETS}
    p.require(set(markers) == expected, "Test cache claim coverage differs")
    completion = p.read_json(p.REPORT / "TEST_COMPLETION.json")
    p.require(completion["session"] == frozen["session"]
              and completion["freeze_hash"] == frozen["freeze_hash"]
              and completion["saved_weights"] == 0 and completion["remaining_states"] == []
              and set(completion["datasets"]) == set(p.DATASETS), "Test completion identity differs")
    for dataset in p.DATASETS:
        marker = p.read_json(p.REPORT / f"test_cache_{dataset}_claim.json")
        p.require(marker == dict(status="TEST_CACHE_OPEN_CLAIMED", dataset=dataset,
                                 session=frozen["session"], freeze_hash=frozen["freeze_hash"]),
                  f"Test cache claim differs: {dataset}")
        rows = [row for row in tests.values() if row["dataset"] == dataset]
        new = sum(row["inference_passes"] for row in rows)
        counts = dict(logical=len(rows), new_inference=new, new_claims=new, failed=0,
                      historical_reuse=sum(row["source"] == "historical_r10" for row in rows),
                      same_state_alias=sum(row["source"] == "same_state_alias" for row in rows))
        p.require(completion["datasets"][dataset] == counts, f"Test completion counts differ: {dataset}")
    return len(markers)


def domain_attributes(selected, tests, *, final):
    """Use pinned Train/Validation counts, and frozen Test endpoint counts."""
    from experiments.m3oe_dsmh_cross_r7_20261215 import provenance as r7
    for dataset in ("kuairand", "movielens"):
        profiles = [profile for profile in p.PROFILES if p.config(next(k for k in p.roster() if k[0] == profile))["dataset"] == dataset]
        refrows = [(key, row) for key,row in selected.items() if key[0] in profiles and key[1] == "A0_BASE" and key[3] == FAST]
        testrefs = [(key,row) for key,row in tests.items() if key[0] in profiles and key[1] == "A0_BASE" and key[3] == FAST]
        for split, counts, positives, refs in (
            ("train", r7.TRAIN_COUNTS[dataset], r7.TRAIN_POSITIVES[dataset], []),
            ("validation", r7.VAL_COUNTS[dataset], r7.VAL_POSITIVES[dataset], refrows),
        ):
            for d,t in product(range(3),range(2)):
                common = dict(dataset=dataset, split=split, d=d, t=t, n=int(counts[d]),
                              positives=int(positives[d][t]), negatives=int(counts[d]-positives[d][t]),
                              prevalence=positives[d][t]/counts[d], traffic_weight=counts[d]/(2*sum(counts)))
                yield common
                for key, row in refs:
                    yield dict(**common, profile=key[0], seed=key[2], reference="A0_BASE",
                               readout=FAST, epoch=row["epoch"], model_hash=row["model_hash"],
                               auc=row[f"d{d}t{t}_auc"], logloss=row[f"d{d}t{t}_logloss"])
        if final:
            population = next(row for row in tests.values() if row["dataset"] == dataset)
            total = sum(population[f"{c}_n"] for c in CELLS)
            for d,t in product(range(3),range(2)):
                c=f"d{d}t{t}"
                n, pos = population[c+"_n"], population[c+"_positives"]
                common=dict(dataset=dataset, split="test", d=d, t=t, n=n, positives=pos,
                            negatives=n-pos, prevalence=pos/n, traffic_weight=n/total)
                yield common
                for key,row in testrefs:
                    yield dict(**common, profile=key[0], seed=key[2], reference="A0_BASE", readout=FAST,
                               epoch=row["epoch"], model_hash=row["model_hash"],
                               auc=row[c+"_auc"], logloss=row[c+"_logloss"])


def historical_attributes():
    # These scalar historical references contain Test endpoints. The caller invokes
    # this only after authenticating every new frozen Test trajectory.
    from experiments.m3oe_havat_hpo_test_r10_20261216.build_tables import historical_rows
    for (dataset,split), group in historical_rows().items():
        for (arm,readout,seed), values in group.items():
            for d,t in product(range(3),range(2)):
                c=f"d{d}t{t}"
                n, pos = values[c+"_n"], values[c+"_positives"]
                yield dict(dataset=dataset, split=split, d=d, t=t, n=n, positives=pos,
                           negatives=n-pos, prevalence=pos/n, traffic_weight=n/sum(values[k+"_n"] for k in CELLS),
                           reference=arm, readout=readout, seed=seed, epoch=values["reference_epoch"],
                           model_hash=values["reference_hash"], auc=values[c+"_auc"], logloss=values[c+"_logloss"],
                           source="historical", reference_path=values["reference_path"],
                           reference_sha256=values["reference_sha256"], reference_protocol=values["reference_protocol"])


def build(*, validation_only=False):
    from . import models

    output = p.REPORT / "tables"
    frozen = load_frozen() if p.GLOBAL_FREEZE.exists() else None
    if validation_only:
        output /= "validation_only"
    else:
        p.require(frozen is not None and not p.stop_marker(), "Global freeze required for final aggregation")
        claim = p.read_json(p.REPORT / "TEST_ACCESS.json")
        p.require(claim["freeze_hash"] == frozen["freeze_hash"]
                  and claim["session"] == frozen["session"]
                  and claim["source_hash"] == frozen["source_hash"]
                  and claim["status"] == "TEST_ACCESS_CLAIMED", "Test claim differs from global freeze")
    output.mkdir(parents=True, exist_ok=True)
    items = {tuple(item["key"]):item for item in frozen["trajectories"]} if frozen else {}
    selected, tests, fast_epoch_index, panels = {}, {}, {}, {}
    roster_rows, cost_rows, manifest = [], [], []
    streams = {}
    epoch_count = 0
    diagnostic_epochs = 0

    def stream(name, rows):
        if not rows:
            return
        if name not in streams:
            streams[name] = Table(output, name, rows)
        streams[name].add(rows)

    for key in p.roster():
        config = p.config(key)
        profile, arm, seed = key
        dataset = config["dataset"]
        config_fields = flat(config)
        config_fields["config_json"] = json.dumps(config, sort_keys=True, allow_nan=False)
        if key in items:
            paths = [Path(items[key]["path"])]
        else:
            paths = [path.parent for path in sorted(p.run_root(key).glob("*/validation_frozen.json"))]
        p.require(len(paths) <= 1, f"Multiple successful Validation attempts: {key}")
        roster_row = dict(**config_fields, replay=arm == "A5_BASE", status="pending", attempt=None)
        roster_rows.append(roster_row)
        if not paths:
            p.require(validation_only, f"Missing frozen trajectory: {key}")
            continue
        path = paths[0]
        r = p.read_json(path / "validation_frozen.json")
        m = p.read_json(path / "run_manifest.json")
        p.require(path.resolve() == path and path.parent == p.run_root(key)
                  and r["key"] == list(key) and r["complete"] and r["epochs"] == len(p.EPOCHS)
                  and r["split"] == "validation" and r["saved_weights"] == r["test_access_count"] == 0
                  and r["manifest_sha256"] == p.sha_file(path / "run_manifest.json")
                  and m["config"] == config and p.digest(config) == r["config_hash"]
                  and r["init_hash"] == p.expected_init(key) and r["row_order_digest"] == p.expected_order(key)
                  and r["optimizer_steps"] == config["expected_updates"]
                  and set(r["epoch_sha256"]) == {str(e) for e in p.EPOCHS}
                  and set(r["selected"]) == set(p.READOUTS),
                  f"Invalid Validation receipt: {key}")
        if frozen:
            p.require(items[key]["receipt_sha256"] == p.sha_file(path / "validation_frozen.json")
                      and items[key]["selected"] == r["selected"]
                      and r["source_hash"] == frozen["source_hash"] and r["session"] == frozen["session"],
                      f"Frozen trajectory identity differs: {key}")
        common = dict(profile=profile, dataset=dataset, arm_variant=arm, mechanism=config["mechanism"],
                      parameter_setting=config["parameter_setting"], seed=seed,
                      data_hash=r["data_hash"], init_hash=r["init_hash"], config_hash=r["config_hash"],
                      trajectory_id=r["trajectory_id"], source_digest=r["source_hash"],
                      source_hash=r["source_hash"], freeze_hash=frozen["freeze_hash"] if frozen else None,
                      attempt=str(path), validation_receipt_sha256=p.sha_file(path / "validation_frozen.json"))
        roster_row.update(status="validation_complete", attempt=str(path), **{
            k:v for k,v in common.items() if k not in roster_row})
        winners, kernels, orders, totals, peaks = {}, {}, [], defaultdict(float), defaultdict(float)
        fast_e = r["selected"][FAST]["selected_epoch"]
        for epoch in p.EPOCHS:
            epoch_path = path / f"epoch_{epoch:03d}.json"
            p.require(p.sha_file(epoch_path) == r["epoch_sha256"][str(epoch)], f"Changed epoch: {epoch_path}")
            row = p.read_json(epoch_path)
            train = row["train"]
            p.require(row["epoch"] == epoch and row["test_access_count"] == 0
                      and row["evaluation_kernel"] == models.eval_kernel(dataset, epoch)
                      and train["optimizer_steps"] == epoch * config["steps_per_epoch"]
                      and train["exposure_rows"] == config["train_rows"]
                      and set(row["evaluations"]) == set(p.READOUTS), f"Invalid epoch: {epoch_path}")
            epoch_count += 1
            orders.append(train["row_order_hash"])
            for field in ("validation_seconds", "diagnostic_seconds", "wall_seconds"):
                totals[field] += row[field]
            for field, value in flat(row["resources"]).items():
                if isinstance(value, (float, int)) and not isinstance(value, bool):
                    peaks[field] = max(peaks[field], value)
            for field, value in train.items():
                if isinstance(value, (int, float)) and (field == "updates" or field.endswith(("_seconds","_rows","_forwards","_calls",
                                                                            "_updates","_steps"))):
                    if field != "optimizer_steps":
                        totals[field] += value
            # Retain cumulative counters in the final cost row as well as sums.
            for field, value in train.items():
                if isinstance(value, dict) and field in ("counts", "compute", "forward_counts", "operations"):
                    for k,v in flat(value, field+"_").items():
                        if isinstance(v, (int,float)):
                            totals[k] += v
            epmeta = dict(**common, split="validation", epoch=epoch, source="new_training",
                          evaluation_kernel=row["evaluation_kernel"], epoch_log=str(epoch_path),
                          epoch_sha256=r["epoch_sha256"][str(epoch)], test_access_count=0)
            stage = stage_fields(epoch, fast_e)
            val_rows = []
            for readout, estimate in row["evaluations"].items():
                values = {k:v for k,v in estimate.items() if k != "model_hash"}
                validate_metrics(values)
                # Retain train scalars in the raw epoch table for all readouts.
                entry = dict(**epmeta, readout=readout, endpoint_rule="common_epoch",
                             **estimate, **{k:train.get(k) for k in TRAIN_FIELDS},
                             validation_seconds=row["validation_seconds"],
                             diagnostic_seconds=row["diagnostic_seconds"],
                             wall_seconds=row["wall_seconds"])
                val_rows.append(entry)
                if epoch == fast_e:
                    fast_epoch_index[(*key,readout)] = entry
                if readout not in winners or entry["macro_auc"] > winners[readout]["metrics"]["macro_auc"]:
                    winners[readout] = dict(readout=readout, selected_epoch=epoch,
                                            selected_model_hash=estimate["model_hash"],
                                            component_hashes=[estimate["model_hash"]],
                                            component_roles=[readout], metrics=values)
                    kernels[readout] = row["evaluation_kernel"]
            if arm == "A8_BASE":
                p.require(row["evaluations"][FAST] == row["evaluations"]["ema_teacher"], "A8 Validation alias differs")
            stream("validation_epochs.csv", val_rows)
            stream("epoch_stage.csv.gz", [dict(**entry, **stage) for entry in val_rows])

            if epoch > 3 and config["mechanism"] != "A0":
                dose = train["dose"]
                validate_dose(dose, config)
                stream("train_dose.csv.gz", [dict(**epmeta, **stage, **flat(v)) for v in dose])

            if config["diagnostics"]:
                diag = row["diagnostics"]
                support = validate_diagnostics(diag, panels, dataset)
                diagnostic_epochs += 1
                dmeta = dict(**epmeta, **stage, panel_hash=diag["panel"]["row_id_hash"],
                             probe_key=diag["probe_key"])
                for field, filename in (("components","direction_components.csv.gz"),
                                        ("quality","direction_quality.csv.gz"),
                                        ("task_direction","task_direction.csv.gz"),
                                        ("pairwise","direction_pairwise.csv.gz")):
                    records = []
                    for v in diag[field]:
                        context = dict(common_support_n=support[v["d"]]["common_n"],
                                       panel_domain_n=support[v["d"]]["n"],
                                       **{f"excluded_{k}": n for k,n in support[v["d"]]["excluded"].items()})
                        if field == "components":
                            context.update(flat(diag["decomposition"][f"HA_local_hist_{v['scope']}"], "residual_"))
                        if field == "task_direction":
                            context.update(flat(diag["decomposition"][f"{v['component']}_joint_tasks"], "residual_"))
                        records.append(dict(**dmeta, **context, **flat(v)))
                    stream(filename, records)
        p.require(winners == r["selected"] and p.digest(orders) == r["row_order_digest"],
                  f"Selected endpoint or order differs from the complete epoch history: {key}")
        for readout, endpoint in winners.items():
            selected[(*key,readout)] = selected_endpoint(
                common, readout, endpoint, "validation", "new_training", kernels[readout], test_access_count=0)
        replay = r.get("incumbent_parity")
        cost = dict(**common, **totals, **{"peak_"+k:v for k,v in peaks.items()},
                    gpu_uuid=r["gpu_uuid"], optimizer_steps=r["optimizer_steps"],
                    epochs=r["epochs"], batch_size=config["batch_size"], saved_weights=0,
                    wall_seconds_receipt=r["wall_seconds"], validation_replay_matched=replay.get("passed") if replay else None)
        if not validation_only:
            t, test = test_rows(path,key,frozen,common,r,winners,kernels)
            tests.update(test)
            roster_row.update(status="complete")
            cost.update(test_seconds=t["test_seconds"], test_access_count=t["test_access_count"],
                        historical_reuse_count=t["historical_reuse_count"], same_state_alias_count=t["same_state_alias_count"])
        # Count recorded failed/OOM attempts for this registered key.
        attempts = [entry for entry in path.parent.iterdir() if entry.is_dir() and entry.name.startswith("attempt")]
        failed = [entry / "FAILED.json" for entry in attempts if (entry/"FAILED.json").exists()]
        cost.update(attempt_count=len(attempts), failed_attempts=len(failed),
                    oom_attempts=sum("out of memory" in json.dumps(p.read_json(f)).lower() for f in failed))
        cost_rows.append(cost)

    ranking,winners = hpo_ranking(selected)
    if frozen:
        p.require(ranking == frozen["ranking"] and winners == frozen["winners"],
                  "Independent five-seed HPO ranking differs from frozen ranking")
    if not validation_only:
        p.require(len(roster_rows) == 195 and epoch_count == 9750 and len(selected) == len(tests) == 585
                  and diagnostic_epochs == 23*5*50 and streams["validation_epochs.csv"].n == 29250,
                  "Registered experiment/table coverage differs")
        cache_claims = validate_test_completion(frozen, tests)
    else:
        cache_claims = 0
    for table in streams.values():
        manifest.extend(table.finish())

    write_table(output,"roster.csv",roster_rows,manifest)
    write_table(output,"validation_selected.csv",selected.values(),manifest)
    write_table(output,"test_selected.csv",tests.values(),manifest)
    write_table(output,"trajectory_costs.csv",cost_rows,manifest)
    rankrows=[]
    for profile, group in ranking.items():
        for method, entries in group.items():
            for rank, entry in enumerate(entries,1):
                context = dict(profile=profile, mechanism=method, readout=FAST, rank=rank,
                               winner=rank==1, split="validation", **entry)
                if not validation_only:
                    rows = [tests[profile,entry["arm_variant"],s,FAST] for s in p.SEEDS]
                    context.update(test_macro_auc_mean=mean(row["macro_auc"] for row in rows),
                                   test_macro_auc_sd=stdev(row["macro_auc"] for row in rows),
                                   test_macro_logloss_mean=mean(row["macro_logloss"] for row in rows),
                                   test_macro_logloss_sd=stdev(row["macro_logloss"] for row in rows))
                rankrows.append(context)
    write_table(output,"hpo_ranking.csv",rankrows,manifest)

    summaries, pair_seeds, pair_means, factorial_seeds, factorial_means = [],[],[],[],[]
    for split,index in (("validation", selected),("test",tests)):
        if not index:
            continue
        summaries.extend(aggregate_selected(index,split))
        seeds, means = paired_tables(index,split,winners,fast_epoch_index if split=="validation" else None)
        pair_seeds.extend(seeds)
        pair_means.extend(means)
        seeds, means = factorial_tables(index,split)
        factorial_seeds.extend(seeds)
        factorial_means.extend(means)
    for filename,rows in (("selected_summary.csv",summaries),("paired_seed.csv",pair_seeds),
                          ("paired_summary.csv",pair_means),("factorial_seed.csv",factorial_seeds),
                          ("factorial_summary.csv",factorial_means)):
        write_table(output,filename,rows,manifest)
    attributes=list(domain_attributes(selected,tests,final=not validation_only))
    if not validation_only:
        p.require(not p.stop_marker(), "Stop requested before historical endpoint evidence acquisition")
        attributes.extend(historical_attributes())
    write_table(output,"domain_attributes.csv",attributes,manifest)
    p.write_json(output/"diagnostic_panels.json",panels)
    sources = {name: sum(row["source"] == name for row in tests.values())
               for name in ("historical_r10","new_test","same_state_alias")}
    replay_count = sum(row["validation_replay_matched"] is True for row in cost_rows)
    if not validation_only:
        p.require(sources["historical_r10"] == 3*replay_count
                  and sources["same_state_alias"] == 10
                  and sources["new_test"] + sources["historical_r10"] + sources["same_state_alias"] == 585,
                  "Test alias/reuse accounting differs")
    availability = dict(registered=len(roster_rows), validation_complete=len(selected)//3,
                        test_complete=len(tests)//3, incomplete=len(roster_rows)-len(selected)//3,
                        failed_attempts=sum(row["failed_attempts"] for row in cost_rows),
                        test_logical_rows=len(tests), test_access_count=sum(row["inference_passes"] for row in tests.values()),
                        historical_replay_matched=replay_count, test_cache_claims=cache_claims,
                        successful_trajectories=sum(row["status"] == "complete" for row in roster_rows),
                        by_source=sources, validation_epochs=epoch_count, diagnostic_epochs=diagnostic_epochs,
                        readouts={name: dict(validation=sum(key[-1]==name for key in selected),
                                             test=sum(key[-1]==name for key in tests)) for name in p.READOUTS},
                        saved_weights=0, freeze_hash=frozen["freeze_hash"] if frozen else None)
    p.write_json(output/"availability.json",availability)
    p.write_json(output/"TABLE_MANIFEST.json",dict(tables=manifest,
                 diagnostic_panels_sha256=p.sha_file(output/"diagnostic_panels.json"),
                 availability_sha256=p.sha_file(output/"availability.json")))
    return availability


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(validation_only=args.validation_only), indent=2))
