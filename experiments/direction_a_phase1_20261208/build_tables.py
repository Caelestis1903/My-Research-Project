"""Validate frozen same-seed references and apply Direction A Phase 1 gates."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from experiments.kuairand_diagnosis_20261205 import build_tables as previous
from experiments.kuairand_diagnosis_20261205.provenance import LOCK, digest

REPO = previous.REPO
REPORT = REPO / "research_report/direction_a_phase1_20261208"
ONLINE, FAST = "online", "ema_fast"
A1, A2, WD = previous.A1, previous.A2, "S2_M3_WD"
D1, D2, D3, D4, D5 = ARMS = (
    "D1_M3_NO_EMB_WD", "D2_M3_LOWRANK_STAR", "D3_M3_SHARED_HEAD",
    "D4_HG_NO_AUX", "D5_HG_FUSION_ONLY",
)
BASE = {D1: WD, D2: WD, D3: WD, D4: A2, D5: A2}
EXP085 = "ece7133ad3f262d99ea72a8ed3604496dbcdacbb"
EXP086 = "872037a92ed70f0751736646745cdcf3f79316f0"
SEEDS, EPOCHS = previous.SEEDS, previous.EPOCHS
A_SEEDS, B_SEEDS = SEEDS[:3], SEEDS[3:]
# Per-file and full-closure digests for the reviewed Stage 1A releases.
RELEASED_1A = {
    "5ba645fcf568fa6aac9e0745610c7fd2756528b3": (
        {"dispatch.py": "880c321f75dbea7b7eaf69ad682d3767584001a282b40f97a036065267588299",
         "build_tables.py": "38bc7add8b52218a438ef7ce5d0cc99b75606475582a22d84731f87a2d48fecc"},
        {WD: "5dc346b9f63c13fac633d41cd00646a2b03fe2de1cdc9eff944b8c3b9d66dfa8",
         A2: "d842be8d52d100df201e79f75130615471a603d8dc7b57a37ae75604067c42f2"},
    ),
    "6ceb4985737d080cdbddc0e7c8a9b53f897f274c": (
        {"dispatch.py": "d935585547a9a1de06b83e9712d3e45823780b9acfa6106c6e5002cec2d73fb7",
         "build_tables.py": "f87a87c0c68bbf65d0878ac6a0322c9a3e131bf50383a4c785aee31eb09e661a"},
        {WD: "936a0314b200641813bd04a1c260b3a9d6707034b06739db3f089ffc7a126428",
         A2: "104ebc0b053634c8635cdcc7e8ed475ea80d25f29857a9016c0bb590f46540e5"},
    ),
}
READOUTS = (ONLINE, FAST)
IDENTITY = ("arm", "seed", "dataset", "split", "data_hash", "source_hash", "config_hash",
            "init_hash", "test_access_count", "trajectory_id")
FILES = ("run_manifest.json", "_SUCCESS.json", "validation_epochs.csv")
REF_READOUTS = {WD: READOUTS, A2: READOUTS, A1: (FAST,)}
METRICS = previous.METRICS
COUNTS = tuple(f"{cell}_{suffix}" for cell in previous.CELLS for suffix in ("n", "positives"))
require = previous.require


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(path)


def choose(rows):
    rows.sort(key=lambda r: r["epoch"])
    require(tuple(r["epoch"] for r in rows) == EPOCHS, "Missing or duplicate Validation epoch")
    return previous.peak(rows, "macro_auc")


def matches_source_closure(recorded, current, arm, seed):
    if recorded == current:
        return True
    if seed not in A_SEEDS:
        return False
    for files, closures in RELEASED_1A.values():
        released = current | {f"experiments/direction_a_phase1_20261208/{name}": sha for name, sha in files.items()}
        if recorded == released and digest(released) == closures[BASE[arm]]:
            return True
    return False


def validate_run(path, arm, seed, reference=None, sources=None):
    manifest = previous.read_json(path / FILES[0])
    receipt = previous.read_json(path / FILES[1])
    csv_path = path / FILES[2]
    readouts = (ONLINE, "ema_equiv", FAST) if arm in (A1, A2) else READOUTS
    tag = f"{arm}/s{seed}/{path.name}"
    require(receipt["arm"] == arm and receipt["seed"] == seed and receipt["split"] == "validation"
            and receipt["dataset"] == "kuairand" and receipt["test_access_count"] == 0
            and receipt["data_hash"] == previous.CURRENT_DATA_HASH and manifest["inputs"] == LOCK["data"],
            f"{tag}: unexpected dataset, split, seed or input identity")
    require(receipt["complete"] is True and receipt["epochs"] == 50
            and receipt["optimizer_steps"] == 98000 and receipt["exposure_rows"] == 100306600
            and receipt["row_count"] == 50 * len(readouts) and receipt["csv_sha256"] == previous.sha256(csv_path),
            f"{tag}: invalid completion budget or CSV digest")
    require(set(receipt["selected"]) == set(readouts) and set(receipt.get("readouts", readouts)) == set(readouts),
            f"{tag}: unexpected receipt readouts")
    require(all(manifest[k] == receipt[k] for k in IDENTITY), f"{tag}: receipt/manifest identity mismatch")
    config = manifest["config"]
    config_for_hash = dict(config, hypergate=manifest["hypergate"]) if arm in (A1, A2) else config
    require(digest(config_for_hash) == manifest["config_hash"]
            and digest(manifest["local_sources"]) == manifest["source_hash"]
            and digest({k: receipt[k] for k in IDENTITY[:-1]}) == receipt["trajectory_id"]
            and previous.HASH.fullmatch(receipt["init_hash"]), f"{tag}: invalid run identity digest")
    expected_config = dict(batch_size=1024, epochs=50, lr=.001, betas=[.9, .999],
                           eps=1e-8, dropout=.3, precision="float32", amp=False, tf32=False,
                           expected_updates=98000, adam_backend={},
                           eval_batch_size=512 if arm in (A2, D4, D5) else 40960)
    require(all(config.get(k) == value for k, value in expected_config.items()), f"{tag}: protocol mismatch")
    rho = config["rho"]
    require((rho[FAST] if isinstance(rho, dict) else rho) == .999, f"{tag}: invalid Fast EMA")
    if reference:
        from . import worker
        args = SimpleNamespace(**(config | dict(arm=arm, data_root=Path(manifest["data_root"]))))
        require(manifest["config_hash"] == digest(worker.configuration(args))
                and matches_source_closure(manifest["local_sources"], sources, arm, seed),
                f"{tag}: configuration or source closure differs from registered worker")
        require(manifest["attempt"] == str(path.resolve()) and manifest["readouts"] == list(READOUTS)
                and manifest["train_rows"] == previous.EXPOSURE and manifest["validation_rows"] == sum(previous.COUNTS)
                and manifest["train_domain_rows"] == LOCK["data"]["train_domain_counts"]
                and manifest["validation_domain_rows"] == list(previous.COUNTS), f"{tag}: manifest coverage differs")
        require(manifest["reference_arm"] == BASE[arm] == reference["arm"]
                and manifest["reference_trajectory_id"] == reference["trajectory_id"]
                and manifest["reference_init_hash"] == reference["init_hash"]
                and manifest["references_sha256"] == reference["manifest_sha256"]
                and reference["seed"] == seed, f"{tag}: reference identity mismatch")
        if arm in (D1, D4):
            require(receipt["init_hash"] == reference["init_hash"], f"{tag}: reference initialization mismatch")
    groups = {name: [] for name in readouts}
    for raw in previous.read_csv(csv_path):
        epoch = int(raw["epoch"])
        require(raw["readout"] in groups and epoch in EPOCHS and all(raw[k] == str(receipt[k]) for k in IDENTITY),
                f"{tag}: CSV identity mismatch at E{epoch}")
        require(all(int(raw[k]) == 1960 for k in ("updates", "backward_calls", "ema_updates"))
                and int(raw["optimizer_steps"]) == epoch * 1960 and int(raw["exposure_rows"]) == previous.EXPOSURE
                and int(raw["covered_rows"]) == 0 and previous.HASH.fullmatch(raw["row_order_hash"])
                and previous.HASH.fullmatch(raw["model_hash"]), f"{tag}: wrong training budget or hash at E{epoch}")
        if reference:
            require(raw["reference_row_order_hash"] == raw["row_order_hash"] == reference["row_order_hashes"][epoch-1],
                    f"{tag}: frozen training order mismatch at E{epoch}")
        objective = json.loads(raw["train_objective"])
        require("loss" in objective and all(math.isfinite(v) for v in objective.values()),
                f"{tag}: invalid objective at E{epoch}")
        numeric = previous.metric_values(raw)
        groups[raw["readout"]].append(dict(raw, **numeric, seed=seed, epoch=epoch))
    for name, rows in groups.items():
        peak = choose(rows)
        expected = {k: peak[k] for k in ("epoch", "model_hash", "macro_auc")}
        require(receipt["selected"][name] == expected and all(
            int(r["best_epoch"]) == peak["epoch"] and int(r["selected"]) == int(r is peak) for r in rows
        ), f"{tag}: selection differs for {name}")
    for name in readouts[1:]:
        require(all(left[k] == right[k] for left, right in zip(groups[ONLINE], groups[name], strict=True)
                    for k in ("row_order_hash", "train_objective", "train_seconds", "optimizer_steps")),
                f"{tag}: inconsistent readout training records")
    if reference:
        for key in ("train_seconds", "validation_seconds", "wall_seconds"):
            require(all(math.isfinite(float(r[key])) and float(r[key]) > 0 for r in groups[ONLINE]),
                    f"{tag}: invalid epoch {key}")
        require(sum(float(r["train_seconds"]) for r in groups[ONLINE]) == receipt["training_seconds"]
                and sum(float(r["validation_seconds"]) for r in groups[ONLINE]) == receipt["validation_seconds"]
                and receipt["wall_seconds"] > 0, f"{tag}: cost totals differ from epoch records")
        check_epochs(path, groups)
    return receipt, groups


def check_epochs(path, groups):
    for i, epoch in enumerate(EPOCHS):
        saved = previous.read_json(path / f"epoch_{epoch:03d}.json")
        rows = saved["rows"]
        tag = f"{path}/E{epoch}"
        require(len(rows) == len(READOUTS) and {r["readout"] for r in rows} == set(READOUTS),
                f"{tag}: missing or duplicate JSON readout")
        require(all(saved["resources"][k] > 0 for k in
                    ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "rss_peak_bytes")),
                f"{tag}: missing epoch resource record")
        for row in rows:
            exported = groups[row["readout"]][i]
            require(all(str(row[k]) == str(exported[k]) for k in
                        (*IDENTITY, "epoch", "model_hash", "row_order_hash", "reference_row_order_hash",
                         "updates", "optimizer_steps", "exposure_rows", *METRICS, *COUNTS))
                    and row["train_objective"] == json.loads(exported["train_objective"]),
                    f"{tag}: JSON readout differs from CSV")
            diag = row["diagnostics"]
            if row["arm"] in (D4, D5):
                gates = diag["gate_by_domain"]
                require(tuple((g["domain"], g["rows"]) for g in gates) == tuple(enumerate(previous.COUNTS)),
                        f"{tag}: gate diagnostic domain coverage")
                for g in gates:
                    for name in ("domain_gate", "biasing_gate", "fusion_gate"):
                        disabled = row["arm"] == D5 and name != "fusion_gate"
                        require(g[name]["disabled"] is disabled and (g[name]["statistics"] is None) == disabled,
                                f"{tag}: inconsistent diagnostic state for {name}")
            else:
                check_embedding_diagnostics(diag, row["arm"], tag)


def valid_norm(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def valid_group_stats(stats):
    count = stats.get("count")
    mask = stats.get("mask_sha256")
    return (type(count) is int and count >= 0 and isinstance(mask, str) and previous.HASH.fullmatch(mask)
            and all(key in stats and (valid_norm(stats[key]) if count else stats[key] is None)
                    for key in ("frobenius_l2", "rms_id_l2")))


def check_embedding_diagnostics(diag, arm, tag):
    domains = diag.get("domain_embedding", [])
    star = diag.get("star", {})
    star_norms = star.get("frobenius_l2_by_domain", [])
    star_type = "low_rank_modulation" if arm == D2 else "slot_weight"
    require(len(domains) == len(star_norms) == 3 and star.get("type") == star_type
            and all(valid_norm(value) for value in star_norms)
            and all(row.get("domain") == d and valid_norm(row.get("l2")) for d, row in enumerate(domains)),
            f"{tag}: incomplete domain embedding or STAR diagnostics")
    groups = diag.get("embedding_groups", {})
    require(set(groups) == {"d1_high_frequency", "d2_exclusive", "d2_low_frequency"},
            f"{tag}: incomplete embedding diagnostic groups")
    for name, group in groups.items():
        fields = group.get("fields", [])
        require(valid_group_stats(group) and len(fields) == 33, f"{tag}: invalid {name} embedding summary")
        for index, field in enumerate(fields):
            vocab = field.get("vocab_size")
            oov = field.get("oov_by_domain", [])
            require(valid_group_stats(field) and field.get("index") == index
                    and isinstance(field.get("field"), str) and field["field"]
                    and type(vocab) is int and vocab > field["count"]
                    and isinstance(oov, list) and len(oov) == 3 and all(type(n) is int and n >= 0 for n in oov),
                    f"{tag}: invalid {name} embedding statistics for field {index}")
        require(group["count"] == sum(field["count"] for field in fields),
                f"{tag}: inconsistent {name} embedding count")


def historical(arm, seed):
    require(arm in REF_READOUTS and seed in SEEDS, f"Unregistered reference {arm}/s{seed}")
    if arm == WD:
        experiment, commit = "kuairand_step2_20261207", EXP086
    else:
        experiment, commit = "kuairand_diagnosis_20261205", EXP085
    relative = Path("research_report") / experiment / "runs" / arm / f"s{seed}" / "attempt1"
    hashes = {}
    for name in FILES:
        relfile = relative / name
        frozen = subprocess.check_output(["git", "cat-file", "blob", f"{commit}:{relfile}"], cwd=REPO)
        hashes[name] = previous.sha256(REPO / relfile)
        require(hashes[name] == hashlib.sha256(frozen).hexdigest(), f"Historical blob differs: {relfile}")
    receipt, groups = validate_run(REPO / relative, arm, seed)
    record = {k: receipt[k] for k in IDENTITY}
    record.update(commit=commit, directory=str(relative), files_sha256=hashes, readouts=list(REF_READOUTS[arm]),
                  row_order_hashes=[r["row_order_hash"] for r in groups[FAST]],
                  selected={name: receipt["selected"][name] for name in REF_READOUTS[arm]})
    return record, {name: groups[name] for name in REF_READOUTS[arm]}


def all_references():
    records, groups = {}, {}
    for arm in REF_READOUTS:
        records[arm] = {}
        for seed in SEEDS:
            record, by_readout = historical(arm, seed)
            records[arm][str(seed)] = record
            groups[arm, seed] = by_readout
    for seed in SEEDS:
        baseline = records[WD][str(seed)]
        for arm in (A1, A2):
            require(records[arm][str(seed)]["row_order_hashes"] == baseline["row_order_hashes"],
                    f"Frozen same-seed order differs: {arm}/s{seed}")
    return dict(test_access_count=0, references=records), groups


def load_reference(path, ref_arm, seed):
    """Worker preflight: authenticate the requested manifest record and its frozen CSV."""
    expected, _ = historical(ref_arm, seed)
    document = previous.read_json(Path(path))
    require(document["test_access_count"] == 0 and document["references"][ref_arm][str(seed)] == expected,
            f"Reference manifest differs: {ref_arm}/s{seed}")
    return expected


def one_attempt(runs, arm, seed):
    receipts = sorted((runs / arm / f"s{seed}").glob("attempt*/_SUCCESS.json"))
    require(len(receipts) == 1, f"{arm}/s{seed}: expected one completion receipt, found {len(receipts)}")
    return receipts[0].parent


def endpoint_rows(groups):
    rows = []
    for (arm, seed), by_readout in groups.items():
        for name, epochs in by_readout.items():
            for endpoint, r in (("peak", choose(epochs)), ("e50", epochs[-1])):
                rows.append(dict(arm=arm, seed=seed, readout=name, endpoint=endpoint,
                                 **{k: r[k] for k in ("trajectory_id", "epoch", "model_hash", *METRICS, *COUNTS)}))
    return rows


def pairs(endpoints, arms, seeds):
    index = {(r["arm"], r["seed"], r["readout"], r["endpoint"]): r for r in endpoints}
    require(len(endpoints) == len(index), "Repeated endpoint identity")
    rows = []
    for arm in arms:
        for seed in seeds:
            for name in READOUTS:
                for point in ("peak", "e50"):
                    ck = (arm, seed, name, point)
                    rk = (BASE[arm], seed, name, point)
                    require(ck in index and rk in index, f"Unmatched pair: {ck} with {rk}")
                    c, r = index[ck], index[rk]
                    rows.append(dict(arm=arm, reference_arm=BASE[arm], seed=seed, readout=name,
                                     endpoint=point, epoch=c["epoch"], reference_epoch=r["epoch"],
                                     trajectory_id=c["trajectory_id"], reference_trajectory_id=r["trajectory_id"],
                                     candidate_macro_auc=Decimal(str(c["macro_auc"])),
                                     **{f"delta_{k}": Decimal(str(c[k])) - Decimal(str(r[k])) for k in METRICS}))
    return rows


def paired_summary(paired, arms, seeds):
    rows = []
    for arm in arms:
        for name in READOUTS:
            for endpoint in ("peak", "e50"):
                group = [r for r in paired if (r["arm"], r["readout"], r["endpoint"]) == (arm, name, endpoint)]
                require(tuple(r["seed"] for r in group) == tuple(seeds), f"{arm}: incomplete {name}/{endpoint}")
                for field in METRICS:
                    values = [r[f"delta_{field}"] for r in group]
                    rows.append(dict(arm=arm, reference_arm=BASE[arm], readout=name, endpoint=endpoint, metric=field,
                                     seeds=",".join(str(s) for s in seeds), n=len(values), mean=mean(values),
                                     sample_sd=stdev(values), minimum=min(values), maximum=max(values),
                                     positive=sum(x > 0 for x in values), negative=sum(x < 0 for x in values),
                                     zero=sum(x == 0 for x in values)))
    return rows


def stage_summary(rows, arms, seeds):
    summaries = []
    for arm in arms:
        fast = [r for r in rows if r["arm"] == arm and r["readout"] == FAST]
        peak = sorted((r for r in fast if r["endpoint"] == "peak"), key=lambda r: r["seed"])
        end = sorted((r for r in fast if r["endpoint"] == "e50"), key=lambda r: r["seed"])
        require(all(tuple(r["seed"] for r in group) == tuple(seeds) for group in (peak, end)),
                f"{arm}: incomplete or repeated stage pairing")
        result = dict(arm=arm, reference_arm=BASE[arm], seeds=list(seeds), n=len(peak),
                      e50_macro_auc=mean(r["candidate_macro_auc"] for r in end))
        for field in ("domain1_macro_auc", "domain2_macro_auc", "macro_logloss", "macro_auc"):
            vals = [r[f"delta_{field}"] for r in peak]
            label = {"domain1_macro_auc": "d1", "domain2_macro_auc": "d2"}.get(field, field)
            result.update({f"{label}_mean": mean(vals), f"{label}_sd": stdev(vals),
                           f"{label}_min": min(vals), f"{label}_max": max(vals),
                           f"{label}_positive": sum(x > 0 for x in vals), f"{label}_negative": sum(x < 0 for x in vals),
                           f"{label}_zero": sum(x == 0 for x in vals)})
        summaries.append(result)
    return summaries


def decision(summaries, stage, arms):
    seeds = A_SEEDS if stage == "1a" else SEEDS
    require(tuple(r["arm"] for r in summaries) == tuple(ARMS if stage == "1a" else arms)
            and all(r["seeds"] == list(seeds) for r in summaries), "Incomplete stage coverage")
    need = 3 if stage == "1a" else 4
    passed, reasons = [], {}
    for r in summaries:
        arm = r["arm"]
        m3 = arm in (D1, D2, D3)
        effect = r["d2_mean"] if m3 else -r["d2_mean"]
        direction = r["d2_positive"] if m3 else r["d2_negative"]
        failures = []
        if effect < Decimal(".0025"):
            failures.append("opposite_d2_mean_direction" if effect < 0 else "d2_mean_below_magnitude_threshold")
        if direction < need:
            failures.append("insufficient_matching_seed_directions")
        if m3 and r["d1_mean"] < Decimal("-.0010"):
            failures.append("d1_cost_exceeds_threshold")
        if arm == D1 and r["e50_macro_auc"] < Decimal(".690"):
            failures.append("d1_arm_e50_macro_below_threshold")
        reasons[arm] = failures
        if not failures:
            passed.append(arm)
    all_near_zero = stage == "1a" and all(abs(r["d2_mean"]) < Decimal(".0015") for r in summaries)
    result = dict(stage=stage, matching_complete=True, test_access_count=0, reasons=reasons)
    if stage == "1a":
        result.update(eligible_arms=passed, add_seeds=list(B_SEEDS), mode4=all_near_zero,
                      status="supplement" if passed else "all_near_zero" if all_near_zero else "no_arm_qualifies",
                      followup_triggers=dict(adamw_frequency_aware_wd=D1 in passed,
                                             combined_d2_d3_five_seeds=D2 in passed and D3 in passed,
                                             bce_scale_layernorm_initialization_diagnostic=all_near_zero))
    else:
        result.update(screened_arms=list(arms), confirmed_arms=passed, phase2_gate_met=bool(passed),
                      unconfirmed_arms=[arm for arm in arms if arm not in passed],
                      status="confirmed" if passed else "unconfirmed" if arms else "no_screened_arms")
    return result


def checked_candidates(report, records, manifest_hash, arms, seeds):
    from . import worker
    groups = {}
    expected_sources = {}
    for arm in arms:
        hg = arm in (D4, D5)
        if hg not in expected_sources:
            expected_sources[hg] = worker.verify_sources(report / "reference_manifest.json", hg)
        for seed in seeds:
            attempt = one_attempt(report / "runs", arm, seed)
            ref = dict(records[BASE[arm]][str(seed)], manifest_sha256=manifest_hash)
            _, groups[arm, seed] = validate_run(attempt, arm, seed, reference=ref, sources=expected_sources[hg])
    return groups


def write_rows(path, rows, empty_fields):
    if rows:
        previous.write_csv(path, rows)
    else:
        with path.open("w", newline="") as handle:
            csv.DictWriter(handle, fieldnames=empty_fields).writeheader()


def stage_products(report, stage, groups, arms, seeds):
    endpoints = endpoint_rows({k: v for k, v in groups.items() if k[1] in seeds and (k[0] in REF_READOUTS or k[0] in arms)})
    paired = pairs(endpoints, arms, seeds)
    summary = stage_summary(paired, arms, seeds)
    ruling = decision(summary, stage, arms)
    folder = report / "tables" / f"stage{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    previous.write_csv(folder / "endpoints.csv", endpoints)
    pair_fields = ("arm", "reference_arm", "seed", "readout", "endpoint", "epoch", "reference_epoch",
                   "trajectory_id", "reference_trajectory_id", "candidate_macro_auc", *(f"delta_{k}" for k in METRICS))
    write_rows(folder / "paired.csv", paired, pair_fields)
    write_rows(folder / "paired_summary.csv", paired_summary(paired, arms, seeds),
               ("arm", "reference_arm", "readout", "endpoint", "metric", "seeds", "n", "mean", "sample_sd",
                "minimum", "maximum", "positive", "negative", "zero"))
    write_rows(folder / "fast_gate_summary.csv", summary, ("arm", "reference_arm", "seeds", "n", "e50_macro_auc",
               *(f"{metric}_{stat}" for metric in ("d1", "d2", "macro_logloss", "macro_auc")
                 for stat in ("mean", "sd", "min", "max", "positive", "negative", "zero"))))
    if stage == "1b":
        write_rows(folder / "additional_seed_pairs.csv", [row for row in paired if row["seed"] in B_SEEDS], pair_fields)
    atomic_json(folder / "ruling.json", ruling)
    return ruling


def build(report, stage):
    refpath = report / "reference_manifest.json"
    document, groups = all_references()
    if stage == "references":
        atomic_json(refpath, document)
        return refpath
    require(previous.read_json(refpath) == document, "Reference manifest differs from frozen trajectories")
    digest_value = previous.sha256(refpath)
    records = document["references"]
    groups.update(checked_candidates(report, records, digest_value, ARMS, A_SEEDS))
    first = stage_products(report, "1a", groups, ARMS, A_SEEDS)
    if stage == "1b":
        arms = first["eligible_arms"]
        groups.update(checked_candidates(report, records, digest_value, arms, B_SEEDS))
        stage_products(report, "1b", groups, arms, SEEDS)
    return report / "tables" / f"stage{stage}" / "ruling.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("references", "1a", "1b"), required=True)
    parser.add_argument("--report-root", type=Path, default=REPORT)
    args = parser.parse_args()
    print(build(args.report_root, args.stage))


if __name__ == "__main__":
    main()
