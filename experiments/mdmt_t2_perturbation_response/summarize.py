"""Verified Validation aggregation and preregistered selection for Track 2."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from itertools import product

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.mdmt_t2_perturbation_response"

ROOT = Path(__file__).resolve().parents[2]
TRACK_ROOT = Path("/home_new/xzf/mdmt_4track_20261221/tracks/track2")
CONTROL = TRACK_ROOT.parents[1] / "control"
TABLES = ROOT / "research_report/26-12-20/tables"
STUDY = "mdmt_4track_20261221"
TRACK = "T2"
PROTOCOL = "v1.0-20261221"
MAIN_SHA = "804739550a309f84c825854ece26a265cfe4e613"
PROFILES = ("ML_A00", "KR_R5")
DATASETS = dict(zip(PROFILES, ("movielens", "kuairand"), strict=True))
SEEDS = tuple(range(2022, 2027))
SCREEN_ARMS = ("P_PLUS", "P_MINUS")
CONTROL_ARMS = ("CURRENT", "SHUFFLE", "POOL")
FORMAL_ARMS = ("P", "C", *CONTROL_ARMS)
READOUTS = ("online", "ema_fast", "ema_teacher")
FAST = "ema_fast"
ANCHORS = {"ML_A00": "A2_LAM_UP", "KR_R5": "A2_BASE"}
MATCHED_A5 = {"ML_A00": "A5_LAM_UP", "KR_R5": "A5_BASE"}
CELLS = tuple(f"d{d}t{t}" for d, t in product(range(3), range(2)))
SCOPES = ("macro", *CELLS, *(f"domain{d}_macro" for d in range(3)),
          "task0_macro", "task1_macro", "task0_pooled", "task1_pooled")
METRICS = tuple(f"{scope}_{metric}" for scope in SCOPES for metric in ("auc", "logloss")) + (
    "sample_weighted_cell_auc", "pooled_task_mean_auc", "sample_weighted_cell_logloss",
    "pooled_logloss", "worst_cell_auc")
COUNTS = tuple(f"{cell}_{name}" for cell in CELLS for name in ("n", "positives", "negative"))
T5 = 2.7764451052
STAGE2B_APPROVAL_SHA = "e6efe1d4b734db2e399ee8642e0ce40716f654c0daf753a1adf32a8b56c758e1"
STAGE2A_VERIFICATION_SHA = "5d02cd97871dfabbf852127bbc1072009041b530f38b4dfdb3e6639e3d3ed1a2"
STAGE2A_SUMMARY_SHA = "ee9a64be6f13ea01d0f64b2a0665ed0ef953eef7b0bae32bc3a14b59ff8a1e52"
STAGE2A_SOURCE_HASH = "20a19f69ba31d947bbf9cea8f5ea152111579ca0a86702ec01501912e058e6ae"
STAGE2A_ARCHIVE_SHA = "f192a1620cbc006c35aa6f847ce5490f001cfd0032a0c2246d0680c37fe1f52b"
STAGE2B_ROUND = "r003_ef6511"
PROMOTED_KEY = ("formal", "KR_R5", "P", 2022)
TRANSITION_KEY = ("screen", "KR_R5", "P_MINUS", 2022)
RECEIPT_FILES = {"receipt": "complete.json", "manifest": "run_manifest.json", "epoch_log": "epochs.jsonl"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def canonical_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def strict_json(text):
    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=reject_constant)


def read_json(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, writer, *, exclusive=False, readonly=False):
    """Stage a fully flushed file and publish it atomically in its own directory."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        stage_path = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            if readonly:
                os.fchmod(stream.fileno(), 0o444)
            if exclusive:
                os.link(stage_path, path)
            else:
                os.replace(stage_path, path)
        finally:
            stage_path.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, data, *, exclusive=False, readonly=False):
    def writer(stream):
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    atomic_text(path, writer, exclusive=exclusive, readonly=readonly)


def write_csv(path, rows, *, exclusive=False):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    def writer(stream):
        table = csv.DictWriter(stream, fieldnames=columns)
        table.writeheader()
        for row in rows:
            table.writerow({key: json.dumps(value, sort_keys=True, allow_nan=False)
                            if isinstance(value, (dict, list, tuple)) else value
                            for key, value in row.items()})
    atomic_text(path, writer, exclusive=exclusive)


def validate_metrics(metrics):
    """Validate the native EXP094 flattened six-cell metrics."""
    require(set(metrics) == set(METRICS + COUNTS), "Missing or unexpected evaluation fields")
    require(all(type(value) in (int, float) and math.isfinite(value)
                for value in metrics.values()), "Nonfinite or invalid evaluation metric")
    for cell in CELLS:
        n, pos, neg = (metrics[f"{cell}_{field}"] for field in ("n", "positives", "negative"))
        require(all(int(x) == x and x > 0 for x in (n, pos, neg)) and pos + neg == n,
                f"Invalid six-cell support: {cell}")
    for d in range(3):
        require(metrics[f"d{d}t0_n"] == metrics[f"d{d}t1_n"], "Task population differs")
    for field in METRICS:
        require(0 <= metrics[field] and (not field.endswith("auc") or metrics[field] <= 1),
                f"Invalid metric: {field}")
    for metric in ("auc", "logloss"):
        cells = [metrics[f"{cell}_{metric}"] for cell in CELLS]
        require(math.isclose(metrics[f"macro_{metric}"], statistics.mean(cells), abs_tol=1e-12, rel_tol=0),
                f"Macro {metric} disagrees with equal-weight six-cell mean")
        for d in range(3):
            require(math.isclose(metrics[f"domain{d}_macro_{metric}"], statistics.mean(cells[2*d:2*d+2]),
                                 abs_tol=1e-12, rel_tol=0), f"Domain {d} {metric} disagrees with cells")
        for t in range(2):
            require(math.isclose(metrics[f"task{t}_macro_{metric}"], statistics.mean(cells[t::2]),
                                 abs_tol=1e-12, rel_tol=0), f"Task {t} {metric} disagrees with cells")
        population = [metrics[f"{cell}_n"] for cell in CELLS]
        weighted = math.fsum(n * value for n, value in zip(population, cells, strict=True))/sum(population)
        require(math.isclose(metrics[f"sample_weighted_cell_{metric}"], weighted, abs_tol=1e-12, rel_tol=0),
                f"Traffic {metric} disagrees with support-weighted cell mean")
    require(metrics["worst_cell_auc"] == min(metrics[f"{cell}_auc"] for cell in CELLS),
            "Worst-cell AUC disagrees with six cells")
    return metrics


def select_epoch(epochs, role=FAST, *, digest=None):
    """Earliest strict maximum in a contiguous epoch sequence; never tie-break by LL."""
    require(role in READOUTS and bool(epochs), "Missing epochs or unknown readout")
    require([row["epoch"] for row in epochs] == list(range(1, len(epochs) + 1)),
            "Evaluation epochs must be contiguous, increasing and unique")
    endpoint = None
    orders = []
    for row in epochs:
        orders.append(row["train"]["row_order_hash"])
        evaluation = row["evaluations"][role]
        model_hash = evaluation["model_hash"]
        require(re.fullmatch(r"[0-9a-f]{64}", model_hash) is not None, "Malformed model hash")
        metrics = validate_metrics({key: value for key, value in evaluation.items() if key != "model_hash"})
        if endpoint is None or metrics["macro_auc"] > endpoint["metrics"]["macro_auc"]:
            endpoint = dict(readout=role, selected_epoch=row["epoch"], selected_model_hash=model_hash,
                            metrics=metrics, component_roles=[role], component_hashes=[model_hash],
                            selected_prefix_digest=(digest or canonical_hash)(orders),
                            evaluation_kernel=row["evaluation_kernel"])
    return endpoint


def select_sign(screen_results):
    """Choose one sign solely from the two full seed-2022 screen endpoints."""
    require(set(screen_results) == set(SCREEN_ARMS), "Both screening signs required")
    for metrics in screen_results.values():
        validate_metrics(metrics)
    return min(SCREEN_ARMS, key=lambda arm: (-screen_results[arm]["macro_auc"],
                                             screen_results[arm]["macro_logloss"], SCREEN_ARMS.index(arm)))


def rank_configs(results, order):
    require(set(results) <= set(order) and bool(results), "Unknown or missing configuration")
    ranking = []
    for arm in order:
        if arm not in results:
            continue
        by_seed = results[arm]
        require(set(by_seed) == set(SEEDS), f"Five independent seeds required: {arm}")
        for metrics in by_seed.values():
            validate_metrics(metrics)
        ranking.append(dict(arm=arm, macro_auc=math.fsum(by_seed[s]["macro_auc"] for s in SEEDS)/len(SEEDS),
                            macro_logloss=math.fsum(by_seed[s]["macro_logloss"] for s in SEEDS)/len(SEEDS)))
    return sorted(ranking, key=lambda row: (-row["macro_auc"], row["macro_logloss"], order.index(row["arm"])))


def paired_statistics(values, metric):
    require(len(values) == len(SEEDS), "Formal statistics require five matched seeds")
    average = statistics.mean(values)
    sd = statistics.stdev(values)
    radius = T5 * sd / math.sqrt(5)
    wins = sum(value < 0 if metric.endswith("logloss") else value > 0 for value in values)
    ties = sum(value == 0 for value in values)
    return dict(n=5, mean=average, sd=sd, ci95_low=average-radius, ci95_high=average+radius,
                wins=wins, ties=ties, losses=5-wins-ties)


def performance_gate(candidate, reference):
    require(set(candidate) == set(reference) == set(SEEDS), "Incomplete five-seed gate")
    for metrics in (*candidate.values(), *reference.values()):
        validate_metrics(metrics)
    differences = [candidate[s]["macro_auc"] - reference[s]["macro_auc"] for s in SEEDS]
    stats = paired_statistics(differences, "macro_auc")
    cell_means = {cell: statistics.mean(candidate[s][f"{cell}_auc"] - reference[s][f"{cell}_auc"]
                                       for s in SEEDS) for cell in CELLS}
    return dict(passed=stats["mean"] >= .001 and stats["wins"] >= 4 and min(cell_means.values()) >= -.001,
                macro_auc=stats, seed_deltas=dict(zip(map(str, SEEDS), differences, strict=True)),
                cell_mean_auc_delta=cell_means,
                below_cell_floor=[cell for cell, value in cell_means.items() if value < -.001])


@dataclass
class RunRecord:
    path: Path
    manifest: dict
    epochs: list
    complete: dict
    receipt_sha256: str | None = None
    promotion: dict | None = None

    @property
    def endpoint(self):
        return self.complete["selected"][FAST]

    @property
    def metrics(self):
        return self.endpoint["metrics"]

    @property
    def physical_key(self):
        return tuple(self.manifest[name] for name in ("phase", "profile", "arm", "seed"))

    @property
    def key(self):
        return PROMOTED_KEY if self.promotion is not None else self.physical_key


def _validated_key(phase, profile, arm, seed):
    require(profile in PROFILES and type(seed) is int, "Unregistered profile/seed")
    require((phase == "screen" and arm in SCREEN_ARMS and seed == 2022) or
            (phase == "formal" and arm in FORMAL_ARMS and seed in SEEDS), "Unregistered run key")
    return phase, profile, arm, seed


def _settings(family, variant, sign):
    return dict(t2_family=family, t2_variant=variant, t2_sign=sign, t2_alpha=.5)


def _screen_settings(arm):
    return _settings("P", "HIST", 1 if arm == "P_PLUS" else -1)


def stage2b_approval(track_root):
    """Verify the future supervisor's scoped execution handoff, separately from 2A source pins."""
    path = Path(track_root) / "handoff/stage2b_execute_spec.json"
    require(path.is_file() and path.resolve() == path, "Missing Stage 2B supervisor execution approval")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == STAGE2B_APPROVAL_SHA, "Stage 2B approval pin differs")
    document = strict_json(data.decode("utf-8"))
    identity = document.get("idempotency_key", "")
    require(document.get("workflow_stage") == "execute" and document.get("task_type") == "gpu_experiment"
            and isinstance(identity, str)
            and re.fullmatch(r"mdmt_4track_20261221_t2_stage2b_v[1-9][0-9]*", identity),
            "Stage 2B approval has an incorrect study, track, stage, or execution scope")
    fields = [document.get(name, "") for name in ("macro_blueprint", "research_question_and_goal", "scope_priority_budget")]
    require(all(isinstance(value, str) for value in fields), "Invalid Stage 2B scope fields")
    scope = " ".join(fields).casefold()
    require("kr_r5" in scope and "formal" in scope and "validation" in scope,
            "Stage 2B approval must explicitly authorize KR_R5 formal Validation execution")
    return hashlib.sha256(data).hexdigest()


def _pinned_file(path, expected):
    path = Path(path)
    require(path.resolve() == path and path.is_file() and sha_file(path) == expected,
            f"Missing or changed sealed file: {path}")
    return path


def _pinned_json(path, expected):
    return read_json(_pinned_file(path, expected))


def _launch_path(track_root, key, launch, *, verify_files=True):
    """Require the exact physical directory and three independently sealed file identities."""
    phase, profile, arm, seed = key
    require(launch["key"] == list(key), f"Sealed launch key differs: {key}")
    path = Path(launch["receipt"]["path"]).parent
    require(path.parent == track_root / "output" / phase / profile / arm / f"s{seed}"
            and re.fullmatch(r"attempt[1-9]\d*", path.name), f"Sealed launch path differs: {key}")
    for field, name in RECEIPT_FILES.items():
        identity = launch[field]
        require(set(identity) == {"path", "sha256"} and identity["path"] == str(path / name)
                and re.fullmatch(r"[0-9a-f]{64}", identity["sha256"]), f"Sealed file identity differs: {key}/{field}")
        if verify_files:
            _pinned_file(path / name, identity["sha256"])
    return path


def _review_identity(review, old_sources, sources, source_digest, package_dir, approval_sha):
    """Check the externally sealed authority for precisely the two reviewed changes."""
    require(set(review) == {"study_id", "track_id", "round_id", "stage2b_approval_sha256", "verdict",
                            "coder_id", "reviewer_id", "old_source_hash", "current_source_hash",
                            "changed_sources", "legacy_screen_transition", "review_report_sha256"},
            "Unexpected Stage 2B review schema")
    require(review["study_id"] == STUDY and review["track_id"] == TRACK
            and review["round_id"] == STAGE2B_ROUND and review["stage2b_approval_sha256"] == approval_sha
            and review["verdict"] == "PASS" and review["coder_id"] == "/root/s2b_identity_coder"
            and isinstance(review["reviewer_id"], str) and review["reviewer_id"].startswith("/root/")
            and review["reviewer_id"] != review["coder_id"]
            and review["old_source_hash"] == source_digest(old_sources) == STAGE2A_SOURCE_HASH
            and review["current_source_hash"] == source_digest(sources),
            "Stage 2B independent review identity differs")
    require(set(sources) == set(old_sources), "Current source key set differs from Stage 2A")
    changed = {name: dict(old_sha256=old_sources[name], current_sha256=sources[name])
               for name in old_sources if old_sources[name] != sources[name]}
    allowed = {str(package_dir / name) for name in ("summarize.py", "train.py")}
    require(set(changed) == allowed and review["changed_sources"] == changed,
            "Current changes exceed the two reviewed execution files")


def _source_bridge(track_root, sources):
    """Authenticate the original reviewed source and the single, sealed Stage 2B transition."""
    from . import provenance as p
    track_root = Path(track_root)
    approval_sha = stage2b_approval(track_root)
    output = track_root / "output"
    archive = output / "archive/r002_59dad2"
    verification = _pinned_json(output / "stage2a_verification.json", STAGE2A_VERIFICATION_SHA)
    summary = _pinned_json(output / "stage2a_summary.json", STAGE2A_SUMMARY_SHA)
    manifest = _pinned_json(archive / "manifest.json", STAGE2A_ARCHIVE_SHA)
    old_sources = summary["code_sources"]
    require(p.digest(old_sources) == verification["source_hash"] == manifest["source_hash"] == STAGE2A_SOURCE_HASH
            and verification["summary"] == dict(path=str(output / "stage2a_summary.json"), sha256=STAGE2A_SUMMARY_SHA)
            and manifest["physical_successes"] == 28 and manifest["physical_failures"] == 1
            and verification["round_id"] == manifest["round_id"] == "r002_59dad2",
            "Stage 2A archived identity differs")
    archived = {item["original"]: item for item in manifest["files"]}
    require(len(archived) == len(manifest["files"]), "Duplicate archive membership")

    def check_archive(original, relative, expected, *, check_original=True):
        item = archived[str(original)]
        require(item["archived"] == str(archive / relative) and item["sha256"] == expected,
                f"Archived identity differs: {original}")
        _pinned_file(archive / relative, expected)
        if check_original:
            _pinned_file(original, expected)

    for filename, expected in (("stage2a_verification.json", STAGE2A_VERIFICATION_SHA),
                               ("stage2a_summary.json", STAGE2A_SUMMARY_SHA)):
        check_archive(output / filename, filename, expected)
    for name, expected in verification["tables"].items():
        check_archive(output / f"{name}.csv", f"{name}.csv", expected)
    require(verification["tables"] == summary["table_sha256"] and len(verification["tables"]) == 16,
            "Stage 2A table pin set differs")
    failure_log = output / "failures.jsonl"
    check_archive(failure_log, failure_log.name, archived[str(failure_log)]["sha256"])
    legacy_review = output / "IMPLEMENTATION_REVIEW.md"
    require(verification["review"]["path"] == str(legacy_review), "Stage 2A review path differs")
    check_archive(legacy_review, legacy_review.name, verification["review"]["sha256"])
    require("**Verdict**  PASS" in legacy_review.read_text(encoding="utf-8"), "Stage 2A review verdict differs")
    parity_path = output / "parity_check.json"
    require(verification["parity"]["path"] == str(parity_path), "Stage 2A parity path differs")
    check_archive(parity_path, parity_path.name, verification["parity"]["sha256"])
    for name in ("cpu", *PROFILES):
        acceptance = summary["acceptance"][name]
        path = output / "checks" / f"{name}.json"
        require(acceptance["path"] == str(path) and acceptance["passed"] is True
                and acceptance["source_hash"] == STAGE2A_SOURCE_HASH, f"Stage 2A acceptance identity differs: {name}")
        _pinned_file(path, acceptance["sha256"])
    for source, expected in old_sources.items():
        path = Path(source)
        if path.parent == p.HERE:
            check_archive(path, f"source/{path.name}", expected, check_original=False)

    interrupted = output / "screen/KR_R5/P_MINUS/s2022/attempt1"
    require(not (interrupted / "complete.json").exists(), "Interrupted legacy screen cannot be complete")
    for filename in ("FAILED.json", "epochs.jsonl", "run_manifest.json", "run.log"):
        original = interrupted / filename
        check_archive(original, f"interrupted_screen/{filename}", archived[str(original)]["sha256"])

    review_path = output / "STAGE2B_EXECUTION_REVIEW.json"
    require(review_path.resolve() == review_path and review_path.is_file()
            and review_path.stat().st_mode & 0o222 == 0, "Stage 2B execution review must be published read-only")
    review_bytes = review_path.read_bytes()
    review_sha = hashlib.sha256(review_bytes).hexdigest()
    review = strict_json(review_bytes.decode("utf-8"))
    _review_identity(review, old_sources, sources, p.digest, p.HERE, approval_sha)
    _pinned_file(output / "IMPLEMENTATION_REVIEW_STAGE2B.md", review["review_report_sha256"])

    legacy = {}
    for launch in verification["successful_launches"]:
        key = _validated_key(*launch["key"])
        require(launch["exit_code"] == 0 and key not in legacy, f"Invalid or duplicate Stage 2A launch: {key}")
        _launch_path(track_root, key, launch, verify_files=False)
        legacy[key] = launch
    original_keys = {("formal", "ML_A00", arm, seed) for arm in FORMAL_ARMS for seed in SEEDS}
    original_keys |= {("screen", profile, arm, 2022) for profile in PROFILES for arm in SCREEN_ARMS}
    original_keys.remove(TRANSITION_KEY)
    require(set(legacy) == original_keys and len(legacy) == 28, "Stage 2A verified physical roster differs")
    transition = review["legacy_screen_transition"]
    require(set(transition) == {"key", *RECEIPT_FILES}, "Invalid legacy transition schema")
    transition_path = _launch_path(track_root, TRANSITION_KEY, transition)
    require(transition_path == interrupted.parent / "attempt2", "Only KR P_MINUS attempt2 may transition")
    legacy[TRANSITION_KEY] = transition
    return dict(old_sources=old_sources, legacy=legacy, review=review, review_sha256=review_sha)


def parity_sources(track_root, sources):
    """Reuse the pinned original parity evidence only through the approved execution bridge."""
    return _source_bridge(track_root, sources)["old_sources"]


def _read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


@cache
def historical_refs(track_root=TRACK_ROOT):
    """Use only pinned EXP094 Validation evidence and the shared reference manifest."""
    track_root = Path(track_root)
    preflight = read_json(track_root / "output/preflight_stage1.json")
    ref_path = CONTROL / "reference_manifest.json"
    manifest_path = TABLES / "TABLE_MANIFEST.json"
    for path in (ref_path, manifest_path):
        require(sha_file(path) == preflight["inputs_sha256"][str(path)], f"Pinned reference changed: {path}")
    reference = read_json(ref_path)
    require(reference["study_id"] == STUDY and reference["main_sha"] == MAIN_SHA
            and reference["protocol_version"] == PROTOCOL and tuple(reference["seeds"]) == SEEDS,
            "Shared reference manifest identity differs")
    table_manifest = {item["filename"]: item for item in read_json(manifest_path)["tables"]}
    files = ("validation_selected.csv", "validation_epochs.csv", "trajectory_costs.csv", "train_dose.csv.gz")
    for name in files:
        require(sha_file(TABLES / name) == table_manifest[name]["sha256"] ==
                preflight["exp094_validation"]["sources"][name], f"Pinned table changed: {name}")
    selected, epochs = {}, {}
    for row in _read_csv(TABLES / "validation_epochs.csv"):
        profile, arm = row["profile"], row["arm_variant"]
        if profile not in PROFILES or arm not in reference["reusable_exp094_baselines"][profile]:
            continue
        require(row["split"] == "validation" and int(row["test_access_count"]) == 0,
                "Unexpected historical evaluation split")
        key = (profile, arm, int(row["seed"]), row["readout"])
        epoch = int(row["epoch"])
        trajectory = epochs.setdefault(key, {})
        require(epoch not in trajectory, "Duplicate historical epoch")
        trajectory[epoch] = row
    for row in _read_csv(TABLES / "validation_selected.csv"):
        profile, arm = row["profile"], row["arm_variant"]
        if profile not in PROFILES or arm not in reference["reusable_exp094_baselines"][profile]:
            continue
        key = (profile, arm, int(row["seed"]), row["readout"])
        require(row["split"] == "validation" and int(row["test_access_count"]) == 0 and key not in selected,
                "Unexpected or duplicate historical selection")
        trajectory = epochs[key]
        require(set(trajectory) == set(range(1, 51)), "Incomplete historical trajectory")
        best = max(range(1, 51), key=lambda epoch: float(trajectory[epoch]["macro_auc"]))
        metric_row = trajectory[best]
        require(best == int(row["selected_epoch"]) == int(row["epoch"])
                and row["selected_model_hash"] == row["model_hash"] == metric_row["model_hash"]
                and all(float(row[metric]) == float(metric_row[metric]) for metric in METRICS + COUNTS),
                f"Historical selection differs from earliest peak: {key}")
        validate_metrics(_csv_metrics(row))
        selected[key] = row
    for profile in PROFILES:
        for arm, item in reference["reusable_exp094_baselines"][profile].items():
            for seed in SEEDS:
                row = selected[profile, arm, seed, FAST]
                require(item["validation_per_seed_epoch"][str(seed)] == int(row["selected_epoch"])
                        and item["validation_per_seed_model_hash"][str(seed)] == row["selected_model_hash"]
                        and abs(item["validation_per_seed_auc"][str(seed)] - float(row["macro_auc"])) < 1e-15
                        and abs(item["validation_per_seed_logloss"][str(seed)] - float(row["macro_logloss"])) < 1e-15,
                        "Shared reference endpoint differs from pinned EXP094 table")
    return dict(selected=selected, epochs=epochs, reference=reference, preflight=preflight,
                source_hashes={str(TABLES / name): table_manifest[name]["sha256"] for name in files}
                | {str(ref_path): sha_file(ref_path), str(manifest_path): sha_file(manifest_path)})


def _csv_metrics(row):
    return {field: int(float(row[field])) if field in COUNTS else float(row[field])
            for field in METRICS + COUNTS}


def _baseline_group(refs, profile, arm):
    return {seed: _csv_metrics(refs["selected"][profile, arm, seed, FAST]) for seed in SEEDS}


def verify_run(path, key, refs, sources):
    """Authenticate a complete attempt from manifest, raw epoch log and completion receipt."""
    from . import provenance as p
    path = Path(path)
    phase, profile, arm, seed = _validated_key(*key)
    require(key != PROMOTED_KEY, "Physical KR formal P 2022 is prohibited")
    manifest_path = path / "run_manifest.json"
    epochs_path = path / "epochs.jsonl"
    complete_path = path / "complete.json"
    require(path.resolve() == path and all(f.resolve() == f for f in (manifest_path, epochs_path, complete_path)),
            f"Unexpected symlink in receipt path: {path}")
    require(not (path / "FAILED.json").exists(), f"Failed and complete attempt: {path}")
    manifest = read_json(manifest_path)
    complete_bytes = complete_path.read_bytes()
    complete = strict_json(complete_bytes.decode("utf-8"))
    identity = dict(phase=phase, profile=profile, arm=arm, seed=seed, key=[profile, arm, seed],
                    split="validation", saved_weights=0, test_access_count=0, study_id=STUDY,
                    track_id=TRACK, protocol_version=PROTOCOL, git_head=MAIN_SHA)
    require(all(manifest[name] == value and complete[name] == value for name, value in identity.items()),
            f"Run identity differs: {key}")
    require(manifest["stage"] in ("2A", "2B") and
            not (phase == "formal" and profile == "KR_R5" and manifest["stage"] != "2B"),
            f"Unapproved stage for trajectory: {key}")
    stage_hash = p.APPROVAL_SHA if manifest["stage"] == "2A" else stage2b_approval(p.TRACK_ROOT)
    require(manifest["stage_approval_sha256"] == stage_hash, "Run stage approval differs")
    require(complete["complete"] is True and complete["epochs"] == 50
            and complete["manifest_sha256"] == sha_file(manifest_path)
            and complete["epochs_sha256"] == sha_file(epochs_path), f"Incomplete or changed trajectory: {key}")
    require(manifest["trajectory_id"] == p.digest({name: manifest[name] for name in
            ("key", "phase", "config_hash", "source_hash", "data_hash")}),
            f"Trajectory identity differs: {key}")
    config = manifest["config"]
    settings = {field: config[field] for field in ("t2_family", "t2_variant", "t2_sign", "t2_alpha")}
    require(settings["t2_sign"] in (1, -1) and type(settings["t2_sign"]) is int
            and settings["t2_alpha"] == .5 and settings["t2_family"] in ("P", "C")
            and settings["t2_variant"] in ("HIST", *CONTROL_ARMS), "Unregistered intervention settings")
    require(config == p.make_config(profile, seed, settings), f"Native configuration differs: {key}")
    if phase == "screen":
        require(config == p.make_config(profile, seed, _screen_settings(arm)),
                f"Screen configuration differs: {key}")
    require(manifest["config_hash"] == p.digest(config)
            and manifest["source_hash"] == p.digest(sources) and manifest["sources"] == sources
            and manifest["data_hash"] == p.native.DATA_HASH[DATASETS[profile]]
            and manifest["init_hash"] == p.expected_init(profile, seed)
            and manifest["data_receipt"] == p.preflight()["datasets"][DATASETS[profile]]
            and manifest["runtime"] == p.runtime_identity()
            and manifest["design_sha256"] == p.DESIGN_SHA
            and manifest["preflight_sha256"] == p.PREFLIGHT_SHA
            and manifest["attempt"] == str(path),
            f"Source, configuration, data or initialization differs: {key}")
    require(all(complete[field] == value for field, value in manifest.items()),
            f"Completion identity differs from manifest: {key}")
    require((complete["screen_replay_verified"] is True) == (phase == "formal" and arm == "P" and seed == 2022),
            f"Development replay acceptance differs: {key}")
    with epochs_path.open(encoding="utf-8") as stream:
        epochs = [strict_json(line) for line in stream]
    require([row["epoch"] for row in epochs] == list(range(1, 51)), f"Invalid epoch sequence: {key}")
    ref = refs["epochs"]
    from experiments.va_hat_20261220.models import eval_kernel
    for row in epochs:
        epoch = row["epoch"]
        train = row["train"]
        reference = ref[profile, ANCHORS[profile], seed, FAST][epoch]
        require(row["test_access_count"] == row["saved_weights"] == 0
                and row["evaluation_kernel"] == eval_kernel(DATASETS[profile], epoch)
                and set(row["evaluations"]) == set(READOUTS)
                and train["row_order_hash"] == reference["row_order_hash"]
                and train["optimizer_steps"] == epoch * config["steps_per_epoch"]
                and train["updates"] == train["backward_calls"] == train["ema_fast_updates"]
                == train["ema_teacher_updates"] == config["steps_per_epoch"]
                and train["exposure_rows"] == config["train_rows"], f"Epoch training identity differs: {key}/E{epoch}")
        diagnostic = row["diagnostics"]
        steps = config["steps_per_epoch"] if epoch >= 4 else 0
        require(diagnostic["active_steps"] == steps and diagnostic["max_kl_residual_over_tolerance"] <= 1.0
                and 0 <= diagnostic["unit_steps"] <= steps and len(diagnostic["cells"]) == 7,
                f"Response audit completeness or KL mass differs: {key}/E{epoch}")
        require(diagnostic["cells"][0]["n"] == (2 * config["train_rows"] if steps else 0)
                and sum(cell["n"] for cell in diagnostic["cells"][1:]) == diagnostic["cells"][0]["n"],
                f"Response audit population differs: {key}/E{epoch}")
        if epoch <= 3:
            require(train["train_supervised_loss"] == float(reference["train_supervised_loss"]),
                    f"Clean warmup supervised loss differs: {key}/E{epoch}")
        for role in READOUTS:
            native = ref[profile, ANCHORS[profile], seed, role][epoch]
            evaluation = row["evaluations"][role]
            metrics = {f: v for f, v in evaluation.items() if f != "model_hash"}
            validate_metrics(metrics)
            require(all(metrics[field] == float(native[field]) for field in COUNTS),
                    f"Evaluation population differs: {key}/E{epoch}/{role}")
            if epoch <= 3:
                require(evaluation["model_hash"] == native["model_hash"] and metrics == _csv_metrics(native),
                        f"Clean warmup state differs: {key}/E{epoch}/{role}")
    orders = [row["train"]["row_order_hash"] for row in epochs]
    require(complete["row_order_digest"] == p.digest(orders)
            == p.expected_order(profile, seed)
            and complete["optimizer_steps"] == config["expected_updates"],
            f"Full trajectory order or budget differs: {key}")
    winners = {role: select_epoch(epochs, role, digest=p.digest) for role in READOUTS}
    require(winners == complete["selected"], f"Earliest-peak endpoint receipt differs: {key}")
    return RunRecord(path, manifest, epochs, complete, receipt_sha256=hashlib.sha256(complete_bytes).hexdigest())


def _attempt_paths(track_root, phase):
    phase_root = track_root / "output" / phase
    if not phase_root.exists():
        return
    require(phase_root.resolve() == phase_root and phase_root.is_dir(), "Unsafe phase directory")
    for profile in sorted(phase_root.iterdir()):
        require(profile.name in PROFILES and not profile.is_symlink() and profile.is_dir(),
                f"Unregistered profile directory: {profile}")
        for arm in sorted(profile.iterdir()):
            require(arm.name in (SCREEN_ARMS if phase == "screen" else FORMAL_ARMS)
                    and not arm.is_symlink() and arm.is_dir(), f"Unregistered arm directory: {arm}")
            for seed in sorted(arm.iterdir()):
                require(seed.name in (("s2022",) if phase == "screen" else tuple(f"s{s}" for s in SEEDS))
                        and not seed.is_symlink() and seed.is_dir(), f"Unregistered seed directory: {seed}")
                for attempt in sorted(seed.glob("attempt*")):
                    require(not attempt.is_symlink(), f"Unsafe attempt directory: {attempt}")
                    yield attempt


def _physical_proof(record):
    return dict(key=list(record.physical_key), path=str(record.path),
                trajectory_id=record.manifest["trajectory_id"],
                stage=record.manifest["stage"], stage_approval_sha256=record.manifest["stage_approval_sha256"],
                config_hash=record.manifest["config_hash"], source_hash=record.manifest["source_hash"],
                data_hash=record.manifest["data_hash"], init_hash=record.manifest["init_hash"],
                row_order_digest=record.complete["row_order_digest"],
                selected_model_hashes={role: record.complete["selected"][role]["selected_model_hash"] for role in READOUTS},
                complete_sha256=record.receipt_sha256 or sha_file(record.path / "complete.json"),
                manifest_sha256=record.complete["manifest_sha256"], epochs_sha256=record.complete["epochs_sha256"])


def _promote_kr_screen(runs, bridge):
    """Use the winning verified physical screen once under the formal development-seed key."""
    require(PROMOTED_KEY not in runs, "Physical KR formal P 2022 is prohibited")
    screens = {arm: runs["screen", "KR_R5", arm, 2022] for arm in SCREEN_ARMS}
    chosen = select_sign({arm: record.metrics for arm, record in screens.items()})
    winner = screens[chosen]
    evidence = dict(method="screen_promoted_no_retrain", replay=False, logical_key=list(PROMOTED_KEY),
                    winning_screen=chosen, screens={arm: _physical_proof(record) for arm, record in screens.items()},
                    review_sha256=bridge["review_sha256"], coder_id=bridge["review"]["coder_id"],
                    reviewer_id=bridge["review"]["reviewer_id"], stage2b_approval_sha256=STAGE2B_APPROVAL_SHA,
                    review_report_sha256=bridge["review"]["review_report_sha256"],
                    old_source_hash=bridge["review"]["old_source_hash"],
                    current_source_hash=bridge["review"]["current_source_hash"])
    runs[PROMOTED_KEY] = replace(winner, promotion=evidence)


def gather_runs(track_root, refs, sources):
    """Only scan the two approved local run trees; preserve all physical attempts."""
    track_root = Path(track_root)
    bridge = _source_bridge(track_root, sources)
    runs, attempts, failures = {}, [], []
    verified_legacy = set()
    for phase in ("screen", "formal"):
        for path in _attempt_paths(track_root, phase):
            require(path.is_dir() and re.fullmatch(r"attempt[1-9]\d*", path.name), f"Malformed attempt: {path}")
            profile, arm, seed_text, _ = path.relative_to(track_root / "output" / phase).parts
            seed = int(seed_text.removeprefix("s"))
            require(seed_text == f"s{seed}", f"Invalid seed directory: {path}")
            key = _validated_key(phase, profile, arm, seed)
            require(key != PROMOTED_KEY, "Physical KR formal P 2022 is prohibited")
            entry = dict(zip(("phase", "profile", "arm", "seed"), key, strict=True)) | dict(path=str(path))
            if (path / "complete.json").exists():
                require(key not in runs, f"Duplicate complete trajectory: {key}")
                if key in bridge["legacy"]:
                    launch = bridge["legacy"][key]
                    require(path == _launch_path(track_root, key, launch), f"Unexpected legacy attempt: {key}")
                    record = verify_run(path, key, refs, bridge["old_sources"])
                    require(record.manifest["stage"] == ("2B" if key == TRANSITION_KEY else "2A"),
                            f"Legacy run stage differs: {key}")
                    require(record.receipt_sha256 == launch["receipt"]["sha256"]
                            and record.complete["manifest_sha256"] == launch["manifest"]["sha256"]
                            and record.complete["epochs_sha256"] == launch["epoch_log"]["sha256"],
                            f"Verified legacy hashes differ from sealed launch: {key}")
                    runs[key] = record
                    verified_legacy.add(key)
                else:
                    require(phase == "formal" and profile == "KR_R5",
                            f"Unapproved new physical trajectory: {key}")
                    runs[key] = verify_run(path, key, refs, sources)
                entry.update(status="verified_complete", physical_proof=_physical_proof(runs[key]))
            elif (path / "FAILED.json").exists():
                entry["status"] = "failed"
                failures.append(entry | {"failure": read_json(path / "FAILED.json")})
            else:
                entry["status"] = "incomplete"
            attempts.append(entry)
    require(verified_legacy == set(bridge["legacy"]), "Missing verified legacy completion")
    _promote_kr_screen(runs, bridge)
    return runs, attempts, failures


def _group(runs, profile, arm):
    return {seed: runs["formal", profile, arm, seed].metrics for seed in SEEDS
            if ("formal", profile, arm, seed) in runs}


def _screen_replay(screen, repeated):
    require(screen.manifest["config_hash"] == repeated.manifest["config_hash"]
            and screen.manifest["init_hash"] == repeated.manifest["init_hash"]
            and screen.complete["row_order_digest"] == repeated.complete["row_order_digest"]
            and screen.complete["selected"] == repeated.complete["selected"],
            "Formal 2022 selection differs from selected development trajectory")
    for left, right in zip(screen.epochs, repeated.epochs, strict=True):
        require(left["epoch"] == right["epoch"] and left["train"]["row_order_hash"] == right["train"]["row_order_hash"]
                and left["evaluations"] == right["evaluations"],
                f"Formal 2022 replay mismatch at epoch {left['epoch']}")


def stage2a_decision(runs, refs):
    """Pure preregistered decision from verified runs, including all contingent keys."""
    profiles = {}
    for profile in PROFILES:
        screens = {arm: runs["screen", profile, arm, 2022] for arm in SCREEN_ARMS
                   if ("screen", profile, arm, 2022) in runs}
        for arm, record in screens.items():
            require(all(record.manifest["config"][f] == v for f, v in _screen_settings(arm).items()),
                    f"Screen intervention differs: {record.key}")
        chosen = select_sign({arm: record.metrics for arm, record in screens.items()}) if len(screens) == 2 else None
        sign = None if chosen is None else _screen_settings(chosen)["t2_sign"]
        p_group = _group(runs, profile, "P")
        if ("formal", profile, "P", 2022) in runs:
            require(chosen is not None, "Formal P has no selected development trajectory")
            formal = runs["formal", profile, "P", 2022]
            if formal.promotion is None:
                _screen_replay(screens[chosen], formal)
            else:
                winner = screens[chosen]
                require(profile == "KR_R5" and formal.key == PROMOTED_KEY
                        and formal.promotion["winning_screen"] == chosen
                        and formal.physical_key == winner.physical_key and formal.path == winner.path
                        and formal.manifest == winner.manifest and formal.complete == winner.complete
                        and formal.epochs == winner.epochs,
                        "Promoted formal development seed differs from verified screen winner")
        p_gate = performance_gate(p_group, _baseline_group(refs, profile, ANCHORS[profile])) if len(p_group) == 5 else None
        profiles[profile] = dict(screen_arm=chosen, sign=sign, P_gate=p_gate,
                                 screening_endpoints={arm: r.endpoint for arm, r in screens.items()},
                                 formal_seed_counts={arm: len(_group(runs, profile, arm)) for arm in FORMAL_ARMS})
    gates = [status["P_gate"] for status in profiles.values()]
    c_trigger = True if any(gate is not None and not gate["passed"] for gate in gates) else (
        False if all(gate is not None and gate["passed"] for gate in gates) else None)
    screening_complete = all(status["sign"] is not None for status in profiles.values())
    roster = []
    expected = {}
    for profile, status in profiles.items():
        sign = status["sign"]
        c_group = _group(runs, profile, "C")
        p_group = _group(runs, profile, "P")
        ranking = []
        if len(p_group) == 5 and c_trigger is False:
            ranking = rank_configs({"P": p_group}, ("P", "C"))
        elif c_trigger is True and len(p_group) == len(c_group) == 5:
            ranking = rank_configs({"P": p_group, "C": c_group}, ("P", "C"))
        family = ranking[0]["arm"] if ranking else None
        status.update(H_family=family, H_ranking=ranking,
                      H_gate=performance_gate(_group(runs, profile, family), _baseline_group(refs, profile, ANCHORS[profile]))
                      if family else None)
        for arm in SCREEN_ARMS:
            key = ("screen", profile, arm, 2022)
            expected[key] = _screen_settings(arm)
            row = dict(phase="screen", profile=profile, arm=arm, seed=2022,
                       status="complete" if key in runs else "required", settings=expected[key],
                       earliest_stage="2A")
            if key in runs and runs[key].receipt_sha256 is not None:
                row["physical_proof"] = _physical_proof(runs[key])
            roster.append(row)
        for arm in FORMAL_ARMS:
            condition = None
            settings = None
            if arm == "P":
                if sign is not None:
                    settings = _settings("P", "HIST", sign)
                else:
                    condition = "complete both sign screens on this profile"
            elif arm == "C":
                if c_trigger is False:
                    condition = "not triggered: both P gates passed"
                elif c_trigger is None:
                    condition = "trigger only if either complete P gate fails"
                elif len(p_group) != 5:
                    condition = "complete this profile's P five-seed group first"
                else:
                    settings = _settings("C", "HIST", sign)
            else:
                if family is None:
                    condition = "wait for global C trigger and this profile's final H family"
                else:
                    settings = _settings(family, arm, sign)
            for seed in SEEDS:
                key = ("formal", profile, arm, seed)
                if settings is not None:
                    expected[key] = settings
                if key in runs:
                    require(settings is not None, f"Unexpected trajectory before its registered decision: {key}")
                    require(all(runs[key].manifest["config"][f] == v for f, v in settings.items()),
                            f"Formal settings differ from registered decision: {key}")
                    state = "complete"
                elif settings is not None:
                    state = "required"
                elif arm == "C" and c_trigger is False:
                    state = "not_triggered"
                else:
                    state = "contingent"
                row = dict(phase="formal", profile=profile, arm=arm, seed=seed, status=state,
                           settings=settings, condition=condition,
                           earliest_stage="2B" if profile == "KR_R5" or (
                               profile == "ML_A00" and arm != "P" and c_trigger is None
                               and status["P_gate"] is not None and status["P_gate"]["passed"]
                           ) else "2A")
                if key in runs:
                    if runs[key].receipt_sha256 is not None:
                        row["physical_proof"] = _physical_proof(runs[key])
                    if runs[key].promotion is not None:
                        row.update(execution="screen_promoted_no_retrain", replay=False,
                                   promotion=runs[key].promotion)
                roster.append(row)
    require(set(runs) <= set(expected), "Completed runs outside verified decision roster")
    return dict(profiles=profiles, screening_complete=screening_complete, C_trigger=c_trigger,
                roster=roster, formal_total=40 if c_trigger is False else (50 if c_trigger is True else None),
                formal_total_range=[40, 50] if c_trigger is None else None,
                formal_complete=sum(key[0] == "formal" for key in runs),
                screening_complete_count=sum(key[0] == "screen" for key in runs),
                remaining_stage2b_roster=[row for row in roster if row["status"] in ("required", "contingent")],
                test_access_count=0, saved_weights=0)


def resolve_config(track_root, phase, profile, arm, seed, *, stage="2A"):
    """Resolve a permitted run from receipts before the runtime may initialize CUDA."""
    from . import provenance as p
    key = _validated_key(phase, profile, arm, seed)
    track_root = Path(track_root)
    require(track_root == TRACK_ROOT and stage == "2B", "Only reviewed Stage 2B execution is permitted")
    stage2b_approval(track_root)
    require(not (track_root / "FREEZE.json").exists(), "Validation is frozen")
    require(phase == "formal" and profile == "KR_R5" and key != PROMOTED_KEY,
            "Only remaining KR formal keys may launch after the source transition")
    sources = p.verify_sources(track_root)
    refs = historical_refs(track_root)
    runs, _, _ = gather_runs(track_root, refs, sources)
    decision = stage2a_decision(runs, refs)
    row = next(row for row in decision["roster"] if tuple(row[field] for field in ("phase", "profile", "arm", "seed")) == key)
    require(row["status"] == "required", f"Run key is {row['status']}: {key} ({row['condition']})")
    return row["settings"]


def _flat_identity(record):
    proof = _physical_proof(record)
    return dict(zip(("phase", "profile", "arm", "seed"), record.key, strict=True)) | {
        field: proof[field] for field in ("config_hash", "source_hash", "data_hash", "init_hash",
            "trajectory_id", "stage_approval_sha256", "complete_sha256", "manifest_sha256", "epochs_sha256")
    } | dict(source="new_t2", run_path=str(record.path), split="validation", saved_weights=0, test_access_count=0,
             physical_key=proof["key"], physical_stage=proof["stage"],
             execution="screen_promoted_no_retrain" if record.promotion is not None else "physical_run",
             promotion_review_sha256=record.promotion["review_sha256"] if record.promotion is not None else None)


def _selected_row(record, role):
    endpoint = record.complete["selected"][role]
    return _flat_identity(record) | {field: value for field, value in endpoint.items() if field != "metrics"} | endpoint["metrics"]


def _stage_epochs(selected_epoch):
    return dict(E1_3=range(1, 4), E4_9=range(4, 10), E10_25=range(10, 26),
                E26_50=range(26, 51), E50=(50,), before=range(1, selected_epoch),
                minus1=(selected_epoch-1,), selected=(selected_epoch,), plus1=(selected_epoch+1,),
                after=range(selected_epoch+1, 51))


def _stage_values(trajectory, selected_epoch):
    for stage, epochs in _stage_epochs(selected_epoch).items():
        available = [trajectory[epoch] for epoch in epochs if epoch in trajectory]
        yield dict(stage=stage, n_epochs=len(available)) | {
            metric: statistics.mean(float(row[metric]) for row in available) if available else None
            for metric in METRICS}


def trajectory_tables(runs, refs):
    epochs, selected, audit, dose, costs, stages, cells = [], [], [], [], [], [], []
    historical_selected = refs["selected"]
    for key, row in sorted(historical_selected.items()):
        profile, arm, seed, role = key
        identity = dict(profile=profile, arm=arm, seed=seed, readout=role, phase="historical",
                        source="EXP094_reuse", split="validation")
        selected.append(identity | {field: row[field] for field in ("init_hash", "config_hash", "data_hash",
                         "source_hash", "evaluation_kernel", "selected_model_hash", "freeze_hash")}
                        | dict(selected_epoch=int(row["selected_epoch"])) | _csv_metrics(row))
        trajectory = refs["epochs"][key]
        for epoch, data in sorted(trajectory.items()):
            epochs.append(identity | dict(epoch=epoch, model_hash=data["model_hash"],
                                          row_order_hash=data["row_order_hash"], evaluation_kernel=data["evaluation_kernel"])
                          | _csv_metrics(data))
        fast_epoch = int(historical_selected[profile, arm, seed, FAST]["selected_epoch"])
        for result in _stage_values(trajectory, fast_epoch):
            stages.append(identity | dict(fast_selected_epoch=fast_epoch) | result)
    for _, record in sorted(runs.items()):
        identity = _flat_identity(record)
        for role in READOUTS:
            selected.append(_selected_row(record, role))
            selected_epoch = record.endpoint["selected_epoch"]
            trajectory = {row["epoch"]: row["evaluations"][role] for row in record.epochs}
            for row in record.epochs:
                train = row["train"]
                epochs.append(identity | dict(epoch=row["epoch"], readout=role,
                              evaluation_kernel=row["evaluation_kernel"], validation_seconds=row["validation_seconds"],
                              wall_seconds=row["wall_seconds"])
                              | {key: value for key, value in train.items() if key != "dose"}
                              | row["evaluations"][role])
            for result in _stage_values(trajectory, selected_epoch):
                stages.append(identity | dict(readout=role, fast_selected_epoch=selected_epoch) | result)
        epoch_trains = [row["train"] for row in record.epochs]
        resources = [row["resources"] for row in record.epochs]
        for row in record.epochs:
            diag = row["diagnostics"]
            audit.append(identity | dict(epoch=row["epoch"]) | {field: value for field, value in diag.items() if field != "cells"})
            for cell in diag.get("cells", []):
                cell_data = {key: value for key, value in cell.items() if key not in ("metrics", "counts", "rates")}
                for group in ("metrics", "counts", "rates"):
                    for metric, value in cell.get(group, {}).items():
                        if isinstance(value, dict):
                            cell_data.update({f"{group}_{metric}_{key}": item for key, item in value.items()})
                        else:
                            cell_data[f"{group}_{metric}"] = value
                audit_row = identity | dict(epoch=row["epoch"], active_steps=diag["active_steps"],
                                            histogram_quantiles=diag.get("histogram_quantiles")) | cell_data
                cells.append(audit_row)
            for item in row["train"].get("dose", []):
                dose.append(identity | dict(epoch=row["epoch"]) | item)
        sums = ("train_seconds", "updates", "autograd_grad_calls", "backward_calls", "forward_calls",
                "exposure_rows", "covered_rows", "ema_fast_updates", "ema_teacher_updates")
        resources.append(record.complete["resources"])
        peaks = {key: max(resources_at_epoch[key] for resources_at_epoch in resources
                          if resources_at_epoch.get(key) is not None)
                 for key in ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "rss_peak_bytes",
                             "peak_process_mib", "host_ram_percent") if any(r.get(key) is not None for r in resources)}
        if record.promotion is None:
            costs.append(identity | dict(epochs=50, wall_seconds=record.complete["wall_seconds"],
                         validation_seconds=sum(row["validation_seconds"] for row in record.epochs),
                         optimizer_steps=record.complete["optimizer_steps"])
                         | {field: sum(train[field] for train in epoch_trains) for field in sums} | peaks)
    for row in _read_csv(TABLES / "trajectory_costs.csv"):
        key = (row["profile"], row["arm_variant"], int(row["seed"]), FAST)
        if key not in historical_selected:
            continue
        costs.append(dict(profile=key[0], arm=key[1], seed=key[2], phase="historical", source="EXP094_reuse",
                          **{f: float(row[f]) for f in ("epochs", "wall_seconds", "train_seconds", "validation_seconds",
                              "optimizer_steps", "forward_calls", "autograd_grad_calls", "backward_calls",
                              "peak_peak_cuda_allocated_bytes", "peak_peak_cuda_reserved_bytes", "peak_host_ram_percent")
                             if row[f]}))
    with gzip.open(TABLES / "train_dose.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["profile"], row["arm_variant"], int(row["seed"]), FAST)
            if key in historical_selected:
                dose.append({f: row[f] for f in ("profile", "epoch", "d", "n", "radius_mean", "relative_radius_mean",
                            "raw_grad_norm_mean", "clamped_frac", "zero_frac", "relative_radius_bins")}
                            | dict(arm=key[1], seed=key[2], source="EXP094_reuse", phase="historical"))
    # Support and traffic are recorded independently of A0/A2 performance.
    populations = []
    train_counts = {"ML_A00": (155949, 318599, 325619), "KR_R5": (172782, 1743898, 89452)}
    for row in selected:
        total = sum(row[f"d{d}t0_n"] for d in range(3))
        for cell in CELLS:
            d = int(cell[1])
            n = row[f"{cell}_n"]
            populations.append({key: row[key] for key in ("phase", "profile", "arm", "seed", "readout", "source",
                                "run_path", "physical_key", "physical_stage", "execution", "promotion_review_sha256",
                                "complete_sha256", "manifest_sha256", "epochs_sha256", "trajectory_id") if key in row} |
                dict(cell=cell, train_domain_rows=train_counts[row["profile"]][d], validation_rows=n,
                     prevalence=row[f"{cell}_positives"]/n, positives=row[f"{cell}_positives"],
                     negatives=row[f"{cell}_negative"], traffic_weight=n/(2*total),
                     auc=row[f"{cell}_auc"], logloss=row[f"{cell}_logloss"], selected_epoch=row["selected_epoch"]))
    return dict(validation_epochs=epochs, validation_selected=selected, stage_seed=stages,
                response_by_cell=cells, response_epoch=audit, train_dose=dose,
                trajectory_costs=costs, cell_support_performance=populations)


def response_stage_tables(runs):
    """Seed-local response means weighted by observed support, with epoch quantile provenance."""
    records = []
    for record in runs.values():
        identity = _flat_identity(record)
        for stage, epochs in _stage_epochs(record.endpoint["selected_epoch"]).items():
            rows = [row for row in record.epochs if row["epoch"] in epochs]
            if not rows:
                continue
            diagnostics = [row["diagnostics"] for row in rows]
            for index in range(7):
                cells = [diag["cells"][index] for diag in diagnostics]
                total = sum(cell["n"] for cell in cells)
                result = identity | dict(stage=stage, n_epochs=len(rows), n=total, d=cells[0]["d"], t=cells[0]["t"],
                    active_steps=sum(diag["active_steps"] for diag in diagnostics),
                    unit_steps=sum(diag["unit_steps"] for diag in diagnostics),
                    max_kl_residual=max(diag["max_kl_residual"] for diag in diagnostics),
                    max_kl_residual_over_tolerance=max(diag["max_kl_residual_over_tolerance"] for diag in diagnostics))
                for name in cells[0]["metrics"]:
                    states = [cell["metrics"][name] for cell in cells]
                    support = sum(state["n"] for state in states)
                    result[f"{name}_mean"] = sum(state["sum"] for state in states)/support if support else None
                    result[f"{name}_support"] = support
                    if "p05" in states[0]:
                        for percentile in ("p05", "p50", "p95"):
                            available = [state[percentile] for state in states if state[percentile] is not None]
                            result[f"{name}_{percentile}_mean_of_epoch_quantiles"] = statistics.mean(available) if available else None
                count_totals = {name: sum(cell["counts"][name] for cell in cells) for name in cells[0]["counts"]}
                denominators = dict(sign_flip=count_totals["nonzero_response_pair"],
                                    shuffled=count_totals["shuffle_eligible"],
                                    shuffle_singleton=count_totals["shuffle_eligible"])
                for name, count in count_totals.items():
                    result[f"{name}_count"] = count
                    denominator = denominators.get(name, total)
                    result[f"{name}_rate"] = count/denominator if denominator else None
                before = sum(cell["metrics"]["native_gradient_sq"]["sum"] for cell in cells)
                after = sum(cell["metrics"]["weighted_gradient_sq"]["sum"] for cell in cells)
                result["gradient_norm_ratio"] = math.sqrt(after/before) if before > 0 else None
                result["kl_mass_change"] = sum(cell["kl_mass_change"] for cell in cells)
                result["last_epoch_scales"] = diagnostics[-1]["scales"]
                records.append(result)
    return records


def _pair_specs(decision):
    """Compare every completed formal candidate/control to matching references."""
    for profile, status in decision["profiles"].items():
        for candidate in FORMAL_ARMS:
            for reference in dict.fromkeys((ANCHORS[profile], "A0_BASE", MATCHED_A5[profile], "A5_BASE")):
                yield profile, candidate, reference
        yield profile, "C", "P"
        if family := status["H_family"]:
            for arm in CONTROL_ARMS:
                yield profile, family, arm


def _index_selected(rows):
    out = {}
    for row in rows:
        if row["phase"] == "screen":
            continue
        key = (row["profile"], row["arm"], row["seed"], row["readout"])
        require(key not in out, f"Duplicate selected row: {key}")
        out[key] = row
    return out


def _pair_comparison(index, profile, candidate, reference, role=FAST):
    seed_rows, summary_rows = [], []
    for metric in METRICS:
        a, b, diff = [], [], []
        for seed in SEEDS:
            c = index.get((profile, candidate, seed, role))
            r = index.get((profile, reference, seed, role))
            if c is None or r is None:
                continue
            a.append(c[metric]); b.append(r[metric]); diff.append(c[metric] - r[metric])
            seed_rows.append(dict(profile=profile, candidate=candidate, reference=reference, readout=role,
                                  metric=metric, seed=seed, candidate_value=a[-1], reference_value=b[-1],
                                  delta=diff[-1], candidate_epoch=c["selected_epoch"], reference_epoch=r["selected_epoch"],
                                  candidate_model_hash=c["selected_model_hash"], reference_model_hash=r["selected_model_hash"])
                             | {f"{side}_{field}": row[field] for side, row in (("candidate", c), ("reference", r))
                                for field in ("run_path", "physical_key", "complete_sha256", "manifest_sha256",
                                              "epochs_sha256", "promotion_review_sha256") if field in row})
        if diff:
            summary = dict(profile=profile, candidate=candidate, reference=reference, readout=role,
                           metric=metric, n=len(diff), status="formal_complete" if len(diff) == 5 else "incomplete")
            if len(diff) == 5:
                summary.update(candidate_mean=statistics.mean(a), reference_mean=statistics.mean(b),
                               candidate_sd=statistics.stdev(a), reference_sd=statistics.stdev(b),
                               **paired_statistics(diff, metric))
            summary_rows.append(summary)
    return seed_rows, summary_rows


def selected_statistics(tables, decision, refs):
    """Five-seed inference only; retain raw partial pairs but withhold formal summaries."""
    index = _index_selected(tables["validation_selected"])
    selected_summaries = []
    groups = set((profile, arm, role) for profile, arm, _, role in index)
    for profile, arm, role in sorted(groups):
        rows = [index[profile, arm, seed, role] for seed in SEEDS if (profile, arm, seed, role) in index]
        if len(rows) != 5:
            continue
        for metric in METRICS:
            values = [row[metric] for row in rows]
            selected_summaries.append(dict(profile=profile, arm=arm, readout=role, metric=metric, n=5,
                                           mean=statistics.mean(values), sd=statistics.stdev(values)))
    specs = set(_pair_specs(decision))
    for profile, status in decision["profiles"].items():
        family = status.get("H_family")
        if not family:
            continue
        simple_arms = (ANCHORS[profile], "CURRENT", "POOL")
        simple = {arm: {s: {f: index[profile, arm, s, FAST][f] for f in METRICS + COUNTS} for s in SEEDS}
                  for arm in simple_arms if all((profile, arm, s, FAST) in index for s in SEEDS)}
        if len(simple) == 3:
            ranking = rank_configs(simple, simple_arms)
            status["simple_ranking"] = ranking
            status["strongest_simple"] = ranking[0]["arm"]
            specs.add((profile, family, status["strongest_simple"]))
        # These are the registered predicates, only calculable with complete matched groups.
        comparisons = {}
        for reference in (*CONTROL_ARMS, status.get("strongest_simple")):
            if reference is None or not all((profile, arm, seed, FAST) in index
                    for arm in (family, reference) for seed in SEEDS):
                continue
            stats = paired_statistics([index[profile, family, seed, FAST]["macro_auc"] -
                                       index[profile, reference, seed, FAST]["macro_auc"] for seed in SEEDS], "macro_auc")
            comparisons[reference] = stats
        history = None
        domain = None
        if all(arm in comparisons for arm in ("CURRENT", "SHUFFLE")):
            history = all(comparisons[arm]["mean"] > 0 and comparisons[arm]["wins"] >= 4 for arm in ("CURRENT", "SHUFFLE"))
        if history is not None and "POOL" in comparisons:
            domain = history and status["H_gate"]["passed"] and comparisons["POOL"]["mean"] > 0 and comparisons["POOL"]["wins"] >= 4
        status["registered_component_gates"] = dict(history=history, domain=domain,
            strongest_simple_margin=comparisons.get(status.get("strongest_simple"), {}).get("mean"),
            contrasts=comparisons)
    seed_rows, pair_rows = [], []
    for profile, candidate, reference in sorted(specs):
        seed, pairs = _pair_comparison(index, profile, candidate, reference)
        seed_rows.extend(seed)
        pair_rows.extend(pairs)
    # Stage alignment is always within seed, to that trajectory's Fast peak, then across seeds.
    stage_seed = tables["stage_seed"]
    stage_index = {(row["phase"], row["profile"], row["arm"], row["seed"], row["readout"], row["stage"]): row
                   for row in stage_seed}
    stage_summary = []
    stage_groups = sorted({(phase, profile, arm, role, stage) for phase, profile, arm, _, role, stage in stage_index})
    for phase, profile, arm, role, stage in stage_groups:
        group = [stage_index[key] for seed in SEEDS
                 if (key := (phase, profile, arm, seed, role, stage)) in stage_index and stage_index[key]["n_epochs"] > 0]
        stage_summary.append(dict(phase=phase, profile=profile, arm=arm, readout=role, stage=stage, n_seeds=len(group),
                                  **{m: statistics.mean(row[m] for row in group) if group else None for m in METRICS}))
    stage_paired = []
    formal_stage_index = {key[1:]: row for key, row in stage_index.items() if key[0] != "screen"}
    for profile, cand, ref in sorted(specs):
        if not all((profile, arm, seed, FAST) in index for arm in (cand, ref) for seed in SEEDS):
            continue
        for stage in _stage_epochs(25):
            paired = [(formal_stage_index[profile, cand, seed, FAST, stage],
                       formal_stage_index[profile, ref, seed, FAST, stage]) for seed in SEEDS]
            paired = [(a, b) for a, b in paired if a["n_epochs"] and b["n_epochs"]]
            stage_paired.append(dict(profile=profile, candidate=cand, reference=ref, stage=stage, n_seeds=len(paired),
                                     **{metric: statistics.mean(a[metric]-b[metric] for a, b in paired)
                                        if paired else None for metric in METRICS}))
    # Published mean-only comparisons never manufacture seed-level matches.
    published = []
    cap = {"MGOE": 10, "MMFI": 25, "MPT-Rec": 10, "STEM": 20, "HiNet": 20, "SDSP": 20, "AREAD": 20}
    extended = {("ML_A00", "MPT-Rec"): "all five actual last epochs 38–52",
                ("KR_R5", "MPT-Rec"): "four extended seeds actual last epochs 39–65; one retained",
                ("KR_R5", "SDSP"): "three extended seeds actual last epochs 25,37,47; two retained",
                ("KR_R5", "AREAD"): "one extended seed actual last epoch 26; four retained"}
    for profile, arm, role in sorted(groups):
        if role != FAST or arm not in FORMAL_ARMS or not all((profile, arm, s, role) in index for s in SEEDS):
            continue
        value = statistics.mean(index[profile, arm, s, role]["macro_auc"] for s in SEEDS)
        for name, item in refs["reference"]["published_baselines"][DATASETS[profile]].items():
            if "validation_macro_auc_mean" in item:
                is_exp068 = name.endswith("EXP068")
                budget = "fixed 50 epochs" if is_exp068 else (
                    f"early stopping original cap {cap[name]}; " +
                    extended.get((profile, name), "original formal endpoints retained"))
                published.append(dict(profile=profile, arm=arm, reference=name, candidate_mean_auc=value,
                                      reference_mean_auc=item["validation_macro_auc_mean"],
                                      mean_delta_auc=value-item["validation_macro_auc_mean"],
                                      source=item["source"], readout="Online" if is_exp068 else "published native selected",
                                      budget=budget,
                                      budget_source="EXP068 fixed protocol" if is_exp068 else "EXP094 epoch_extension/REPORT.md §3.2, §4",
                                      comparison_scope="published mean only; external protocol context"))
    return dict(selected_summary=selected_summaries, paired_seed=seed_rows, paired_summary=pair_rows,
                stage_summary=stage_summary, stage_paired=stage_paired, published_validation=published)


def summary_payload(decision, tables, attempts, failures, sources, refs, track_root):
    """Store checkpoint receipts, independent of any Test or final scientific claims."""
    from . import provenance as p
    output = Path(track_root) / "output"
    table_dir = output / "stage2b_tables"
    completed = [row for row in decision["roster"] if row["status"] == "complete"]
    pending = decision["remaining_stage2b_roster"]
    promoted = next(row["promotion"] for row in completed if row.get("execution") == "screen_promoted_no_retrain")
    review = _pinned_json(output / "STAGE2B_EXECUTION_REVIEW.json", promoted["review_sha256"])
    physical_complete = sum(row["status"] == "verified_complete" for row in attempts)
    require(physical_complete + 1 == len(completed)
            and decision["formal_total"] == 50 and len(completed) + len(pending) == 54,
            "Stage 2B logical and physical roster differs")
    complete = _stage2b_complete(decision)
    acceptance = {}
    for name in ("cpu", *PROFILES):
        path = output / "checks" / f"{name}.json"
        if path.is_file():
            receipt = read_json(path)
            acceptance[name] = dict(path=str(path), sha256=sha_file(path), passed=receipt.get("passed"),
                source_hash=receipt.get("source_hash"), resources=receipt.get("resources"),
                calibration=receipt.get("calibration"), epochs=receipt.get("epochs"),
                wall_seconds=receipt.get("wall_seconds"))
        else:
            acceptance[name] = dict(status="missing", path=str(path))
    return dict(study_id=STUDY, track_id=TRACK, protocol_version=PROTOCOL, stage="2B",
                stage2_status="COMPLETE" if complete else "INCOMPLETE_STAGE2",
                completed_roster=completed, pending_roster=pending, remaining_stage2c_roster=pending,
                physical_complete_count=physical_complete, physical_attempt_count=len(attempts),
                logical_complete_count=len(completed), logical_formal_complete_count=decision["formal_complete"],
                promotion=promoted, source_review=review | dict(sha256=promoted["review_sha256"]),
                stage_hashes=dict(stage2a_approval_sha256=p.APPROVAL_SHA,
                                  stage2b_approval_sha256=STAGE2B_APPROVAL_SHA,
                                  stage2a_verification_sha256=STAGE2A_VERIFICATION_SHA,
                                  stage2a_summary_sha256=STAGE2A_SUMMARY_SHA, stage2a_archive_sha256=STAGE2A_ARCHIVE_SHA,
                                  stage2b_review_sha256=promoted["review_sha256"]),
                split="validation", main_sha=MAIN_SHA, code_sources=sources, source_hash=p.digest(sources),
                reference_sources=refs["source_hashes"], formal_seeds=list(SEEDS),
                decision=decision, attempts=attempts, failures=failures, acceptance=acceptance,
                validation_selected=tables["validation_selected"],
                formal_paired_summary=tables["paired_summary"], trajectory_costs=tables["trajectory_costs"],
                validation_stage_summary=[row for row in tables["stage_summary"] if row["phase"] != "historical"],
                response_stage_summary=tables["response_stage"],
                response_by_cell_path=str(table_dir / "response_by_cell.csv"),
                response_epoch_path=str(table_dir / "response_epoch.csv"),
                stage_summary_path=str(table_dir / "stage_summary.csv"),
                table_paths={name: str(table_dir / f"{name}.csv") for name in tables},
                failures_path=str(table_dir / "failures.jsonl"),
                remaining_stage2b_roster=decision["remaining_stage2b_roster"],
                screening_complete_count=decision["screening_complete_count"],
                formal_complete=decision["formal_complete"],
                formal_total=decision["formal_total"], formal_total_range=decision["formal_total_range"],
                development_seed_reused_for_sign_selection=2022, test_access_count=0, saved_weights=0)


def _stage2b_complete(decision):
    return (decision["screening_complete_count"] == 4 and decision["formal_complete"] == 50
            and decision["formal_total"] == 50 and not decision["remaining_stage2b_roster"])


def build_freeze(track_root, runs, decision, summary, sources, refs, *, stage, budget_exhausted=None):
    """Create the immutable full-study freeze only in the later authorized execution stage."""
    from . import provenance as p
    require(stage == "2B", "Stage 2A is a resumable Validation checkpoint, not a Test freeze")
    approval_sha = stage2b_approval(track_root)
    require(_stage2b_complete(decision) and len(runs) == 54 and budget_exhausted is None,
            "Stage 2B freeze requires all four screens and all fifty formal keys")
    require(not p.stop_marker(track_root), "Stop requested before freeze")
    require(p.verify_sources(track_root) == sources, "Source identity changed before freeze")
    require(runs[PROMOTED_KEY].promotion == summary["promotion"]
            and sha_file(Path(track_root) / "output/STAGE2B_EXECUTION_REVIEW.json") == summary["promotion"]["review_sha256"],
            "Promotion review identity changed before freeze")
    trajectories = []
    estimates = []
    for key, record in sorted(runs.items()):
        if record.promotion is None:
            _pinned_file(record.path / "complete.json", record.receipt_sha256)
            _pinned_file(record.path / "run_manifest.json", record.complete["manifest_sha256"])
            _pinned_file(record.path / "epochs.jsonl", record.complete["epochs_sha256"])
        if key[0] != "formal":
            continue
        receipt = record.complete
        endpoint = record.endpoint
        measured_peak = receipt["resources"]["peak_process_mib"]
        estimate = max(receipt["lease"]["est_mib"], math.ceil(measured_peak))
        require(0 < estimate <= 9216, "Measured replay estimate exceeds broker admission capacity")
        estimates.append(estimate)
        phase, profile, arm, seed = record.physical_key
        trajectories.append(dict(key=list(key[1:]), path=str(record.path), config=record.manifest["config"],
                                 physical_key=list(record.physical_key), physical_stage=record.manifest["stage"],
                                 physical_proof=_physical_proof(record), promotion=record.promotion,
                                 config_hash=receipt["config_hash"], init_hash=receipt["init_hash"],
                                 data_hash=receipt["data_hash"], row_order_digest=receipt["row_order_digest"],
                                 source_hash=receipt["source_hash"], selected=endpoint,
                                 complete_sha256=record.receipt_sha256,
                                 manifest_sha256=receipt["manifest_sha256"], epochs_sha256=receipt["epochs_sha256"],
                                 epoch_identities=[dict(epoch=row["epoch"], row_order_hash=row["train"]["row_order_hash"],
                                                        model_hashes={r: row["evaluations"][r]["model_hash"] for r in READOUTS})
                                                   for row in record.epochs],
                                 measured_peak_process_mib=measured_peak, broker_estimate_mib=estimate,
                                 original_broker_estimate_mib=receipt["lease"]["est_mib"],
                                 training_command=[str(p.PYTHON), str(CONTROL / "gpu_broker.py"),
                                                   "run", "--track", TRACK, "--profile", key[1], "--est-mib", str(estimate),
                                                   "--", str(p.PYTHON), "-B",
                                                   str(ROOT / "experiments/mdmt_t2_perturbation_response/train.py"),
                                                   "--track-root", str(track_root), "--stage", record.manifest["stage"], "--phase", phase,
                                                   "--profile", profile, "--arm", arm, "--seed", str(seed)]))
    endpoint_ids = [endpoint_id(item) for item in trajectories]
    require(len(set(endpoint_ids)) == len(endpoint_ids) == 50, "Missing or duplicate formal endpoints")
    # Reference endpoints remain explicitly historical identities; do not replay them.
    validation_references = [row for row in summary["validation_selected"] if row["phase"] == "historical"]
    freeze = dict(study_id=STUDY, track_id=TRACK, protocol_version=PROTOCOL, main_sha=MAIN_SHA,
                  source_hash=p.digest(sources), sources=sources, stage2b_approval_sha256=approval_sha,
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  design_sha256=sha_file(Path(track_root) / "DESIGN.md"), reference_sources=refs["source_hashes"],
                  data_hashes=refs["reference"]["read_only_data"]["data_hash"], runtime=p.runtime_identity(),
                  split="validation", endpoint_rule="earliest_strict_max_fast_ema_macro_auc", saved_weights=0,
                  test_access_count=0, budget_exhausted=budget_exhausted, decision=decision,
                  failures=summary["failures"], attempts=summary["attempts"], trajectories=trajectories,
                  promotion=summary["promotion"], source_review=summary["source_review"], stage_hashes=summary["stage_hashes"],
                  eligible_endpoint_ids=endpoint_ids, validation_references=validation_references,
                  validation_paired_summary=summary["formal_paired_summary"],
                  replay_command=[str(p.PYTHON), str(CONTROL / "gpu_broker.py"), "run", "--track", TRACK,
                                  "--profile", "EVAL", "--est-mib", str(max([4096, *estimates])), "--", str(p.PYTHON), "-B",
                                  str(ROOT / "experiments/mdmt_t2_perturbation_response/eval_test.py"),
                                  "--freeze", str(Path(track_root) / "FREEZE.json"), "--release",
                                  str(CONTROL / "TEST_RELEASES/TEST_RELEASE_T2.json"), "--output", str(Path(track_root) / "RESULTS.csv")]
                  if trajectories else None)
    freeze["freeze_hash"] = canonical_hash(freeze)
    path = Path(track_root) / "FREEZE.json"
    require(not p.stop_marker(track_root), "Stop requested before freeze publication")
    write_json(path, freeze, exclusive=True, readonly=True)
    return freeze


def endpoint_id(item):
    """Full state identity for a new logical endpoint in the release allow-list."""
    endpoint = item["selected"]
    return canonical_hash(dict(key=item["key"], config_hash=item["config_hash"], data_hash=item["data_hash"],
                               selected_epoch=endpoint["selected_epoch"], selected_model_hash=endpoint["selected_model_hash"],
                               readout=endpoint["readout"], evaluation_kernel=endpoint["evaluation_kernel"]))


def main(argv=None):
    from . import provenance as p
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-root", type=Path, default=TRACK_ROOT)
    parser.add_argument("--stage", choices=("2A", "2B"), default="2A")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--budget-exhausted", help="Disallowed for Stage 2B; retain an incomplete checkpoint instead")
    args = parser.parse_args(argv)
    track_root = p.validate_track_root(args.track_root)
    require(not (track_root / "FREEZE.json").exists(), "Existing freeze is immutable")
    require(args.stage == "2B", "Stage 2A deliverables are immutable after Stage 2B transition")
    require(args.budget_exhausted is None, "Stage 2B cannot freeze an incomplete roster")
    stage2b_approval(track_root)
    sources = p.verify_sources(track_root)
    refs = historical_refs(track_root)
    runs, attempts, failures = gather_runs(track_root, refs, sources)
    decision = stage2a_decision(runs, refs)
    require(not args.freeze or _stage2b_complete(decision), "Incomplete Stage 2B cannot freeze")
    tables = trajectory_tables(runs, refs)
    tables.update(selected_statistics(tables, decision, refs))
    tables["response_stage"] = response_stage_tables(runs)
    tables["roster"] = decision["roster"]
    output = track_root / "output"
    table_dir = output / "stage2b_tables"
    table_dir.mkdir(exist_ok=True)
    require(table_dir.resolve() == table_dir and table_dir.is_dir(), "Unsafe Stage 2B table directory")
    for name, rows in tables.items():
        write_csv(table_dir / f"{name}.csv", rows)
    atomic_text(table_dir / "failures.jsonl", lambda stream: stream.writelines(json.dumps(row, allow_nan=False)+"\n" for row in failures))
    summary = summary_payload(decision, tables, attempts, failures, sources, refs, track_root)
    summary["table_sha256"] = {name: sha_file(path) for name, path in summary["table_paths"].items()}
    summary["failures_sha256"] = sha_file(summary["failures_path"])
    write_json(output / "stage2b_summary.json", summary)
    if args.freeze:
        build_freeze(track_root, runs, decision, summary, sources, refs, stage=args.stage, budget_exhausted=args.budget_exhausted)
    print(json.dumps({"stage": args.stage, "screening_complete_count": decision["screening_complete_count"],
                      "formal_complete": decision["formal_complete"], "saved_weights": 0, "test_access_count": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
