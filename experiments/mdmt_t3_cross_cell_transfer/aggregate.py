"""Validation-only roster verification, selection, and paired reporting for T3."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

WORK = Path(__file__).resolve().parents[2]
ROOT = Path("/home_new/xzf/mdmt_4track_20261221")
TRACK = ROOT / "tracks/track3"
CONTROL = ROOT / "control"
TABLES = WORK / "research_report/26-12-20/tables"
STUDY = "mdmt_4track_20261221"
PROTOCOL = "v1.0-20261221"
LOCKED_SHA = "804739550a309f84c825854ece26a265cfe4e613"
PROFILES = ("ML_A00", "KR_R5")
ARMS = ("HIST", "RANDOM", "SELF", "CURRENT", "SHUFFLE")
VARIANTS = ("A0.5", "B0.5", "A0.25", "B0.25")
SEEDS = tuple(range(2022, 2027))
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
A2 = {"ML_A00": "A2_LAM_UP", "KR_R5": "A2_BASE"}
A5 = {"ML_A00": "A5_LAM_UP", "KR_R5": "A5_BASE"}
PUBLISHED = {"ML_A00": "M3OE_FIXED1_ADAPTED", "KR_R5": "HYPERGATE"}
DATASETS = {"ML_A00": "movielens", "KR_R5": "kuairand"}
STAGES = {"E1-3": range(1, 4), "E4-9": range(4, 10), "E10-25": range(10, 26),
          "E26-50": range(26, 51), "E50": (50,)}
METRICS = (
    "macro_auc", "macro_logloss", "sample_weighted_cell_auc", "sample_weighted_cell_logloss",
    "pooled_task_mean_auc", "pooled_logloss", "worst_cell_auc",
    *(f"{cell}_{metric}" for cell in CELLS for metric in ("auc", "logloss")),
    *(f"domain{d}_macro_{m}" for d in range(3) for m in ("auc", "logloss")),
    *(f"task{t}_macro_{m}" for t in range(2) for m in ("auc", "logloss")),
    *(f"task{t}_pooled_{m}" for t in range(2) for m in ("auc", "logloss")),
)
SUPPORT = tuple(f"{cell}_{m}" for cell in CELLS for m in ("n", "negative", "positives"))


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value, exclusive=False):
    """Publish an entire JSON document atomically, optionally without replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            if exclusive:
                os.link(tmp, path)
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def expected_keys():
    return [(p, a, s) for p in PROFILES for a in ARMS for s in SEEDS]


def key(item):
    return item["profile"], item["arm"], int(item["seed"])


def strict_metrics(row):
    values = {m: float(row[m]) for m in METRICS}
    require(all(math.isfinite(v) for v in values.values()), "Nonfinite metric")
    for c in CELLS:
        n, neg, pos = (int(row[f"{c}_{part}"]) for part in ("n", "negative", "positives"))
        require(n == pos + neg and pos > 0 and neg > 0, f"Invalid cell support: {c}")
        require(0 <= values[f"{c}_auc"] <= 1 and values[f"{c}_logloss"] >= 0, f"Invalid cell metric: {c}")
    for suffix in ("auc", "logloss"):
        expected = statistics.mean(values[f"{c}_{suffix}"] for c in CELLS)
        require(math.isclose(values[f"macro_{suffix}"], expected, abs_tol=1e-12, rel_tol=0),
                f"Macro mismatch: {suffix}")
    return values | {m: int(row[m]) for m in SUPPORT}


def select_epoch(rows):
    require(sorted(row["epoch"] for row in rows) == list(range(1, 51)), "Incomplete or duplicate epoch roster")
    for row in rows:
        strict_metrics(row)
    return min(rows, key=lambda r: (-r["macro_auc"], r["epoch"]))


def paired(left, right, higher=True):
    """Require the registered five paired seeds before computing any interval."""
    require(set(left) <= set(SEEDS) and set(right) <= set(SEEDS), "Unexpected seed")
    common = sorted(set(left) & set(right))
    rows = [{"seed": s, "candidate": left[s], "reference": right[s], "delta": left[s] - right[s]}
            for s in common]
    result = {"complete": common == list(SEEDS), "paired_n": len(common), "seeds": rows}
    if not result["complete"]:
        return result
    x, y, d = ([r[m] for r in rows] for m in ("candidate", "reference", "delta"))
    mean = statistics.mean(d)
    sd = statistics.stdev(d)
    margin = 2.7764451052 * sd / math.sqrt(5)
    sign = 1 if higher else -1
    return result | {
        "candidate_mean": statistics.mean(x), "candidate_sd": statistics.stdev(x),
        "reference_mean": statistics.mean(y), "reference_sd": statistics.stdev(y),
        "delta_mean": mean, "delta_sd": sd, "ci95": [mean - margin, mean + margin],
        "wins": sum(sign * v > 0 for v in d), "ties": d.count(0.0), "losses": sum(sign * v < 0 for v in d),
    }


def compare(selected, profile, candidate, reference):
    result = {}
    for m in METRICS:
        def values(arm):
            return {s: selected[(profile, arm, s)][m] for s in SEEDS
                    if (profile, arm, s) in selected and m in selected[(profile, arm, s)]}
        result[m] = paired(values(candidate), values(reference), higher="logloss" not in m)
    result["protected_cells"] = {
        c: (result[f"{c}_auc"]["delta_mean"] >= -.001 if result[f"{c}_auc"]["complete"] else None)
        for c in CELLS}
    return result


def rank(selected, profile, arms):
    def ranking(arm):
        rows = [selected.get((profile, arm, s)) for s in SEEDS]
        if any(row is None for row in rows):
            return None
        return (-statistics.mean(r["macro_auc"] for r in rows),
                statistics.mean(r["macro_logloss"] for r in rows), arms.index(arm))
    keys = {arm: ranking(arm) for arm in arms}
    if None in keys.values():
        return None
    return min(arms, key=keys.get)


def table_rows(filename, manifest):
    path = TABLES / filename
    entry = next(row for row in manifest["tables"] if row["filename"] == filename)
    require(sha_file(path) == entry["sha256"], f"Table digest differs: {filename}")
    with path.open(newline="", encoding="utf-8") as src:
        yield from csv.DictReader(src)


def references():
    """Use only the pinned Validation sources, including selected published cell data."""
    reference_path = CONTROL / "reference_manifest.json"
    require(sha_file(reference_path) == "43adc957699506716b9102678efc1360d804cfd537c3868a0e5978d868455e64",
            "Shared reference manifest differs")
    ref = read_json(reference_path)
    expect = ref["read_only_dependencies"]
    tm = TABLES / "TABLE_MANIFEST.json"
    require(sha_file(tm) == expect["exp094_table_manifest_sha256"], "EXP094 table manifest differs")
    manifest = read_json(tm)
    freeze_file = TABLES.parent / "VALIDATION_SELECTION_FROZEN.json"
    require(sha_file(freeze_file) == expect["exp094_freeze_sha256"], "EXP094 freeze file differs")
    freeze = read_json(freeze_file)
    require(freeze["split"] == "validation" and freeze["test_access_count"] == 0
            and freeze["freeze_hash"] == digest({k: v for k, v in freeze.items() if k != "freeze_hash"}),
            "Wrong EXP094 split or internal hash")
    selected, epochs = {}, {}
    for row in table_rows("validation_epochs.csv", manifest):
        p, a, s = row["profile"], row["arm_variant"], int(row["seed"])
        if p not in PROFILES or a not in ("A0_BASE", A2[p], A5[p], "A5_BASE") or row["readout"] != "ema_fast":
            continue
        require(row["split"] == "validation" and row["test_access_count"] == "0"
                and row["freeze_hash"] == freeze["freeze_hash"]
                and row["data_hash"] == ref["read_only_data"]["data_hash"][DATASETS[p]], "Wrong historical identity")
        epochs.setdefault((p, a, s), []).append(strict_metrics(row) | {
            "epoch": int(row["epoch"]), "model_hash": row["model_hash"], "row_order_hash": row["row_order_hash"],
            "evaluation_kernel": row["evaluation_kernel"], "init_hash": row["init_hash"]})
    for row in table_rows("validation_selected.csv", manifest):
        k = row["profile"], row["arm_variant"], int(row["seed"])
        if k not in epochs or row["readout"] != "ema_fast":
            continue
        require(k not in selected and row["split"] == "validation" and row["endpoint_rule"] == "selected"
                and row["freeze_hash"] == freeze["freeze_hash"], "Historical selection duplicate or identity mismatch")
        best = select_epoch(epochs[k])
        require(int(row["selected_epoch"]) == best["epoch"] and row["selected_model_hash"] == best["model_hash"]
                and strict_metrics(row) == {m: best[m] for m in (*METRICS, *SUPPORT)}, "Historical early peak mismatch")
        pin = ref["reusable_exp094_baselines"][k[0]].get(k[1])
        if pin:
            seed = str(k[2])
            require(pin["validation_per_seed_epoch"][seed] == best["epoch"]
                    and pin["validation_per_seed_model_hash"][seed] == best["model_hash"]
                    and pin["validation_per_seed_auc"][seed] == best["macro_auc"]
                    and math.isclose(pin["validation_per_seed_logloss"][seed], best["macro_logloss"], abs_tol=1e-15),
                    "Shared reference identity mismatch")
        selected[k] = best
    require(set(selected) == set(epochs), "Missing historical selection")
    domain_rows, groups = [], {}
    for row in table_rows("domain_attributes.csv", manifest):
        if row["split"] not in ("train", "validation"):
            continue
        domain_rows.append(row)
        p = next((p for p in PROFILES if DATASETS[p] == row["dataset"]), None)
        if (p is None or row["split"] != "validation" or row["reference"] != PUBLISHED[p]
                or row["readout"] != "online" or row["reference_protocol"] != "FULLTRAIN_NATURAL80_10_10/AUC_SELECTED_V1"):
            continue
        groups.setdefault((p, PUBLISHED[p], int(row["seed"])), []).append(row)
    for k, rows in groups.items():
        require(len(rows) == 6 and {(int(r["d"]), int(r["t"])) for r in rows} == set(
            (d, t) for d in range(3) for t in range(2)) and len({r["model_hash"] for r in rows}) == 1
            and len({r["epoch"] for r in rows}) == 1, "Published endpoint incomplete or mixed")
        values = {"epoch": int(rows[0]["epoch"]), "model_hash": rows[0]["model_hash"], "readout": "online"}
        for r in rows:
            c = f"d{r['d']}t{r['t']}"
            values.update({f"{c}_auc": float(r["auc"]), f"{c}_logloss": float(r["logloss"]),
                           f"{c}_n": int(r["n"]), f"{c}_negative": int(r["negatives"]), f"{c}_positives": int(r["positives"])})
        for m in ("auc", "logloss"):
            values[f"macro_{m}"] = statistics.mean(values[f"{c}_{m}"] for c in CELLS)
            for d in range(3):
                values[f"domain{d}_macro_{m}"] = statistics.mean(values[f"d{d}t{t}_{m}"] for t in range(2))
            for t in range(2):
                values[f"task{t}_macro_{m}"] = statistics.mean(values[f"d{d}t{t}_{m}"] for d in range(3))
            values[f"sample_weighted_cell_{m}"] = sum(values[f"{c}_{m}"] * values[f"{c}_n"] for c in CELLS) / sum(
                values[f"{c}_n"] for c in CELLS)
        values["worst_cell_auc"] = min(values[f"{c}_auc"] for c in CELLS)
        selected[k] = values
    require(all((p, PUBLISHED[p], s) in selected for p in PROFILES for s in SEEDS), "Missing published endpoint")
    return selected, epochs, domain_rows, {"file_sha256": sha_file(freeze_file), "freeze_hash": freeze["freeze_hash"],
                                            "table_manifest_sha256": sha_file(tm)}


def count_vector(values, size, label):
    require(isinstance(values, list) and len(values) == size
            and all(type(v) is int and v >= 0 for v in values), f"Invalid {label} counts")
    return values


def finite_vector(values, size, label):
    require(isinstance(values, list) and len(values) == size
            and all(type(v) in (int, float) and math.isfinite(v) for v in values), f"Invalid {label} values")
    return values


def validate_selection(selection, config, domain_rows, epoch, arm, variant, mode, prior):
    """Reconcile all scheduled events with the selector's real action and epoch counters."""
    units = config["steps_per_epoch"]
    active = units if epoch >= 4 else 0
    expected_steps = list(range((epoch - 1) * units + 1, epoch * units + 1, 4)) if active else []
    scheduled = len(expected_steps)
    variants = VARIANTS if mode == "force-vat" else (variant,)
    require(selection["active_steps"] == active and selection["scheduled_steps"] == scheduled
            and selection["panel_forwards"] == 4 * scheduled and selection["panel_vjps"] == 8 * scheduled
            and set(selection["variants"]) == set(variants), f"E{epoch}: selection counter/variant mismatch")
    events = selection["decisions"]
    require([event["step"] for event in events] == expected_steps, f"E{epoch}: incomplete scheduled event geometry")
    tallies = {v: [{field: 0 for field in (
        "eligible_decisions", "eligible_rows", "vat_decisions", "switched_decisions", "switched_rows",
        "hist_switch", "hist_vs_self", "hist_vs_current", "hist_vs_shuffle", "hist_vs_random")}
        for _ in range(3)] for v in variants}
    scheduled_rows, actual_rows, degenerate_rows = [0] * 3, [0] * 3, [0] * 3
    eligible_steps = dict.fromkeys(variants, 0)
    lag_pairs = {v: [] for v in variants}
    lag_possible = dict.fromkeys(variants, 0)
    for event in events:
        step = event["step"]
        counts = count_vector(event["counts"], 3, "domain")
        panel = count_vector(event["panel_counts"], 3, "panel")
        radii = count_vector(event["radius_support"], 3, "radius")
        degeneracy = count_vector(event["degeneracy"], 3, "degenerate")
        expected_rows = config["tail_rows"] if step == epoch * units else config["batch_size"]
        require(event["epoch"] == epoch and sum(counts) == expected_rows
                and panel == [min(n, 32) for n in counts]
                and all(r <= p and g <= n for r, p, g, n in zip(radii, panel, degeneracy, counts))
                and set(event["variants"]) == set(variants), f"E{epoch} step {step}: panel identity differs")
        clean = finite_vector(event["clean_norm"], 6, "clean norm")
        candidate = event["candidate_norm"]
        require(len(candidate) == 3, "Invalid candidate roster")
        for norms in candidate:
            finite_vector(norms, 6, "candidate norm")
        require(all(n >= 0 for n in clean) and all(n >= 0 for norms in candidate for n in norms),
                "Negative gradient norm")
        shuffle = count_vector(event["shuffle_ids"], 6, "shuffle identity")
        require(all(n < 44 for n in shuffle), "Unregistered shuffle identity")
        common_valid = (all(n >= 8 for n in panel) and all(n > 0 for n in radii)
                        and all(n > 1e-12 for n in clean)
                        and all(n > 1e-12 for norms in candidate for n in norms))
        # History count, support and age can be reconstructed from the preceding
        # scheduled clean observations, regardless of the half-life. Norms may
        # legitimately differ between half-lives.
        ages = [step - last if last is not None else None for last in prior["last"]]
        for v in variants:
            detail = event["variants"][v]
            history = detail["history"]
            norms = finite_vector(history["norm"], 6, "history norm")
            require(all(n >= 0 for n in norms) and history["age"] == ages
                    and history["q"] == prior["q"] and history["w"] == prior["w"], "History coverage differs")
            eligible = common_valid and all(
                age is not None and 1 <= age <= units and q >= 2 and w >= 16 and n > 1e-12
                for age, q, w, n in zip(ages, history["q"], history["w"], norms))
            require(detail["eligible"] is eligible and bool(detail["reason"]) == (not eligible), "Eligibility differs")
            actions = detail["actions"]
            require(set(actions) == set((*ARMS, "ACTUAL")), "Incomplete action roster")
            for choices in actions.values():
                require(all(x <= 2 for x in count_vector(choices, 3, "action")), "Unknown candidate index")
            expected_actual = [0, 0, 0] if mode == "force-vat" else actions[arm]
            require(actions["ACTUAL"] == expected_actual, "Actual treatment action differs")
            if eligible:
                eligible_steps[v] += 1
                scores = detail["scores"]
                require(set(scores) == {"HIST", "CURRENT", "SHUFFLE"}, "Incomplete score roster")
                for rule, matrix in scores.items():
                    require(len(matrix) == 3, "Score domain roster differs")
                    for d, candidates in enumerate(matrix):
                        require(len(candidates) == 3, "Score candidate roster differs")
                        for groups in candidates:
                            finite_vector(groups, 5, "group score")
                        require(candidates[0] == [0] * 5
                                and all(g[4] == min(g[:4]) for g in candidates), "Invalid VAT or minimum score")
                        require(actions[rule][d] == max(range(3), key=lambda i: candidates[i][4]),
                                "Action differs from registered score rule")
                        if rule == "HIST":
                            require(actions["SELF"][d] == max(range(3), key=lambda i: candidates[i][0]),
                                    "SELF action differs from registered score rule")
                for d, n in enumerate(counts):
                    tally = tallies[v][d]
                    action, hist = actions["ACTUAL"][d], actions["HIST"][d]
                    tally["eligible_decisions"] += 1
                    tally["eligible_rows"] += n
                    tally["vat_decisions"] += action == 0
                    tally["switched_decisions"] += action != 0
                    tally["switched_rows"] += n * (action != 0)
                    tally["hist_switch"] += hist != 0
                    for rule in ARMS[1:]:
                        tally[f"hist_vs_{rule.lower()}"] += hist != actions[rule][d]
            else:
                require(detail["scores"] is None and all(choices == [0] * 3 for choices in actions.values()),
                        "Ineligible event did not fall back to VAT")
            previous_step = prior["scheduled"]
            possible = previous_step is not None and previous_step + 4 == step
            evaluated = possible and eligible and prior["eligible"].get(v, False)
            lag_possible[v] += possible
            if evaluated:
                lag_pairs[v].append((previous_step, step, prior["counts"], prior["actions"][v]))
            status = "evaluated" if evaluated else ("missing_support" if possible else "no_preceding_schedule")
            require(detail["lag_status"] == status, "One-hop status differs")
        for d, n in enumerate(counts):
            scheduled_rows[d] += n
            degenerate_rows[d] += degeneracy[d]
            actual_rows[d] += n * (event["variants"][variant]["actions"]["ACTUAL"][d] != 0)
        for b, norm in enumerate(clean):
            n = panel[b // 2]
            if n >= 8 and norm > 1e-12:
                reset = ages[b] is None or ages[b] > units
                prior["q"][b] = 1 if reset else prior["q"][b] + 1
                prior["w"][b] = n if reset else prior["w"][b] + n
                prior["last"][b] = step
        prior.update(scheduled=step, counts=counts,
                     eligible={v: event["variants"][v]["eligible"] for v in variants},
                     actions={v: event["variants"][v]["actions"] for v in variants})

    domains = selection["domains"]
    require([d["domain"] for d in domains] == [0, 1, 2], "Wrong epoch domain roster")
    for d, domain in enumerate(domains):
        n = domain_rows[d] if active else 0
        require(domain["active_rows"] == n and domain["scheduled_rows"] == scheduled_rows[d] <= n
                and domain["actual_nonvat_rows"] == actual_rows[d]
                and domain["actual_vat_rows"] == n - actual_rows[d]
                and 0 <= domain["changed_radius_rows"] <= actual_rows[d]
                and domain["degenerate_rows"] == degenerate_rows[d], "Actual domain row counters differ")
    for v in variants:
        stat = selection["variants"][v]
        require(stat["eligible_steps"] == eligible_steps[v] and
                [{k: value for k, value in d.items() if k != "domain"} for d in stat["domains"]] == tallies[v]
                and [d["domain"] for d in stat["domains"]] == [0, 1, 2], "Variant decision counters differ")
        lag = stat["lag"]
        require(lag["possible_pairs"] == lag_possible[v] and lag["eligible_pairs"] == len(lag_pairs[v])
                and lag["missing_pairs"] == lag_possible[v] - len(lag_pairs[v])
                and [(e["source_step"], e["target_step"], e["counts"], e["actions"])
                     for e in lag["events"]] == lag_pairs[v], "One-hop receipt coverage differs")


def validate_timing(row, config):
    train = row["train"]
    require(math.isfinite(row["wall_seconds"]) and row["wall_seconds"] > 0
            and math.isfinite(train["train_seconds"]) and train["train_seconds"] > 0,
            "Invalid epoch timing")
    timing = train["timing"]
    if row["epoch"] <= 3:
        require(timing == {}, "Unexpected clean-epoch selector timing")
        return
    expected = {}
    for batch in range(config["steps_per_epoch"]):
        rows = config["tail_rows"] if batch == config["steps_per_epoch"] - 1 else config["batch_size"]
        label = "scheduled" if batch % 4 == 0 else "native"
        label += "_full" if rows == config["batch_size"] else "_tail"
        count, seen = expected.get(label, (0, 0))
        expected[label] = count + 1, seen + rows
    require({label for label, value in timing.items() if isinstance(value, dict)} == set(expected),
            "Missing scheduled/native timing categories")
    for label, (steps, rows) in expected.items():
        item = timing[label]
        seconds = item["seconds"]
        require(item["steps"] == steps and item["rows"] == rows
                and math.isfinite(seconds) and seconds > 0
                and math.isclose(item["wall_ms_per_1000_steps"], seconds * 1e6 / steps),
                "Timing geometry differs")
    require("scheduled_increment_ms_per_1000_steps" in timing and "mixed_full_ms_per_1000_steps" in timing
            and math.isclose(timing["scheduled_increment_ms_per_1000_steps"],
                             timing["scheduled_full"]["wall_ms_per_1000_steps"] -
                             timing["native_full"]["wall_ms_per_1000_steps"], abs_tol=1e-9)
            and math.isclose(timing["mixed_full_ms_per_1000_steps"],
                            sum(timing[k]["seconds"] for k in ("scheduled_full", "native_full")) * 1e6 /
                            sum(timing[k]["steps"] for k in ("scheduled_full", "native_full"))),
            "Derived cadence timing differs")


def load_attempt(path):
    """Reject incomplete, altered, mixed-key, or inconsistently selected attempts."""
    receipt = read_json(path)
    require(receipt["complete"] is True and receipt["saved_weights"] == receipt["test_access_count"] == 0,
            f"Invalid receipt: {path}")
    profile, arm, seed = key(receipt)
    from . import provenance as prov

    variant, mode = receipt["variant"], receipt["mode"]
    require(profile in PROFILES and seed in SEEDS and variant in VARIANTS, "Unknown trajectory tuple")
    require((mode == "force-vat" and arm == "FORCE_VAT" and seed == 2022)
            or (mode == "formal" and arm in ARMS), "Unknown treatment identity")
    config = prov.config(profile, seed)
    native_key = prov.native_key(profile, seed)
    expected = dict(study_id=STUDY, track_id="T3", protocol_version=PROTOCOL, locked_sha=LOCKED_SHA,
                    dataset=DATASETS[profile], split="validation", readout="ema_fast",
                    source_hash=prov.source_hash(), config_hash=digest(config),
                    data_hash=prov.p.DATA_HASH[DATASETS[profile]], init_hash=prov.p.expected_init(native_key),
                    saved_weights=0, test_access_count=0, attempt=str(path.parent))
    require(all(receipt[name] == value for name, value in expected.items())
            and receipt["epochs"] == 50 and receipt["optimizer_steps"] == config["expected_updates"]
            and receipt["exit_code"] == 0 and math.isfinite(receipt["wall_seconds"])
            and receipt["wall_seconds"] > 0, "Completion identity or budget differs")
    folder = path.parent
    require(sha_file(folder / "run_manifest.json") == receipt["manifest_sha256"], "Run manifest mismatch")
    manifest = read_json(folder / "run_manifest.json")
    for field in (*expected, "profile", "arm", "seed", "variant", "mode"):
        require(manifest[field] == receipt[field], f"Manifest key mismatch: {field}")
    require(digest(manifest["config"]) == expected["config_hash"]
            and digest(manifest["data_receipt"]) == digest(prov.p.DATA_PINS[DATASETS[profile]])
            and all(manifest["sources"].get(name) == value for name, value in prov.package_sources().items()),
            "Manifest source, configuration or input pin differs")
    runtime = manifest["runtime"]
    require(all(runtime[name] == prov.REFERENCE["python_runtime"][name] for name in
                ("python", "interpreter", "torch", "cuda", "lock_sha256")),
            "Runtime identity differs")
    references = prov.reference_rows(profile, seed)
    prior = dict(last=[None] * 6, q=[0] * 6, w=[0] * 6, scheduled=None, eligible={})
    domain_rows = prov.p.r7.TRAIN_COUNTS[DATASETS[profile]]
    require(set(receipt["epoch_sha256"]) == {str(e) for e in range(1, 51)}, "Incomplete receipt roster")
    rows, raw = [], []
    for epoch in range(1, 51):
        log = folder / f"epoch_{epoch:03d}.json"
        require(sha_file(log) == receipt["epoch_sha256"][str(epoch)], f"Epoch digest mismatch: {log}")
        row = read_json(log)
        require(row["epoch"] == epoch and row["test_access_count"] == row["saved_weights"] == 0
                and set(row["evaluations"]) == {"ema_fast"}, "Wrong epoch receipt")
        reference = references[epoch]
        train = row["train"]
        counters = ("updates", "optimizer_steps", "backward_calls", "ema_updates", "ema_fast_updates",
                    "ema_teacher_updates", "exposure_rows", "covered_rows", "embedding_forwards",
                    "embedding_rows", "natural_forwards", "natural_rows", "perturbed_forwards", "perturbed_rows",
                    "probe_forwards", "probe_rows", "teacher_forwards", "teacher_rows", "student_clean_forwards",
                    "student_clean_rows", "teacher_base_forwards", "teacher_base_rows", "autograd_grad_calls", "forward_calls")
        require(all(train[k] == int(reference[k]) for k in counters)
                and train["row_order_hash"] == reference["row_order_hash"]
                and row["evaluation_kernel"] == reference["evaluation_kernel"], "Native epoch counter/identity differs")
        validate_selection(row["selection"], config, domain_rows, epoch, arm, variant, mode, prior)
        validate_timing(row, config)
        if epoch >= 4:
            require(all(train[k] == row["selection"][k] for k in ("panel_forwards", "panel_vjps")),
                    "Trainer panel counters differ")
        m = row["evaluations"]["ema_fast"]
        require(all(m[k] == int(reference[k]) for k in SUPPORT), "Frozen Validation support differs")
        if mode == "force-vat" or epoch <= 3:
            require(m["model_hash"] == reference["model_hash"] and
                    all(m[k] == float(reference[k]) for k in METRICS), "Native Fast parity differs")
        rows.append(strict_metrics(m) | {"epoch": epoch, "model_hash": m["model_hash"],
                    "evaluation_kernel": row["evaluation_kernel"], "row_order_hash": row["train"]["row_order_hash"]})
        raw.append(row)
    best = select_epoch(rows)
    require(receipt["selected_epoch"] == best["epoch"] and receipt["selected_model_hash"] == best["model_hash"]
            and receipt["evaluation_kernel"] == best["evaluation_kernel"]
            and strict_metrics(receipt["metrics"]) == {m: best[m] for m in (*METRICS, *SUPPORT)},
            "Incorrect independent peak or same-state metric")
    require(receipt["row_order_hashes"] == [r["row_order_hash"] for r in rows]
            and digest(receipt["row_order_hashes"]) == receipt["row_order_digest"] == prov.p.expected_order(native_key),
            "Row order receipts differ")
    return receipt | {"attempt": str(folder), "receipt_sha256": sha_file(path)}, rows, raw


def attempts(output, mode):
    result, failures = {}, []
    for p in PROFILES:
        for a in ("FORCE_VAT",) if mode == "force-vat" else ARMS:
            for s in SEEDS:
                for folder in sorted((output / p / a / f"s{s}").glob("attempt*")):
                    path = folder / "validation_frozen.json"
                    if not path.is_file() or read_json(path).get("complete") is not True:
                        failures.append({"key": [p, a, s], "attempt": str(folder), "complete": False})
                        continue
                    record = load_attempt(path)
                    k = (p, a, s)
                    require(key(record[0]) == k and record[0]["mode"] == mode, "Attempt path disagrees with key")
                    require(k not in result, f"Duplicate complete attempts: {k}")
                    result[k] = record
    return result, failures


def stage_compare(left, right):
    """Compare common epochs and each trajectory-relative peak offset."""
    out = {}
    for label, es in STAGES.items():
        out[label] = {m: [] for m in METRICS}
        for m in METRICS:
            if all(m in left[e - 1] and m in right[e - 1] for e in es):
                out[label][m] = [left[e - 1][m] - right[e - 1][m] for e in es]
        out[label] = {m: {"count": len(v), "mean_delta": statistics.mean(v) if v else None}
                      for m, v in out[label].items()}
    lp, rp = select_epoch(left)["epoch"], select_epoch(right)["epoch"]
    for label, lr, rr in (
        ("peak-1", [lp - 1], [rp - 1]), ("peak", [lp], [rp]), ("peak+1", [lp + 1], [rp + 1]),
        ("prepeak", range(1, lp), range(1, rp)), ("postpeak", range(lp + 1, 51), range(rp + 1, 51)),
    ):
        la = [left[e - 1] for e in lr if 1 <= e <= 50]
        ra = [right[e - 1] for e in rr if 1 <= e <= 50]
        out[label] = {"candidate_n": len(la), "reference_n": len(ra),
                      "metrics": {m: statistics.mean(r[m] for r in la) - statistics.mean(r[m] for r in ra)
                                  if la and ra else None for m in METRICS}}
    return out


def distribution(values):
    if not values:
        return {"n": 0}
    vals = sorted(values)
    # Empirical quantiles use observed FP32 values, without interpolation.
    return {"n": len(vals), "sum": math.fsum(vals), "sum_sq": math.fsum(v * v for v in vals),
            "mean": statistics.mean(vals), "positive": sum(v > 0 for v in vals),
            "zero": vals.count(0.0), "negative": sum(v < 0 for v in vals),
            "quantiles": {str(q): vals[max(0, math.ceil(q * len(vals)) - 1)]
                          for q in (0, .01, .05, .25, .5, .75, .95, .99, 1)}}


def decision_summary(raw, variant):
    eligibility = switched = switch_rows = scheduled = active_rows = eligible_rows = actual_switched_rows = 0
    scheduled_steps = 0
    eligible_steps = 0
    differences = dict.fromkeys(("SELF", "CURRENT", "SHUFFLE", "RANDOM"), 0)
    scores = {}
    for row in raw:
        selection = row.get("selection") or {}
        active_rows += sum(d["active_rows"] for d in selection.get("domains", []))
        scheduled_steps += selection.get("scheduled_steps", len(selection.get("decisions", [])))
        eligible_steps += sum(bool(event["variants"][variant]["eligible"]) for event in selection.get("decisions", []))
        actual_switched_rows += sum(d["actual_nonvat_rows"] for d in selection.get("domains", []))
        for event in selection.get("decisions", []):
            d = event["variants"][variant]
            scheduled += sum(n > 0 for n in event["counts"])
            for domain, n in enumerate(event["counts"]):
                # Eligibility is common for all active source domains. Missing
                # domains must not inflate the opportunity denominator.
                eligible = d["eligible"]
                if isinstance(eligible, list):
                    eligible = eligible[domain]
                if not eligible or not n:
                    continue
                eligibility += 1
                eligible_rows += n
                action = d["actions"]["HIST"][domain]
                switched += action != 0
                switch_rows += n * (action != 0)
                for rule in differences:
                    differences[rule] += action != d["actions"][rule][domain]
                for candidate, groups in enumerate(d["scores"]["HIST"][domain]):
                    for group, value in zip(("J", "O", "F", "H", "Q"), groups, strict=True):
                        if value is not None:
                            scores.setdefault(f"d{domain}/k{candidate}/{group}", []).append(value)
                            scores.setdefault(f"all/k{candidate}/{group}", []).append(value)
    rate = switched / eligibility if eligibility else None
    return {"scheduled_steps": scheduled_steps, "eligible_steps": eligible_steps,
            "scheduled_domain_decisions": scheduled, "eligible_domain_decisions": eligibility,
            "eligible_rows": eligible_rows, "switched_domain_decisions": switched,
            "hist_switch_rate": rate, "hist_vs_control_different_decisions": differences,
            "hist_vs_control_different_decision_rates": {m: n / eligibility if eligibility else None
                                                        for m, n in differences.items()},
            "hist_simulated_switch_rows": switch_rows, "active_rows": active_rows,
            "hist_simulated_nonvat_active_row_fraction": switch_rows / active_rows if active_rows else None,
            "actual_nonvat_active_row_fraction": actual_switched_rows / active_rows if active_rows else None,
            "score_distributions": {label: distribution(v) for label, v in scores.items()},
            "action_gate": rate is not None and rate >= .01 and all(differences[m] >= 1 for m in ("SELF", "CURRENT", "SHUFFLE"))}


def lag_summary(raw, variant):
    """Summarize actual paired one-hop source-domain observations, not seed replications."""
    by_rule, paired_rules, switched_only, immediate, sign, weighted = {}, {}, {}, {}, {}, {}
    paired_switched = {}
    for row in raw:
        selection = row.get("selection") or {}
        data = selection.get("variants", {}).get(variant, {}).get("lag", {})
        for event in data.get("events", []):
            require(event["target_step"] == event["source_step"] + 4, "Lag observation skipped a scheduled hop")
            for domain, n in enumerate(event["counts"]):
                scores = event["scores"]
                if not n:
                    continue
                for rule, domain_scores in scores.items():
                    group_values = domain_scores[domain]
                    if group_values is None:
                        continue
                    for group, val in zip(("J", "O", "F", "H", "cross"), group_values, strict=True):
                        if val is None:
                            continue
                        label = f"{rule}/{group}"
                        by_rule.setdefault(label, []).append(val)
                        weighted.setdefault(label, []).append((n, val))
                        orig = event["immediate"][rule][domain]
                        if orig is not None:
                            i = orig[("J", "O", "F", "H", "cross").index(group)]
                            if i is not None:
                                immediate.setdefault(label, []).append(i)
                                pair = (("+" if i > 0 else "-" if i < 0 else "0"),
                                        ("+" if val > 0 else "-" if val < 0 else "0"))
                                counts = sign.setdefault(label, {})
                                counts["".join(pair)] = counts.get("".join(pair), 0) + 1
                        if event["actions"][rule][domain] != 0:
                            switched_only.setdefault(label, []).append(val)
                        if rule != "HIST" and scores["HIST"][domain] is not None:
                            h = scores["HIST"][domain][("J", "O", "F", "H", "cross").index(group)]
                            if h is not None:
                                paired_rules.setdefault(label, []).append(h - val)
                                if event["actions"]["HIST"][domain] != 0:
                                    paired_switched.setdefault(label, []).append(h - val)
    return {
        "lag": {label: distribution(v) for label, v in by_rule.items()},
        "lag_row_weighted": {label: {"rows": sum(n for n, _ in v), "mean": math.fsum(n * x for n, x in v) / sum(n for n, _ in v)}
                             for label, v in weighted.items()},
        "immediate": {label: distribution(v) for label, v in immediate.items()},
        "immediate_to_lag_sign": sign,
        "nonzero_same_sign_fraction": {label: (counts.get("++", 0) + counts.get("--", 0)) /
                                      sum(counts.get(k, 0) for k in ("++", "+-", "-+", "--"))
                                      if sum(counts.get(k, 0) for k in ("++", "+-", "-+", "--")) else None
                                      for label, counts in sign.items()},
        "nonvat_lag": {label: distribution(v) for label, v in switched_only.items()},
        "paired_hist_minus_rule": {label: distribution(v) for label, v in paired_rules.items()},
        "paired_hist_minus_rule_hist_switched": {label: distribution(v) for label, v in paired_switched.items()},
    }


def gate(output):
    from . import provenance as prov

    ref, old_epochs, _, identity = references()
    runs, failures = attempts(output, "force-vat")
    source_hash = prov.source_hash()
    require(set(runs) <= {(p, "FORCE_VAT", 2022) for p in PROFILES}, "Unexpected screening key")
    require(all(r[0]["source_hash"] == source_hash for r in runs.values()), "Mixed screening source identity")
    results = {}
    for profile in PROFILES:
        k = profile, "FORCE_VAT", 2022
        if k not in runs:
            results[profile] = {"complete": False}
            continue
        receipt, rows, raw = runs[k]
        old_key = profile, A2[profile], 2022
        old = old_epochs[old_key]
        by_epoch = [
            {"epoch": r["epoch"], "model_hash_match": r["model_hash"] == o["model_hash"],
             "row_order_match": r["row_order_hash"] == o["row_order_hash"],
             "evaluation_kernel_match": r["evaluation_kernel"] == o["evaluation_kernel"]}
            for r, o in zip(rows, old, strict=True)]
        parity = (receipt["init_hash"] == old[0]["init_hash"] and all(
            all(v for name, v in row.items() if name != "epoch") for row in by_epoch)
                  and receipt["selected_epoch"] == ref[old_key]["epoch"]
                  and receipt["selected_model_hash"] == ref[old_key]["model_hash"])
        active = [r for r in raw if r["epoch"] >= 4]
        steps = sum(r["selection"]["active_steps"] for r in active)
        scheduled = sum(r["selection"]["scheduled_steps"] for r in active)
        expected = prov.config(profile, 2022)
        require(steps == 47 * expected["steps_per_epoch"] and scheduled == steps // 4,
                "Gate requires complete active and scheduled update coverage")
        wall = sum(r["wall_seconds"] for r in active)
        step_seconds = sum(item["seconds"] for r in active for item in r["train"]["timing"].values()
                           if isinstance(item, dict))
        train_seconds = sum(r["train"]["train_seconds"] for r in active)
        results[profile] = {"complete": True, "parity_passed": parity, "epoch_comparison": by_epoch,
                            "attempt": receipt["attempt"], "receipt_sha256": receipt["receipt_sha256"],
                            "variants": {v: decision_summary(raw, v) for v in VARIANTS},
                            "active_steps": steps, "scheduled_steps": scheduled,
                            "optimizer_steps": receipt["optimizer_steps"], "active_epoch_wall_seconds": wall,
                            "wall_seconds_per_1000_active_updates": wall * 1000 / steps if steps else None,
                            "active_training_seconds": train_seconds, "active_step_seconds": step_seconds,
                            "train_seconds_per_1000_active_updates": train_seconds * 1000 / steps,
                            "step_seconds_per_1000_active_updates": step_seconds * 1000 / steps,
                            "total_epoch_wall_seconds": sum(r["wall_seconds"] for r in raw),
                            "resources_by_epoch": [r["resources"] for r in raw]}
        require(all(v["actual_nonvat_active_row_fraction"] == 0 and v["scheduled_steps"] == scheduled
                    for v in results[profile]["variants"].values()), "Screening real action is not fixed to VAT")
    parity_ok = all(results[p]["complete"] and results[p]["parity_passed"] for p in PROFILES)
    rule = next((v for v in VARIANTS if parity_ok and all(
        results[p]["variants"][v]["action_gate"] for p in PROFILES)), None)
    return {"study_id": STUDY, "track_id": "T3", "stage": "2A", "profiles": results, "source_hash": source_hash,
            "reference": identity, "failed_attempts": failures, "parity_passed": parity_ok,
            "action_gate_variant": rule, "kr_timing_requires_supervisor_decision": True,
            "formal_launch_authorized": False,
            "formal_roster_if_supervisor_approves": [list(k) for k in expected_keys() if k[0] == "ML_A00"],
            "pending_kr_roster": [list(k) for k in expected_keys() if k[0] == "KR_R5"]}


def validate_locked_gate(gate_receipt, variant, source_hash):
    confirmed = read_json(gate_receipt)
    require(confirmed["study_id"] == STUDY and confirmed["track_id"] == "T3"
            and confirmed["parity_passed"] is True and confirmed["action_gate_variant"] == variant
            and confirmed["source_hash"] == source_hash and confirmed["formal_launch_authorized"] is True
            and all(confirmed["profiles"][p]["complete"] is True
                    and confirmed["profiles"][p]["parity_passed"] is True
                    and confirmed["profiles"][p]["variants"][variant]["action_gate"] is True for p in PROFILES),
            "Formal source or variant differs from confirmed gate")
    return confirmed


def formal_summary(output, variant, profiles=("ML_A00",)):
    from . import provenance as prov

    require(variant in VARIANTS, "Require pre-registered variant")
    selected, epochs, domain_rows, ref_identity = references()
    runs, failures = attempts(output, "formal")
    expected = set(expected_keys())
    require(set(runs) <= expected, "Unexpected formal roster")
    gate_sha256 = None
    source_hash = prov.source_hash()
    if runs or failures:
        gate_path = TRACK / "output/parity_check.json"
        validate_locked_gate(gate_path, variant, source_hash)
        gate_sha256 = sha_file(gate_path)
        roster = read_json(TRACK / "state/FORMAL_ROSTER.json")
        registered = [tuple(k) for k in roster["keys"]]
        require(roster["study_id"] == STUDY and roster["track_id"] == "T3"
                and roster["gate_passed"] is True and roster["variant"] == variant
                and roster["source_hash"] == source_hash and roster["parity_sha256"] == gate_sha256
                and len(registered) == len(expected) and set(registered) == expected,
                "Formal roster disregards confirmed gate")
    pins = read_json(CONTROL / "reference_manifest.json")
    # Native comparator init, split and row-order keys are checked at each formal seed.
    new = {}
    for k, (receipt, rows, raw) in runs.items():
        p, _, s = k
        require(receipt["variant"] == variant, "Mixed formal variants")
        old = epochs[p, A2[p], s]
        require(receipt["data_hash"] == pins["read_only_data"]["data_hash"][DATASETS[p]]
                and receipt["init_hash"] == old[0]["init_hash"]
                and [r["row_order_hash"] for r in rows] == [r["row_order_hash"] for r in old]
                and [r["evaluation_kernel"] for r in rows] == [r["evaluation_kernel"] for r in old],
                f"Native training identity differs: {k}")
        for row, ref in zip(rows, old, strict=True):
            require(all(row[m] == ref[m] for m in SUPPORT), f"Validation support differs: {k}")
        selected[k], epochs[k] = select_epoch(rows), rows
        new[k] = receipt
    if new:
        require(len({r["source_hash"] for r in new.values()}) == 1, "Mixed source identity")
    results = {}
    for p in profiles:
        strongest = rank(selected, p, ("RANDOM", "SELF", "CURRENT"))
        strongest_all = rank(selected, p, ARMS[1:])
        pairs = [("HIST", A2[p])]
        if strongest:
            pairs.append(("HIST", strongest))
        pairs.extend([("HIST", PUBLISHED[p]), *(("HIST", arm) for arm in ARMS[1:]),
                      *((arm, A2[p]) for arm in ARMS[1:]),
                      ("HIST", "A0_BASE"), ("HIST", A5[p]), ("HIST", "A5_BASE")])
        pairs = list(dict.fromkeys(pairs))
        results[p] = {
            "complete": all((p, a, s) in new for a in ARMS for s in SEEDS),
            "strongest_simple_control": strongest, "strongest_four_control": strongest_all,
            "comparisons": {f"{a}-{b}": compare(selected, p, a, b) for a, b in pairs},
            "stages": {f"{a}-{b}": {str(s): stage_compare(epochs[p, a, s], epochs[p, b, s])
                                    for s in SEEDS if (p, a, s) in epochs and (p, b, s) in epochs}
                       for a, b in pairs},
            "e50_count": {a: sum(selected[p, a, s]["epoch"] == 50 for s in SEEDS if (p, a, s) in selected)
                          for a in (*ARMS, "A0_BASE", A2[p], A5[p], "A5_BASE")},
            "diagnostics": {f"{a}/{s}": {
                "action": decision_summary(runs[p, a, s][2], variant),
                "lag": lag_summary(runs[p, a, s][2], variant),
                "selection_by_epoch": [
                    {"epoch": r["epoch"], "statistics": {k: v for k, v in (r.get("selection") or {}).items()
                     if k not in ("variants", "decisions")},
                     "variant_statistics": {k: v for k, v in (r.get("selection") or {}).get("variants", {}).get(variant, {}).items()
                     if k != "lag"}, "lag_transfer": (r.get("selection") or {}).get("variants", {}).get(variant, {}).get("lag", {}).get("transfer", {}),
                     "lag_summary": (r.get("selection") or {}).get("variants", {}).get(variant, {}).get("lag", {}).get("summary", {}),
                     "lag_coverage": {k: v for k, v in (r.get("selection") or {}).get("variants", {}).get(variant, {}).get("lag", {}).items()
                                      if k in ("missing_pairs", "possible_pairs", "eligible_pairs")}}
                    for r in runs[p, a, s][2]
                ],
                "epoch_resources": [r["resources"] for r in runs[p, a, s][2]],
                "train": [r["train"] for r in runs[p, a, s][2]],
                "epoch_wall_seconds": [r["wall_seconds"] for r in runs[p, a, s][2]],
            } for a in ARMS for s in SEEDS if (p, a, s) in runs},
        }
        hist_lag = results[p]["diagnostics"]
        results[p]["hist_one_hop_cross_domain"] = {
            str(s): hist_lag.get(f"HIST/{s}", {}).get("lag", {}).get("lag", {}).get("HIST/cross", {})
            for s in SEEDS}
        results[p]["hist_one_hop_paired"] = {
            rule: {str(s): hist_lag.get(f"HIST/{s}", {}).get("lag", {}).get("paired_hist_minus_rule", {}).get(f"{rule}/cross", {})
                   for s in SEEDS} for rule in ARMS[1:]}
        results[p]["hist_one_hop_paired_hist_switched"] = {
            rule: {str(s): hist_lag.get(f"HIST/{s}", {}).get("lag", {}).get("paired_hist_minus_rule_hist_switched", {}).get(f"{rule}/cross", {})
                   for s in SEEDS} for rule in ARMS[1:]}
    return {"study_id": STUDY, "track_id": "T3", "protocol_version": PROTOCOL, "variant": variant,
            "source_hash": source_hash, "gate_sha256": gate_sha256,
            "profiles": results, "reference": ref_identity,
            "selected": [{"profile": p, "arm": a, "seed": s, **row} for (p, a, s), row in selected.items()],
            "completed_trajectories": [r for r in new.values()],
            "failures": failures, "expected_roster": [list(k) for k in sorted(expected)],
            "pending_roster": [list(k) for k in sorted(expected - set(new))],
            "domain_attributes": domain_rows, "saved_weights": 0, "test_access_count": 0}


def create_freeze(summary, summary_path, path, exit_reason, source_identity, runtime, gate_receipt):
    """Freeze only at dual-dataset completion or an explicitly recorded exhausted budget."""
    require(Path(path).resolve() == TRACK / "FREEZE.json", "Unexpected freeze destination")
    completion = summary["completed_trajectories"]
    keys = [key(r) for r in completion]
    expected = set(expected_keys())
    accounted = set(keys) | {tuple(f["key"]) for f in summary["failures"]}
    require(len(keys) == len(set(keys)) and accounted <= expected, "Invalid freeze roster")
    require(read_json(summary_path) == summary, "In-memory summary differs from frozen artifact")
    source_hash = digest(source_identity)
    gate_sha256 = sha_file(gate_receipt)
    observed_gate = read_json(gate_receipt)
    require(summary["source_hash"] == observed_gate["source_hash"] == source_hash
            and summary["study_id"] == observed_gate["study_id"] == STUDY
            and summary["track_id"] == observed_gate["track_id"] == "T3"
            and summary["protocol_version"] == PROTOCOL
            and summary["variant"] in VARIANTS, "Freeze study or source identity differs")
    require({tuple(k) for k in summary["expected_roster"]} == expected
            and {tuple(k) for k in summary["pending_roster"]} == expected - set(keys),
            "Freeze roster or coverage differs")
    require(exit_reason in ("dual_dataset_complete", "budget_exhausted", "supervisor_stop"),
            "Unregistered freeze exit reason")
    require((exit_reason != "dual_dataset_complete" or set(keys) == expected)
            and (exit_reason != "budget_exhausted" or accounted == expected),
            "Freeze exit condition not met")
    if accounted:
        require(summary["gate_sha256"] == gate_sha256, "Summary gate receipt differs")
        validate_locked_gate(gate_receipt, summary["variant"], source_hash)
    for endpoint in completion:
        require(endpoint["source_hash"] == source_hash
                and endpoint["variant"] == summary["variant"], "Frozen source or variant differs")
    document = {
        "study_id": STUDY, "track_id": "T3", "protocol_version": PROTOCOL, "main_sha": LOCKED_SHA,
        "split": "validation", "saved_weights": 0, "test_access_count": 0,
        "exit_reason": exit_reason, "variant": summary["variant"], "sources": source_identity,
        "source_hash": source_hash, "runtime": runtime,
        "reference": summary["reference"], "gate_receipt": str(gate_receipt),
        "gate_sha256": gate_sha256, "summary": str(summary_path),
        "summary_sha256": sha_file(summary_path), "trajectories": completion,
        "failures": summary["failures"], "pending_roster": summary["pending_roster"],
        "registered_roster": summary["expected_roster"],
        "accounted_formal_keys": [list(k) for k in sorted(accounted)],
    }
    document["freeze_hash"] = digest(document)
    write_json(path, document, exclusive=True)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gate", "formal"))
    parser.add_argument("--output-root", type=Path, default=TRACK / "output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["ML_A00"])
    args = parser.parse_args()
    require(args.output.resolve().is_relative_to(TRACK) and args.output_root.resolve().is_relative_to(TRACK),
            "Only T3 private output permitted")
    value = gate(args.output_root) if args.mode == "gate" else formal_summary(args.output_root, args.variant, args.profiles)
    write_json(args.output, value)


if __name__ == "__main__":
    main()
