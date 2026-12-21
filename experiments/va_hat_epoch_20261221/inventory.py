"""Read-only validation endpoint inventory for the approved P budget extension."""
import argparse
import ast
import io
from collections import Counter, defaultdict
import csv
from functools import cache
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

try:
    from .domain_worker import inspect as inspect_domain, load_group, original_domain_curve
except ImportError:
    from domain_worker import inspect as inspect_domain, load_group, original_domain_curve

W = Path("/home_new/xzf/va_hat_20261220")
P = Path("/home/xzf/Code/phase0-3")
B = Path("/home/xzf/Code/othermodels/baselines_20261217")
BR = B / "research_report"
R = W / "research_report/26-12-20"
SEEDS = tuple(range(2022, 2027))
DATASETS = ("movielens", "kuairand")
RAW_SHA = dict(movielens="f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4",
               kuairand="a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f")
ROUNDS = dict(R5="m3oe_havat_r5_20261215", R7="m3oe_dsmh_cross_r7_20261215",
              R9="m3oe_hparam_search_r9_20261215", R10="m3oe_havat_hpo_test_r10_20261216")
BASELINES = ("MGOE", "MMFI", "MPT-Rec", "STEM", "HiNet", "SDSP", "AREAD")
ORIGINAL_088 = "ab874036811669f5aac74d7270394a726f735d23"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with Path(path).open() as handle:
        return json.load(handle)


@cache
def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def rows(path):
    with Path(path).open(newline="") as handle:
        yield from csv.DictReader(handle)


def numeric_metrics(row):
    return {k: float(v) for k, v in row.items() if v not in (None, "")
            and (k.endswith(("_auc", "_logloss", "_count", "_n", "_positive",
                            "_positives", "_negative", "_positive_rate")) or k in ("auc", "logloss"))}


def consecutive(curve, L):
    require([int(e["epoch"]) for e in curve] == list(range(1, L+1)),
            "Missing, duplicated, or nonconsecutive validation epoch")


def best_epoch(curve, field="macro_auc", start=1, tolerance=0., minimize=False):
    best = None
    for epoch in curve:
        if int(epoch["epoch"]) < start:
            continue
        value = float(epoch[field])
        require(math.isfinite(value), f"Nonfinite {field}")
        if best is None or ((value < float(best[field]) - tolerance) if minimize
                            else (value > float(best[field]) + tolerance)):
            best = epoch
    require(best is not None, "No eligible Validation epoch")
    return best


def needs_extension(policy, best, last, cap):
    return policy == "P" and best == last == cap


def safe_key(*parts):
    return "-".join(re.sub(r"[^A-Za-z0-9_.-]", "_", str(part)) for part in parts)


def state_id(state):
    return state if isinstance(state, str) else digest(state) if state is not None else None


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


class Inventory:
    def __init__(self):
        self.rows = []
        self.jobs = []
        self.errors = []
        self.pending = []
        self.sources = {}

    def evidence(self, path, expected=None):
        path = Path(path)
        found = sha(path)
        require(expected is None or found == expected, f"SHA-256 mismatch: {path}")
        self.sources[str(path)] = found
        return found

    def add(self, *, source, scope, role, dataset, model, config, seed, readout,
            policy, cap, last, best, stop_reason, coverage, evidence, validation,
            key=None, trigger_allowed=True, selection="strict earliest macro AUC",
            **identity):
        require(type(best) is int and type(last) is int and 1 <= best <= last <= cap,
                f"Illegal epoch metadata: {source}/{dataset}/{config}/{seed}/{readout}")
        key = key or safe_key(source, dataset, model, config, seed, readout)
        row = dict(source=source, scope=scope, role=role, dataset=dataset, model=model,
                   config=config, seed=seed, readout=readout, policy=policy,
                   selection=selection, original_cap=cap, last_epoch=last,
                   selected_epoch=best, stop_reason=stop_reason, coverage=coverage,
                   cap_boundary=best == last == cap,
                   trigger=trigger_allowed and needs_extension(policy, best, last, cap),
                   evidence=str(evidence), key=key, validation=validation,
                   **identity)
        self.rows.append(row)
        return row

    def job(self, row, **kw):
        require(row["trigger"], "Job lacks approved cap trigger")
        job = {k:row[k] for k in ("key", "source", "dataset", "model", "role", "seed",
                                 "original_cap", "last_epoch", "selected_epoch")}
        job.update(original_validation=row["validation"], original_stop_reason=row["stop_reason"], **kw)
        self.jobs.append(job)

    def attempt(self, label, function, *args):
        try:
            return function(self, *args)
        except (ValueError, OSError, KeyError, TypeError, IndexError, StopIteration, RuntimeError) as exc:
            self.errors.append(dict(scope=label, error=f"{type(exc).__name__}: {exc}"))

    def certify_aliases(self):
        groups = defaultdict(list)
        for row in self.rows:
            groups[row["key"]].append(row)
        required = ("dataset", "seed", "readout", "policy", "original_cap", "last_epoch",
                    "selected_epoch", "source_hash", "config_hash", "data_hash", "state_hash")
        optional = ("trajectory_id", "init_hash", "completion_sha256", "physical_domain",
                    "component_roles", "component_hashes")
        for key, members in groups.items():
            if len(members) == 1:
                continue
            # Reference model/config labels may differ. The authenticated endpoint
            # identity must agree, including additional trajectory evidence when present.
            for field in required + optional:
                values = [row.get(field) for row in members]
                present = [value for value in values if value not in (None, "")]
                if ((field in required and len(present) != len(members))
                        or any(value != present[0] for value in present)):
                    self.errors.append(dict(scope=key, error=f"Alias identity differs or missing: {field}"))
        fields = ("source", "scope", "role", "dataset", "model", "config", "seed", "readout")
        return {key:[{field:row[field] for field in fields} for row in members]
                for key,members in groups.items()}

    def result(self, output, require_current):
        output.mkdir(parents=True, exist_ok=True)
        keys = [j["key"] for j in self.jobs]
        require(len(set(keys)) == len(keys), "Duplicate job keys")
        aliases = self.certify_aliases()
        for j in self.jobs:
            j["aliases"] = aliases[j["key"]]
        require(set(keys) == {r["key"] for r in self.rows if r["trigger"]}, "Roster/row mismatch")
        counts = Counter((j["kind"], j["role"]) for j in self.jobs)
        expected = {("baseline", "primary"):13, ("baseline", "screen"):3, ("domain", "domain"):8}
        if counts != expected or sum(j["reuse"] for j in self.jobs) != 1:
            self.errors.append(dict(scope="trigger counts", error=f"Actual {dict(counts)}; expected {expected}, one reuse"))
        expected_baselines = {
            ("MPT-Rec","kuairand",seed,.001,"primary") for seed in (2022,2023,2025,2026)
        } | {("MPT-Rec","movielens",seed,.001,"primary") for seed in SEEDS} | {
            ("SDSP","kuairand",seed,.001,"primary") for seed in (2022,2024,2025)
        } | {("AREAD","kuairand",2026,.0005,"primary"),
             ("HiNet","kuairand",2022,.0001,"screen"),
             ("MPT-Rec","kuairand",2022,.0001,"screen"),
             ("MPT-Rec","movielens",2022,.0001,"screen")}
        expected_domains = {
            ("kuairand","S","PLE",seed,2,False) for seed in (2022,2023,2025,2026)
        } | {("kuairand","S","MMoE",seed,2,seed==2023) for seed in (2022,2023,2024,2026)}
        actual_baselines = {(j["model"],j["dataset"],j["seed"],j["lr"],j["role"])
                            for j in self.jobs if j["kind"]=="baseline"}
        actual_domains = {(j["dataset"],j["arm"],j["model"],j["seed"],j["physical_domain"],j["reuse"])
                          for j in self.jobs if j["kind"]=="domain"}
        if actual_baselines!=expected_baselines or actual_domains!=expected_domains:
            self.errors.append(dict(scope="trigger identities",error="Approved baseline/domain roster differs"))
        if require_current and self.pending:
            self.errors.append(dict(scope="current", error=f"{len(self.pending)} missing current completions"))
        result = dict(schema_version=1, policy="P", require_current=require_current,
                      complete=not self.errors and not self.pending,
                      certified=not self.errors, current_complete=not self.pending,
                      jobs=self.jobs, rows=self.rows, errors=self.errors, pending=self.pending,
                      source_sha256=self.sources, aliases=aliases,
                      scope_counts=dict(Counter(r["source"] for r in self.rows)),
                      test_access_count=0)
        write_json(output / "trigger_manifest.json", result)
        fields = sorted({k for r in self.rows for k in r})
        tmp = output / "inventory.csv.tmp"
        with tmp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for r in self.rows:
                writer.writerow({k:json.dumps(v, sort_keys=True, allow_nan=False)
                                 if isinstance(v, (dict,list)) else v for k,v in r.items()})
        tmp.replace(output / "inventory.csv")
        return result


def validation_prefix(path, *, freeze_hash=None):
    """Stop streaming when the original selection freezes or Test starts."""
    result = []
    prefix = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for line in handle:
            event = json.loads(line)
            name = event["event"]
            if "test" in name.lower():
                break
            prefix.update(line)
            result.append(event)
            if name == "configuration_frozen":
                if freeze_hash is not None:
                    require(event["configuration_sha256"] == freeze_hash, "Configuration freeze hash differs")
                break
    if freeze_hash is not None:
        require(result and result[-1]["event"] == "configuration_frozen", f"No completed freeze event: {path}")
    return result, prefix.hexdigest()


def source_receipt(inv, path, expected):
    record = read(path)
    inv.evidence(path)
    require(record["sha256"] == expected, f"Source receipt hash mismatch: {path}")
    payload = record["files"] if set(record) <= {"files", "sha256", "additional_files"} else {
        k:v for k,v in record.items() if k != "sha256"}
    require(digest(payload) == expected, f"Source digest mismatch: {path}")
    # Original source files can be pinned to earlier commit versions. Preserve actual
    # closure checks separately from the archive identity for downstream restoration.
    current = {}
    for name, pin in record["files"].items():
        candidate = B / name
        current[name] = candidate.is_file() and sha(candidate) == pin
    return record, current


def exp088_group(inv, model, dataset):
    root = BR / "published_models_20261215/raw" / model / dataset
    fp = root / "CONFIGURATION_FROZEN.json"
    frozen = read(fp)
    publication_path = BR / "published_models_20261215/raw/resources/gpu_replay_publication.json"
    publication = read(publication_path)
    inv.evidence(publication_path)
    raw_root = root.parents[1]
    freeze_sha = inv.evidence(fp, publication["freezes"][str(fp.relative_to(raw_root))])
    config, rates = frozen["config"], frozen["config"]["learning_rates"]
    require(frozen["model"] == model and frozen["dataset"] == dataset
            and frozen["status"] == "FROZEN" and frozen["validation_only_selection"]
            and not frozen["test_opened"] and frozen["data_identity"]["raw_sha256"] == RAW_SHA[dataset]
            and [x["seed"] for x in frozen["matrix"]] == list(SEEDS)
            and len(frozen["candidate_selection"]) == len(rates) == 2, f"Invalid EXP088 freeze {fp}")
    for seed, matrix in zip(SEEDS, frozen["matrix"], strict=True):
        result_path = root / f"seed_{seed}.json"
        completed = read(result_path)
        pins = publication["official_receipts"][str(result_path.relative_to(raw_root))]["files"]
        inv.evidence(result_path,pins[str(result_path.relative_to(raw_root))])
        require(completed["status"] == "COMPLETE" and completed["seed"] == seed
                and completed["model"] == model and completed["dataset"] == dataset
                and completed["backend"]["device"].startswith("cuda"), f"Noncanonical EXP088 fit: {result_path}")
        attempt = root / f"seed_{seed}_attempts" / Path(completed["attempt"]).name
        selection_path = attempt / "SELECTION_FROZEN.json"
        seal = read(selection_path)
        seal_sha = inv.evidence(selection_path,pins[str(selection_path.relative_to(raw_root))])
        actual_freeze, actual_freeze_sha = fp, freeze_sha
        if (model,dataset,seed) == ("MGOE","kuairand",2026) and seal["matrix_sha256"] != freeze_sha:
            actual_freeze = root/"CONFIGURATION_FROZEN_2026_ORIGINAL.json"
            actual_freeze_sha = inv.evidence(actual_freeze,publication["freezes"][str(actual_freeze.relative_to(raw_root))])
            archived = read(actual_freeze)
            require(archived["matrix"][-1] == matrix and archived["selected_lr"] == frozen["selected_lr"],
                    "MGOE original CUDA 2026 matrix is not exactly equivalent")
        require(seal["matrix_entry"] == matrix and seal["matrix_sha256"] == actual_freeze_sha
                and not seal["test_opened"] and matrix["lr"] == frozen["selected_lr"],
                f"EXP088 matrix/selection identity mismatch: {attempt}")
        for name in ("SOURCE.json","POPULATION.json"):
            ep=attempt/name
            inv.evidence(ep,pins[str(ep.relative_to(raw_root))])
        source, closure = source_receipt(inv, attempt / "SOURCE.json", matrix["source_sha256"])
        events, event_sha = validation_prefix(attempt / "events.jsonl")
        starts = [x for x in events if x["event"] == "start"]
        require(len(starts) == 1 and starts[0]["hardware"] == completed["backend"]
                and starts[0]["source_sha256"] == matrix["source_sha256"], f"EXP088 backend/source mismatch: {attempt}")
        data = [x for x in events if x["event"] == "data"]
        require(len(data) == 1 and data[0]["identity"] == matrix["data_identity"],
                f"EXP088 data mismatch: {attempt}")
        fits = [x for x in events if x["event"] == "fit_complete"]
        run_rates = rates if seed == SEEDS[0] else [matrix["lr"]]
        require(len(fits) == len(run_rates) and {x["lr"] for x in fits} == set(run_rates), f"EXP088 fit count mismatch: {attempt}")
        if seed == SEEDS[0]:
            sp=attempt/"LR_SEARCH.json"
            inv.evidence(sp,pins[str(sp.relative_to(raw_root))])
            search=read(sp)
            require([dict(event="fit_complete",**entry) for entry in search["candidates"]]==fits,
                    "EXP088 LR search receipt differs from validation event prefix")
        for fit in fits:
            lr = fit["lr"]
            primary = lr == frozen["selected_lr"]
            role = "primary" if primary else "screen"
            L, peak = fit["last_epoch"], fit["best_epoch"]
            curve = [x for x in events if x["event"] == "validation" and x["lr"] == lr]
            consecutive(curve, L)
            selected = best_epoch([dict(epoch=x["epoch"], **x["metrics"]) for x in curve])
            require(selected["epoch"] == peak and curve[peak-1]["metrics"] == fit["validation"]
                    and curve[-1]["metrics"] == fit["last_validation"], f"EXP088 selected/last mismatch: {attempt}/{lr}")
            if seed == SEEDS[0]:
                candidate = next(c for c in frozen["candidate_selection"] if c["lr"] == lr)
                require(candidate["best_epoch"] == peak and candidate["validation"] == fit["validation"],
                        "EXP088 candidate freeze differs")
            if primary:
                require(seal["epoch"] == peak and seal["validation"] == fit["validation"]
                        and completed["fit"] == {k:v for k,v in fit.items() if k != "event"},
                        f"EXP088 canonical completed fit differs: {attempt}")
            key = safe_key("EXP088", model, dataset, seed, format(lr, ".12g"))
            row = inv.add(source="EXP088", scope="formal" if primary else "exploratory",
                role=role, dataset=dataset, model=model, config=str(lr), seed=seed, readout="selected",
                policy="P", cap=config["max_epochs"], last=L, best=peak, stop_reason=fit["stop_reason"],
                coverage="full curve", evidence=attempt / "events.jsonl", validation=fit["validation"],
                key=key, source_hash=source["sha256"], data_hash=digest(matrix["data_identity"]),
                config_hash=digest(config), state_hash=state_id(seal["state_sha256"]) if primary else None,
                selection_sha256=seal_sha if primary else None, freeze_sha256=actual_freeze_sha,
                validation_events_sha256=event_sha, attempt_path=str(attempt),
                original_config=config, lr=lr, backend=completed["backend"],
                selected_state_sha256=seal["state_sha256"] if primary else None)
            if row["trigger"]:
                inv.job(row, kind="baseline", lr=lr, reuse=False, attempt_path=str(attempt),
                    selection_path=str(selection_path), freeze_path=str(actual_freeze), original_config=config,
                    original_curve=curve, source_sha256=source["sha256"], source_closure_current=closure,
                    data_identity=matrix["data_identity"], original_fit={k:v for k,v in fit.items() if k != "event"},
                    original_backend=completed["backend"], selected_state_sha256=seal["state_sha256"] if primary else None,
                    graph_source_receipt=matrix["graph_source_receipt"], freeze_sha256=actual_freeze_sha,
                    selection_sha256=seal_sha if primary else None, validation_events_sha256=event_sha)


def git_raw(relative):
    return subprocess.check_output(["git", "--no-replace-objects", "-C", str(B), "show",
                                    f"{ORIGINAL_088}:{relative}"])


def archived_exp088(inv, model, dataset):
    """Retain the previous official CPU/CUDA variants under their original identities."""
    root = Path("research_report/published_models_20261215/raw") / model / dataset
    frozen_blob = git_raw(root / "CONFIGURATION_FROZEN.json")
    frozen = json.loads(frozen_blob)
    for seed in SEEDS:
        path = root / f"seed_{seed}.json"
        blob = git_raw(path)
        receipt = json.loads(blob)
        official = read(B / path)
        if Path(receipt["attempt"]).name == Path(official["attempt"]).name:
            continue
        require(receipt["status"] == "COMPLETE" and receipt["seed"] == seed, "Historical EXP088 incomplete")
        directory = root / f"seed_{seed}_attempts" / Path(receipt["attempt"]).name
        seal_blob = git_raw(directory / "SELECTION_FROZEN.json")
        seal = json.loads(seal_blob)
        require(seal["matrix_sha256"] == hashlib.sha256(frozen_blob).hexdigest()
                and seal["matrix_entry"] == frozen["matrix"][SEEDS.index(seed)], "Historical EXP088 matrix mismatch")
        events_blob = git_raw(directory / "events.jsonl")
        events = []
        for line in events_blob.splitlines():
            event = json.loads(line)
            if "test" in event["event"].lower():
                break
            events.append(event)
        fits = [e for e in events if e["event"] == "fit_complete"]
        for fit in fits:
            curve = [dict(epoch=e["epoch"], **e["metrics"]) for e in events
                     if e["event"] == "validation" and e["lr"] == fit["lr"]]
            consecutive(curve, fit["last_epoch"])
            require(best_epoch(curve)["epoch"] == fit["best_epoch"], "Archived EXP088 selection mismatch")
            inv.add(source="EXP088-archive", scope="replaced backend variant", role="historical_variant",
                dataset=dataset, model=model, config=str(fit["lr"]), seed=seed, readout="selected",
                policy="P", cap=frozen["config"]["max_epochs"], last=fit["last_epoch"], best=fit["best_epoch"],
                stop_reason=fit["stop_reason"], coverage="full curve", trigger_allowed=False,
                evidence=f"{ORIGINAL_088}:{directory}/events.jsonl", validation=fit["validation"],
                source_hash=seal["matrix_entry"]["source_sha256"], config_hash=digest(frozen["config"]),
                data_hash=digest(seal["matrix_entry"]["data_identity"]),
                backend=receipt["backend"], seed_receipt_sha256=hashlib.sha256(blob).hexdigest(),
                validation_events_sha256=hashlib.sha256(b"\n".join(
                    json.dumps(e,sort_keys=True).encode() for e in events)).hexdigest())


def sync_group(inv, study, model, dataset):
    names = {"EXP091":"published_models_20261217", "EXP092":"ple_recheck_20261218"}
    root = BR / names[study] / "raw" / model / dataset
    path = root / "CONFIGURATION_FROZEN.json"
    frozen = read(path)
    freeze_sha = inv.evidence(path)
    source, closure = source_receipt(inv, root / "SOURCE.json", frozen["source"]["sha256"])
    require(source == frozen["source"] and frozen["model"] == model and frozen["dataset"] == dataset,
            "Synchronous candidate provenance mismatch")
    events, prefix_sha = validation_prefix(root / "events.jsonl", freeze_hash=freeze_sha)
    fits = {(e["candidate"],e["seed"]):e for e in events if e["event"] == "fit_complete"}
    starts = {(e["candidate"],e["seed"]):e for e in events if e["event"] == "fit_start"}
    curves = defaultdict(list)
    for e in events:
        if e["event"] == "epoch" and e["stage"] == "final":
            curves[e["candidate"], e["seed"]].append(e)
    winner = frozen["winner"] if study == "EXP091" else frozen["paper_lr_winner"]
    expected = sum(len(c["seeds"]) for c in frozen["candidates"])
    require(len(fits) == len(starts) == len(curves) == expected, "Candidate completion count mismatch")
    for c in frozen["candidates"]:
        candidate = c.get("id", c["index"])
        config = c["config"]
        require([x["seed"] for x in c["seeds"]] == list(SEEDS), "Candidate seed coverage differs")
        for run in c["seeds"]:
            seed, L = run["seed"], run["last_epoch"]
            ref = starts[c["index"],seed]
            fit = fits[c["index"],seed]
            curve = curves[c["index"],seed]
            require(ref["config"] == config and all(fit[k] == v for k,v in run.items()),
                    "Candidate fit completion mismatch")
            consecutive(curve,L)
            peak = best_epoch([dict(epoch=e["epoch"], **e["validation"]) for e in curve])
            selection = run["selection"]
            require(selection["epoch"] == peak["epoch"] and selection["validation"] == curve[peak["epoch"]-1]["validation"]
                    and run["last_validation"] == curve[-1]["validation"]
                    and run["final_macro_auc_curve"] == [e["validation"]["macro_auc"] for e in curve],
                    "Candidate selected/last/curve mismatch")
            role = "primary" if candidate == winner else "screen"
            cap = 75 if run["extended"] else config["max_epochs"]
            row = inv.add(source=study, scope="formal candidate pool",role=role,dataset=dataset,model=model,
                config=str(candidate), seed=seed, readout="selected", policy="P",cap=cap,last=L,
                best=peak["epoch"],stop_reason=run["stop_reason"],coverage="full curve",evidence=root/"events.jsonl",
                validation=selection["validation"],source_hash=source["sha256"],
                data_hash=digest(frozen["population"]),config_hash=digest(config),
                state_hash=state_id(selection["state_sha256"]),selected_state_sha256=selection["state_sha256"],
                freeze_sha256=freeze_sha, validation_events_sha256=prefix_sha, original_config=config, lr=config["lr"])
            if row["trigger"]:
                inv.job(row, kind="baseline", reuse=False, lr=config["lr"], original_config=config,
                    original_curve=curve, freeze_path=str(path), attempt_path=str(root),
                    data_identity=frozen["population"], source_sha256=source["sha256"],
                    source_closure_current=closure)
    if study == "EXP092":
        # The second study's C1-C4 are the original candidates, identified by source
        # freeze hash and selection state. Preserve the additional aliases explicitly.
        prior = BR / "published_models_20261217/raw/PLE" / dataset / "CONFIGURATION_FROZEN.json"
        history = frozen["history"]
        previous = read(prior)
        inv.evidence(prior)
        require(history["freeze_sha256"] == sha(prior), "PLE historical freeze differs")
        for row in list(inv.rows):
            if row["source"] == "EXP091" and row["dataset"] == dataset and row["model"] == model:
                alias = row | dict(source="EXP092-reference", scope="C1-C4 frozen reference", trigger=False)
                inv.rows.append(alias)


def protocol_group(inv, dataset, arm, model):
    root = BR / "ple_protocol_20261218/raw" / dataset / arm / model
    path = root / "CONFIGURATION_FROZEN.json"
    frozen = read(path)
    freeze_sha = inv.evidence(path)
    source, closure = source_receipt(inv, root/"SOURCE.json", frozen["source"]["sha256"])
    require(source == frozen["source"] and (frozen["dataset"],frozen["arm"],frozen["model"]) == (dataset,arm,model),
            "EXP093 group identity differs")
    events, prefix_sha = validation_prefix(root / "events.jsonl", freeze_hash=freeze_sha)
    fits = {e["seed"]: e for e in events if e["event"] == "fit_complete"}
    starts = {e["seed"]: e for e in events if e["event"] == "fit_start"}
    require(set(fits) == set(starts) == set(SEEDS), "Incomplete EXP093 synchronized completion set")
    require([c["selection"]["seed"] for c in frozen["selections"]] == list(SEEDS), "EXP093 selection roster mismatch")
    for entry in frozen["selections"]:
        seed = entry["selection"]["seed"]
        sp = root / f"seed_{seed}.json"
        seed_sha = inv.evidence(sp, entry["seed_file_sha256"])
        run = read(sp)
        config, L = run["config"],run["last_epoch"]
        curve = run["curve"]
        selection = run["selection"]
        consecutive(curve,L)
        peak = best_epoch([dict(epoch=e["epoch"], **e["validation"]) for e in curve])
        require(dict(seed=seed, **selection) == entry["selection"]
                and starts[seed]["config"] == config == frozen["config"]
                and starts[seed]["initial_state_sha256"] == run["initial_state_sha256"]
                and starts[seed]["batch_order_identity"] == run["batch_order_identity"]
                and all(fits[seed][k] == run[k] for k in ("selection","last_epoch","stop_reason","extended"))
                and peak["epoch"] == selection["epoch"] and curve[peak["epoch"]-1]["validation"] == selection["validation"]
                and curve[-1]["validation"] == run["last_validation"], "EXP093 curve/receipt identity mismatch")
        cap = 75 if run["extended"] else config["max_epochs"]
        row = inv.add(source="EXP093", scope="protocol diagnostic",role="screen",dataset=dataset,model=model,
            config=arm,seed=seed,readout="selected",policy="P",cap=cap,last=L,best=peak["epoch"],
            stop_reason=run["stop_reason"],coverage="full curve",evidence=sp,validation=selection["validation"],
            source_hash=source["sha256"],data_hash=digest(frozen["population"]),config_hash=digest(config),
            init_hash=state_id(run["initial_state_sha256"]), state_hash=state_id(selection["state_sha256"]),
            selected_state_sha256=selection["state_sha256"], freeze_sha256=freeze_sha,
            seed_sha256=seed_sha,validation_events_sha256=prefix_sha,original_config=config,lr=config["lr"])
        if row["trigger"]:
            inv.job(row,kind="baseline",reuse=False,lr=config["lr"],original_config=config,
                    original_curve=curve,freeze_path=str(path),attempt_path=str(root),
                    data_identity=frozen["population"],source_sha256=source["sha256"],
                    source_closure_current=closure,arm=arm)


def domain_group(inv, dataset, arm, model):
    raw = BR / "ple_protocol_20261218/domain_stop/raw"
    group, coverage = load_group(raw, (dataset,arm,model))
    cp = raw / "coverage" / dataset / arm / model / "COVERAGE.json"
    inv.evidence(cp)
    for record in group["records"]:
        seed, d = record["seed"],record["physical_domain"]
        run = group["runs"][seed]
        curve = original_domain_curve(run,d,group["peaks"][seed])
        decision = inspect_domain(curve,d,50)
        require(all(decision[k] == record[k] for k in decision), "Original domain callback differs")
        evidence = cp
        if decision["status"] == "censored":
            attempt_root = raw / dataset / arm / model / str(seed) / f"d{d}"
            accepted = []
            for path in sorted(attempt_root.glob("attempt_*/RESULT.json")):
                x = read(path)
                if x["status"] == "complete":
                    accepted.append((path,x))
            require(len(accepted) == 1, "Missing unique completed original domain replay")
            evidence, completed = accepted[0]
            inv.evidence(evidence)
            require(completed["record"] == record and completed["initial_verified"]
                    and completed["prefix_verified_epochs"] == run["last_epoch"]
                    and completed["original_validation_events_sha256"] == coverage["validation_events_sha256"],
                    "Original domain replay prefix identity differs")
            replay = completed["curve"]
            consecutive(replay,completed["decision"]["H"])
            decision = inspect_domain(replay,d,50)
            require(decision == completed["decision"], "Original domain replay callback differs")
            for a,b in zip(curve,replay):
                require(a["epoch"] == b["epoch"] and a["validation"] == b["validation"]
                        and b["prefix_verified"], "Original domain replay metric mismatch")
            curve = replay
        require(decision["status"] == "covered" and decision["b"] is not None, "Original domain stop unavailable")
        b,H,returned = (decision[k] for k in ("b","H","r"))
        key = safe_key("EXP093-domain",dataset,arm,model,seed,f"d{d}")
        row = inv.add(source="EXP093-domain",scope="domain-local diagnostic",role="domain",
            dataset=dataset,model=model,config=arm,seed=seed,readout=f"d{d}",policy="P",cap=50,last=H,best=b,
            stop_reason=decision["branch"],coverage="verified physical-domain curve",evidence=evidence,
            validation=curve[b-1]["validation"],selection="strict earliest domain two-task Macro AUC; patience first",
            key=key,returned_epoch=returned,returned_validation=curve[returned-1]["validation"],physical_domain=d,
            seed_sha256=record["seed_sha256"],freeze_sha256=record["freeze_sha256"],
            data_hash=coverage["population_sha256"],source_hash=coverage["source_sha256"],
            init_hash=run["initial_state_sha256"][d],config_hash=digest(run["config"]),
            original_sync_last_epoch=run["last_epoch"], original_config=run["config"])
        if row["trigger"]:
            longer = inspect_domain(original_domain_curve(run,d,group["peaks"][seed]),d,100)
            inv.job(row,kind="domain",reuse=longer["status"]=="covered",lr=None,arm=arm,physical_domain=d,
                    domain_raw=str(raw),coverage_path=str(cp),seed_path=str(Path(group["original_directory"])/f"seed_{seed}.json"),
                    seed_sha256=record["seed_sha256"],freeze_sha256=record["freeze_sha256"],
                    original_extended=run["extended"], original_sync_last_epoch=run["last_epoch"],
                    original_domain_decision=decision, longer_domain_decision=longer,
                    original_config=run["config"], data_identity=coverage["population_sha256"])


def fixed_round(inv, scope):
    """Inspect full Validation CSVs and their original completion receipts."""
    root = P / "research_report" / ROUNDS[scope]
    table = root / "tables" / "validation_epochs.csv"
    costs = root / "tables" / "trajectory_costs.csv"
    endpoints = root / "tables" / "endpoints.csv"
    for item in (table,costs,endpoints):
        inv.evidence(item)
    groups = defaultdict(list)
    n_rows=0
    for row in rows(table):
        if row["split"] == "validation":
            groups[row["dataset"],row["arm"],int(row["seed"]),row["readout"]].append(row)
            n_rows+=1
    require(n_rows=={"R5":3000,"R7":6780,"R9":7206}[scope],f"{scope} Validation row coverage differs")
    receipt_paths = {}
    for c in rows(costs):
        if c["status"] in ("completed","frozen") and c.get("path"):
            receipt_paths[c["dataset"],c["arm"],int(c["seed"])] = c
    completed_endpoints=[r for r in rows(endpoints) if r["split"]=="validation" and r.get("availability")=="complete"]
    selected_rows = [r for r in completed_endpoints if r["stage"]=="selected"]
    selected = {(r["dataset"],r["arm"],int(r["seed"]),r["readout"]):r for r in selected_rows}
    require(len(selected)==len(selected_rows) and set(groups) == set(selected), f"{scope} selected/curve key coverage differs")
    for k, curve in sorted(groups.items()):
        dataset,arm,seed,readout = k
        endpoint = selected.get(k)
        if endpoint is None:
            inv.errors.append(dict(scope=f"{scope}/{k}",error="No completed selected endpoint"))
            continue
        if curve[0].get("epoch_coverage") == "frozen endpoint only":
            # The separately inventoried EXP068/S5 source completion provides L=50.
            # Preserve sparse aliases and their actual frozen endpoint hashes.
            path = Path(endpoint["source_table"])
            inv.evidence(path,endpoint["source_table_sha256"])
            sparse_ref(inv, scope, k, endpoint)
            continue
        c = receipt_paths[k[:3]]
        path = Path(c["path"])
        receipt_path = path/"_SUCCESS.json"
        receipt = read(receipt_path)
        inv.evidence(receipt_path,c.get("completion_sha256") or None)
        inv.evidence(path/"run_manifest.json",c.get("manifest_sha256") or None)
        inv.evidence(path/"validation_epochs.csv",receipt["csv_sha256"])
        require(receipt["complete"] and receipt["split"]=="validation" and receipt["test_access_count"]==0,
                "Noncomplete fixed-budget receipt")
        L = receipt["epochs"]
        require(L == 50,"Unexpected fixed-budget completion")
        curve.sort(key=lambda x:int(x["epoch"]))
        consecutive(curve,L)
        original = [r for r in rows(path/"validation_epochs.csv") if r["readout"] == readout]
        original.sort(key=lambda x:int(x["epoch"]))
        consecutive(original,L)
        for aggregate, native in zip(curve, original, strict=True):
            require(all(aggregate.get(field) == native[field] for field in
                        ("dataset","seed","readout","epoch","model_hash","trajectory_id","source_hash","data_hash","config_hash"))
                    and numeric_metrics(native) == numeric_metrics(aggregate),
                    f"Aggregate/source Validation curve differs {scope}/{k}/{native['epoch']}")
        peak = best_epoch(curve)
        best = int(peak["epoch"])
        reference = receipt["selected"][readout]
        require(reference["epoch"] == int(endpoint["epoch"]) == best and reference["model_hash"] == peak["model_hash"]
                and float(reference["macro_auc"]) == float(peak["macro_auc"]),f"Fixed-budget selection mismatch {scope}/{k}")
        # The exact copied curves share a receipt and immutable source CSV. Across
        # versions a different receipt always yields a distinct identity.
        key = safe_key("fixed",sha(receipt_path),readout)
        role = "reference" if c["status"]=="frozen" else "screen" if scope=="R9" else "primary"
        inv.add(source=scope,scope="fixed-budget round",role=role,dataset=dataset,model=endpoint.get("model") or "M3OE",
            config=arm,seed=seed,readout=readout,policy="V",cap=50,last=L,best=best,stop_reason="fixed_budget",
            coverage="full curve",evidence=receipt_path,validation=numeric_metrics(peak),key=key,
            source_hash=receipt["source_hash"],data_hash=receipt["data_hash"],config_hash=receipt["config_hash"],
            init_hash=receipt["init_hash"],trajectory_id=receipt.get("trajectory_id"),state_hash=peak["model_hash"],
            completion_sha256=sha(receipt_path),curve_sha256=receipt["csv_sha256"])
    fixed_rows=[r for r in completed_endpoints if r["stage"].upper() in ("E10","E50")]
    for ep in fixed_rows:
        k=(ep["dataset"],ep["arm"],int(ep["seed"]),ep["readout"])
        historical=next((r for r in inv.rows if r["source"]==scope
                         and (r["dataset"],r["config"],r["seed"],r["readout"])==k),None)
        if historical is None:
            continue
        e=int(ep["epoch"])
        require(e==int(ep["stage"][1:]),"Original fixed endpoint differs from its registered epoch")
        if historical["coverage"]=="full curve":
            point = groups[k][e-1]
            require(int(point["epoch"])==e and point["model_hash"]==ep["model_hash"],
                    "Fixed endpoint differs from original full curve")
            same_metrics(point,ep,fields={f"d{d}t{t}_{m}" for d in range(3) for t in range(2) for m in ("auc","logloss")})
        else:
            fixed_key=safe_key(historical["key"],ep["stage"])
            matches=[r for r in inv.rows if r["source"]=="EXP068-fixed" and r["key"]==fixed_key]
            require(len(matches)==1 and matches[0]["state_hash"]==ep["model_hash"],
                    "Sparse fixed endpoint differs from authenticated source")
            same_metrics(matches[0]["validation"],ep,fields={f"d{d}t{t}_{m}" for d in range(3) for t in range(2)
                                                             for m in ("auc","logloss")})
        inv.add(source=scope+"-fixed",scope="registered fixed endpoint",role="fixed",dataset=k[0],
            model=historical["model"],config=k[1],seed=k[2],readout=k[3],policy="F",cap=historical["original_cap"],
            last=historical["last_epoch"],best=e,stop_reason=historical["stop_reason"],coverage=historical["coverage"],
            evidence=historical["evidence"],validation=numeric_metrics(ep),selection=f"fixed {ep['stage']}",
            key=safe_key(historical["key"],ep["stage"]),state_hash=ep["model_hash"],
            source_hash=historical["source_hash"],data_hash=historical["data_hash"],config_hash=historical["config_hash"])


S5 = P / "artifacts/conditional_history_shared_update_20261122/S5/endpoints.csv"
HISTORY = P / "artifacts/conditional_history_shared_update_20261122/tables/A_HISTORY/endpoints.csv"


@cache
def s5_records(path):
    groups = defaultdict(list)
    for row in rows(path):
        if row["split"] == "validation":
            # Cell rows and aggregate rows may coexist. Endpoint identities are stable.
            groups[row["dataset"],row["arm"],int(row["seed"]),row["readout"],row["checkpoint_rule"]].append(row)
    return groups


FIVE = P / "research_reports/2026-11-03_mdmt_five_seed_completion"
OVERNIGHT = P / "research_reports/2026-11-03_overnight_AB"


def same_metrics(reference, observed, *, fields=None):
    left, right = numeric_metrics(reference), numeric_metrics(observed)
    fields = set(left) if fields is None else fields
    require(fields <= set(left) and fields <= set(right)
            and all(left[k] == right[k] or
                    (k.endswith(("_auc","_logloss")) and math.isclose(left[k],right[k],rel_tol=0,abs_tol=1e-15))
                    for k in fields), "Validation scalar identity differs")


def check_cell_rows(group, metrics):
    for row in group:
        cell = row["cell"]
        if re.fullmatch(r"d[0-2]t[0-1]",cell):
            for field, alias in (("auc","auc"),("logloss","logloss"),("support","count"),("positive","positive")):
                require(math.isclose(float(row[field]),float(metrics[f"{cell}_{alias}"]),rel_tol=0,abs_tol=1e-15),
                        f"Sparse reference cell identity differs {cell}/{field}")


def authenticate_exp080(inv, reference):
    path = Path(reference["source_ref"])
    require(path.name=="result.json" and path.parent.name==reference["trajectory_id"]
            and path.is_relative_to(S5.parents[1]), "Unregistered EXP080 completion path")
    result = read(path)
    completion_path = path.with_name("COMPLETE_VERIFIED.json")
    completed = read(completion_path)
    job = result["job"]
    kind = reference["readout"]
    require(result["epochs"]==50 and result["cost_class"]=="NEW_SCIENTIFIC_TRAIN"
            and result["test_evaluations"]==0
            and completed["result_hash"]==digest(result)
            and completed["owner_generation"]==result["owner_generation"]
            and (job["dataset"],job["arm"],job["seed"],job["key"],job["source_hash"],digest(job["config"]),result["data_hash"])
            ==(reference["dataset"],reference["arm"],int(reference["seed"]),reference["trajectory_id"],
               reference["source_hash"],reference["config_hash"],reference["data_hash"]),
            "EXP080 original completion identity differs")
    inv.evidence(path)
    inv.evidence(completion_path)
    curve = []
    for ep in path.parent.glob(result["owner_generation"][:10]+"-attempt*/epoch_*.json"):
        event = read(ep)
        ram_path = ep.with_name(f"RAM_{event['epoch']:02}.json")
        ram = read(ram_path)
        require(event["ram_state_hash"]==ram["state_hash"] and ram["owner_generation"]==result["owner_generation"],
                "EXP080 committed epoch identity differs")
        inv.evidence(ep)
        inv.evidence(ram_path)
        curve.append(dict(epoch=event["epoch"],**event["validation"][kind]))
    curve.sort(key=lambda x:x["epoch"])
    consecutive(curve,50)
    peak = best_epoch(curve)
    selected, final = (next(r for r in result["rows"] if r["readout"]==kind and r["checkpoint_rule"]==rule
                            and r["split"]=="validation") for rule in ("selected","E50"))
    require(selected["epoch"]==peak["epoch"]==result["selected_epochs"][kind]
            and selected["model_hash"]==result["selected_hashes"][kind]==reference["model_hash"]
            and final["epoch"]==50 and selected["trajectory_id"]==final["trajectory_id"]==job["key"],
            "EXP080 selected/final endpoint identity differs")
    same_metrics(peak,selected)
    same_metrics(curve[-1],final)
    return dict(key=safe_key("fixed",job["key"],kind),last_epoch=result["epochs"],
                selected_epoch=peak["epoch"],state_hash=selected["model_hash"],validation=numeric_metrics(selected),
                config_hash=digest(job["config"]),source_hash=job["source_hash"],data_hash=result["data_hash"],
                completion_sha256=sha(completion_path),evidence=str(completion_path))


def sparse_ref(inv, scope, key, endpoint):
    path = Path(endpoint["source_table"])
    dataset,arm,seed,readout = key
    original_arm = endpoint.get("historical_source_arm") or arm
    group = s5_records(path).get((dataset,original_arm,seed,readout,"selected"))
    require(group,"No authenticated sparse source endpoint")
    reference = group[0]
    fields = ("dataset","seed","readout","epoch","trajectory_id","model_hash","config_hash","source_hash",
              "data_hash","source_ref","source_file_sha256")
    require(all(all(r[k]==reference[k] for k in fields) for r in group), "Conflicting sparse source identities")
    require(all(endpoint.get(k) in (None,"",reference[k]) for k in fields),
            "Sparse copied source identity differs")
    require(int(reference["epoch"])==int(endpoint["epoch"]) and reference["model_hash"]==endpoint["model_hash"],
            "Sparse selected endpoint differs")
    if original_arm in ("A21","A22"):
        authenticated = authenticate_exp080(inv,reference)
    else:
        candidates = [r for r in inv.rows if r["source"]=="EXP068" and
                      (r["dataset"],r["seed"],r["readout"],r["trajectory_id"])
                      ==(dataset,seed,readout,reference["trajectory_id"])]
        require(len(candidates)==1,"Sparse source lacks unique certified original trajectory")
        authenticated = candidates[0]
        source_ref = reference["source_ref"].split(":",1)[-1]
        if source_ref==str((FIVE/"endpoints.csv").relative_to(P)):
            source_path = FIVE/"endpoints.csv"
            inv.evidence(source_path,reference["source_file_sha256"])
            selected = [r for r in rows(source_path) if r["split"]=="validation" and r["checkpoint"]=="selected"
                        and (r["dataset"],int(r["seed"]),r["key"],r["model_kind"])
                        ==(dataset,seed,reference["trajectory_id"],readout)]
            require(len(selected)==1,"Five-seed selected identity missing or duplicated")
            original = selected[0]
            require(original["configuration"]==authenticated["config_hash"]
                    and original["model_hash"]==authenticated["state_hash"]
                    and original["source_result_sha256"]==authenticated["source_file_sha256"]
                    and int(original["epoch"])==authenticated["selected_epoch"],"Five-seed original linkage differs")
            if path==HISTORY:
                config = ast.literal_eval(reference["config"])
                cfg_path = P/config["legacy_config_ref"]
                original_config = read(cfg_path)
                inv.evidence(cfg_path)
                require(digest(config)==reference["config_hash"]
                        and original_config["config_hash"]==authenticated["config_hash"]
                        and original_config["run_hash"]==reference["trajectory_id"]
                        and config["epochs"]==original_config["epochs"]==50,
                        "History adapter configuration linkage differs")
            else:
                require(reference["config_hash"]==authenticated["config_hash"]
                        and reference["source_hash"]==reference["source_file_sha256"],"S5 legacy linkage differs")
        else:
            require(source_ref==str((OVERNIGHT/"ENDPOINTS.csv").relative_to(P))
                    and reference["source_hash"]==authenticated["source_hash"]
                    and reference["config_hash"]==authenticated["config_hash"], "Sparse published linkage differs")
            inv.evidence(OVERNIGHT/"ENDPOINTS.csv",reference["source_file_sha256"])
        # The original three-way archive and the S5 adapter share the
        # population fingerprint authenticated by the EXP068 reader.
        data_hash = authenticated["data_hash"]
        if path==HISTORY:
            aliases = [v[0] for k,v in s5_records(S5).items() if k[0]==dataset and k[2:]==(seed,readout,"selected")
                       and v[0]["trajectory_id"]==reference["trajectory_id"] and v[0]["model_hash"]==reference["model_hash"]]
            require(len(aliases)==1 and aliases[0]["data_hash"]==data_hash,"History population alias differs")
        else:
            require(reference["data_hash"]==data_hash,"S5 population identity differs")

    require(authenticated["selected_epoch"]==int(reference["epoch"])
            and authenticated["state_hash"]==reference["model_hash"] and authenticated["last_epoch"]==50,
            "Sparse original selected/completion identity differs")
    check_cell_rows(group,authenticated["validation"])
    inv.add(source=scope,scope="fixed-budget reference",role="reference",dataset=dataset,model=endpoint.get("model") or arm,
        config=arm,seed=seed,readout=readout,policy="V",cap=50,last=authenticated["last_epoch"],best=int(endpoint["epoch"]),
        stop_reason="fixed_budget",coverage="certified original complete trajectory and selected-state alias",evidence=path,
        validation=authenticated["validation"],key=authenticated["key"],
        source_hash=authenticated["source_hash"],data_hash=authenticated["data_hash"],config_hash=authenticated["config_hash"],
        trajectory_id=reference["trajectory_id"],state_hash=reference["model_hash"],source_ref=reference["source_ref"],
        source_file_sha256=reference["source_file_sha256"],selected_receipt=reference.get("receipt",reference.get("group_hash")),
        original_alias_config_hash=reference["config_hash"],original_alias_source_hash=reference["source_hash"],
        completion_sha256=authenticated["completion_sha256"],final_evidence=authenticated["evidence"],
        population_source=authenticated.get("population_source"),
        population_source_sha256=authenticated.get("population_source_sha256"))


def verify_components(curves, readout, epoch, selected):
    roles = ["ema_fast", "ema_slow"] if readout == "mh_logit" else [readout]
    components = [curves[role][epoch-1]["model_hash"] for role in roles]
    combined = components[0] if len(components) == 1 else digest(components)
    require(selected["component_roles"] == roles and selected["component_hashes"] == components
            and selected["selected_model_hash"] == combined == curves[readout][epoch-1]["model_hash"],
            f"Invalid ordered component identity {readout}/E{epoch}")


def fixed_frozen(inv, source, path, expected_key, expected_readouts, aggregate=None):
    receipt_path = path/"validation_frozen.json"
    receipt = read(receipt_path)
    inv.evidence(receipt_path)
    manifest_path = path/"run_manifest.json"
    inv.evidence(manifest_path,receipt["manifest_sha256"])
    manifest = read(manifest_path)
    require(receipt["key"] == list(expected_key) and receipt["complete"] and receipt["epochs"]==50
            and receipt["split"]=="validation" and receipt["saved_weights"]==receipt["test_access_count"]==0
            and set(receipt["epoch_sha256"])=={str(e) for e in range(1,51)}
            and set(receipt["selected"])==set(expected_readouts)
            and digest(manifest["config"])==receipt["config_hash"]
            and all(manifest[k]==receipt[k] for k in ("key","data_hash","source_hash","init_hash","trajectory_id")),
            f"Invalid {source} receipt: {receipt_path}")
    if "local_sources" in manifest:
        require(digest(manifest["local_sources"])==receipt["source_hash"],"Frozen source digest differs")
        for name,pin in manifest["local_sources"].items():
            inv.evidence(Path(name),pin)
    curves=defaultdict(list)
    orders=[]
    for epoch in range(1,51):
        ep = path/f"epoch_{epoch:03d}.json"
        inv.evidence(ep,receipt["epoch_sha256"][str(epoch)])
        row=read(ep)
        require(row["epoch"]==epoch and row["test_access_count"]==0
                and set(row["evaluations"])==set(expected_readouts), "Frozen epoch metadata differs")
        orders.append(row["train"]["row_order_hash"])
        for readout, values in row["evaluations"].items():
            curves[readout].append(dict(epoch=epoch, **values))
    require(digest(orders)==receipt["row_order_digest"], "Frozen row order digest differs")
    for readout,curve in curves.items():
        for row in curve:
            epoch = row["epoch"]
            if readout == "mh_logit":
                require(row["model_hash"] == digest([curves[role][epoch-1]["model_hash"]
                                                      for role in ("ema_fast","ema_slow")]),
                        "Invalid same-epoch MH-logit model hash")
            if aggregate is not None:
                ref = aggregate[readout,epoch]
                require(ref["model_hash"] == row["model_hash"] and ref["trajectory_id"] == receipt["trajectory_id"]
                        and all(numeric_metrics(ref).get(k)==v for k,v in numeric_metrics(row).items()),
                        f"R10 source/aggregate epoch mismatch {expected_key}/{readout}/{epoch}")
        peak=best_epoch(curve)
        sel=receipt["selected"][readout]
        verify_components(curves,readout,peak["epoch"],sel)
        require(sel["selected_epoch"]==peak["epoch"] and sel["selected_model_hash"]==peak["model_hash"]
                and sel["metrics"]=={k:v for k,v in peak.items() if k not in ("epoch","model_hash")},
                f"Frozen independent readout differs: {expected_key}/{readout}")
        inv.add(source=source,scope="fixed-budget round",role="primary",dataset=receipt["dataset"],model="M3OE",
            config="/".join(map(str,expected_key[:-1])),seed=expected_key[-1],readout=readout,
            policy="V",cap=50,last=50,best=peak["epoch"],stop_reason="fixed_budget",coverage="full hashed epoch curve",
            evidence=receipt_path,validation=sel["metrics"],key=safe_key("fixed",sha(receipt_path),readout),
            data_hash=receipt["data_hash"],source_hash=receipt["source_hash"],config_hash=receipt["config_hash"],
            init_hash=receipt["init_hash"],trajectory_id=receipt["trajectory_id"],state_hash=peak["model_hash"],
            component_hashes=sel["component_hashes"],component_roles=sel["component_roles"],
            completion_sha256=sha(receipt_path),original_config=manifest["config"])


def r10(inv):
    root=P/"research_report"/ROUNDS["R10"]
    costs=list(rows(root/"tables/trajectory_costs.csv"))
    inv.evidence(root/"tables/trajectory_costs.csv")
    inv.evidence(root/"tables/validation_epochs.csv")
    inv.evidence(root/"tables/validation_selected.csv")
    roster = {(c["dataset"],c["arm"],int(c["seed"])) for c in costs}
    readouts = ("online","ema_fast","ema_slow","ema_teacher","mh_logit")
    require(len(costs)==len(roster)==35 and all({key[2] for key in roster if key[:2]==group}==set(SEEDS)
            for group in {k[:2] for k in roster}), "R10 trajectory roster mismatch")
    aggregate = defaultdict(dict)
    for r in rows(root/"tables/validation_epochs.csv"):
        if r["split"] == "validation":
            k = (r["dataset"],r["arm"],int(r["seed"]))
            ep = r["readout"],int(r["epoch"])
            require(ep not in aggregate[k], "Duplicate R10 Validation epoch key")
            aggregate[k][ep] = r
    require(set(aggregate)==roster and all(set(v)=={(rd,e) for rd in readouts for e in range(1,51)}
            for v in aggregate.values()), "R10 complete epoch/readout roster mismatch")
    selected_rows=[r for r in rows(root/"tables/validation_selected.csv") if r["split"]=="validation"]
    selected={(r["dataset"],r["arm"],int(r["seed"]),r["readout"]):r for r in selected_rows}
    require(len(selected)==len(selected_rows) and set(selected)=={k+(rd,) for k in roster for rd in readouts},"R10 selected Validation table coverage differs")
    for c in costs:
        k=(c["dataset"],c["arm"],int(c["seed"]))
        count=len(inv.rows)
        inv.attempt(f"R10/{k}",fixed_frozen,"R10",Path(c["root"]),k,
                    readouts,aggregate[k])
        for row in inv.rows[count:]:
            ref=selected[k+(row["readout"],)]
            require(int(ref["selected_epoch"])==row["selected_epoch"] and ref["selected_model_hash"]==row["state_hash"]
                    and all(numeric_metrics(ref).get(k)==v for k,v in numeric_metrics(row["validation"]).items())
                    and json.loads(ref["component_hashes"])==row["component_hashes"],
                    "R10 selected table differs from frozen trajectory")


def current(inv):
    keys=[]
    for profile in ("KR_R5","ML_A00","ML_7R"):
        for arm in range(2,7) if profile=="ML_7R" else range(9):
            settings=("BASE","EPS_UP","LAM_UP") if profile!="ML_7R" and arm in (1,2,4,5) else ("BASE",)
            keys.extend((profile,f"A{arm}_{setting}",seed) for setting in settings for seed in SEEDS)
    require(len(keys)==195,"Current VA-HAT roster mismatch")
    for key in keys:
        run_root=R/"runs"/key[0]/key[1]/f"s{key[2]}"
        paths=list(run_root.glob("*/validation_frozen.json"))
        if not paths:
            inv.pending.append(dict(source="VA-HAT",key=list(key),status="pending_completion"))
            continue
        require(len(paths)==1,f"Multiple current validation completions: {key}")
        inv.attempt(f"VA-HAT/{key}",fixed_frozen,"VA-HAT",paths[0].parent,key,
                    ("online","ema_fast","ema_teacher"))


def s5_direct(inv):
    inv.evidence(S5,"81c49bdef44e121e11538761327b296b122879e62f56bd02aecf0861c9439f32")
    inv.evidence(HISTORY,"7d22cf5c76480d40108dfea4b73bce5f6a380fa3bf21b4923445bd534c77b570")
    groups=s5_records(S5)
    for k, group in sorted(groups.items()):
        dataset,arm,seed,readout,rule=k
        if arm not in ("A00","M3OE_FIXED1_ADAPTED","HYPERGATE","AUTOIFS","A21","A22") or rule!="selected":
            continue
        if arm in ("A21","A22") and readout!="fixed_ema":
            continue
        first=group[0]
        endpoint=dict(first,source_table=str(S5))
        endpoint.update({f"{r['cell']}_{field}":r[source_field] for r in group if r["cell"] in
                         {f"d{d}t{t}" for d in range(3) for t in range(2)}
                         for field,source_field in (("auc","auc"),("logloss","logloss"),("count","support"),("positive","positive"))})
        inv.attempt(f"S5/{k}",sparse_ref,"EXP080" if arm in ("A21","A22") else "EXP068-reference",
                    k[:4],endpoint)


def legacy_sota(inv):
    path=P/"research_reports/mdmt_baselines_2526/FORMAL_RAW_RESULTS.json"
    inv.evidence(path)
    record=read(path)
    selected=[r for r in record["runs"] if r["method"] in ("HYPERGATE","AUTOIFS")]
    require(len(selected)==20,"Legacy SOTA matrix mismatch")
    for run in selected:
        model, dataset,seed=run["method"],run["dataset"],run["seed"]
        stage="reuse" if model=="AUTOIFS" else "train"
        config=run["config"]["models"][model]
        cap=config["reuse_max_epochs"] if stage=="reuse" else config["max_epochs"]
        tolerance=run["config"]["metrics"]["tie_tolerance"]
        curve=[dict(epoch=r["epoch"], **r["validation"]) for r in run["epochs"]
               if r["stage"]==stage and "validation" in r]
        require(run["status"] in ("TRAIN_COMPLETE_NOT_EVALUATED","COMPLETE") and run["phase"]=="formal",
                "Legacy trajectory incomplete")
        L=run["final_epoch"]
        consecutive(curve,L)
        selected=best_epoch(curve,"macro_logloss",tolerance=tolerance,minimize=True)
        require(selected["epoch"]==run["selected_epoch"],"Legacy loss selection differs")
        validation = dict(run["selected_validation"])
        require(validation == {k:v for k,v in selected.items() if k!="epoch"}, "Legacy selected metrics differ")
        for cell in validation["cells"]:
            name = f"d{cell['domain']}t{cell['task']}"
            for field in ("auc","logloss","n","positive","negative"):
                validation[f"{name}_{field}"] = cell[field]
        inv.add(source="legacy-SOTA",scope="legacy independent protocol",role="reference",dataset=dataset,model=model,
            config=stage,seed=seed,readout="selected",policy="P",cap=cap,last=L,best=selected["epoch"],
            stop_reason="max_budget" if L==cap else "patience",coverage="complete native phase curve",
            evidence=path,validation=validation,selection=f"strict macro LogLoss with tolerance={tolerance}",
            config_hash=digest(config),source_hash=digest(run["source_commits"]),
            original_config=config,global_steps=run["global_steps"])


EXP068_READOUTS = (("A0","online"),("A0","fixed_ema"),("GAUSSIAN_A1","fixed_ema"),
                   ("HYPERGATE","online"),("AUTOIFS","online"),
                   *((arm,kind) for arm in ("P01","C_MIX","C_MIX_P01_SERIAL_V1")
                     for kind in ("online","fixed_ema")))


def historical_curve_key(row):
    arm = row["arm"]
    kind = row["estimator"] or row["model_kind"]
    if arm == "Gaussian":
        require(row["estimator"]=="" and kind=="fixed_ema", "Unexpected Gaussian historical alias")
        arm = "GAUSSIAN_A1"
    return row["dataset"],arm,int(row["seed"]),kind


def compare_curves(aggregate, original):
    aggregate.sort(key=lambda x:int(x["epoch"]))
    original.sort(key=lambda x:int(x["epoch"]))
    consecutive(aggregate,50)
    consecutive(original,50)
    for a,b in zip(aggregate,original,strict=True):
        same_metrics(b,a)
    return original


def historical_exp068(inv):
    """Authenticate the registered curves against the original pinned scalar sources."""
    import tarfile
    archive_root=P.with_name("phase0-3_overnight_ab")/"research_reports/2026-11-03_overnight_AB"
    table=OVERNIGHT/"ENDPOINTS.csv"
    inv.evidence(table,"eb260009b1172f3fb4ed25a12cc1836c06a1ffb24bf583cea1e7e08de4943fce")
    archive_path=archive_root/"raw_training_scalars.tar.gz"
    archive_manifest=read(archive_root/"RAW_ARTIFACTS_MANIFEST.json")
    inv.evidence(archive_path,archive_manifest["archive_sha256"])
    inv.evidence(archive_root/"RAW_ARTIFACTS_MANIFEST.json")
    pins={e["path"]:e["sha256"] for e in archive_manifest["files"]}
    curve_path=archive_root/"VALIDATION_CURVES.csv.zst"
    inv.evidence(curve_path)
    with subprocess.Popen(["zstd","-dc",str(curve_path)],stdout=subprocess.PIPE,text=True) as proc:
        curves=defaultdict(list)
        for row in csv.DictReader(proc.stdout):
            if row["stage"] in ("train","reuse",""):
                curves[historical_curve_key(row)].append(row)
        require(proc.wait()==0,"Cannot decompress original Validation curve")
    original_curves=defaultdict(list)
    five_curve=FIVE/"validation_epochs.csv"
    inv.evidence(five_curve,pins[str(five_curve.relative_to(P))])
    for row in rows(five_curve):
        original_curves[row["key"],row["model_kind"]].append(row)
    legacy_cost_path=FIVE/"costs.csv"
    inv.evidence(legacy_cost_path)
    legacy_costs=defaultdict(list)
    for row in rows(legacy_cost_path):
        if row["cost_role"]=="historical_control_reference":
            legacy_costs[row["run_hash"]].append(row)
    endpoints={}
    expected={(d,a,s,k) for d in DATASETS for a,k in EXP068_READOUTS for s in SEEDS}
    for row in rows(table):
        if row["split"]=="validation":
            key=(row["dataset"],row["arm"],int(row["seed"]),row["estimator"],row["checkpoint"])
            if key[:4] in expected:
                require(key not in endpoints,"Duplicate EXP068 endpoint key")
                endpoints[key]=row
    require(set(endpoints)=={key+(checkpoint,) for key in expected for checkpoint in ("selected","E10","E50")},
            "EXP068 registered endpoint roster differs")
    # Read the small authorized epoch/selection/receipt members once in tar order.
    # Exclude archived endpoint and Test files.
    frozen_config_path = "artifacts/mdmt_overnight_ab_20261103/attempt1/CONFIGURATION_FROZEN.json"
    requested = {frozen_config_path}
    frozen_roots = set()
    for key in expected:
        ep = endpoints[key+("selected",)]
        relative = Path(ep["source_path"] or ep["source_result"])
        if relative.is_absolute():
            relative = relative.relative_to(P)
        requested.add(str(relative))
        if relative.name=="selection_frozen.json":
            frozen_roots.add(str(relative.parent))
            requested.add(str(relative.with_name("DONE.json")))
    members={}
    with tarfile.open(archive_path) as archive:
        for entry in archive:
            name=entry.name
            if name in requested or (str(Path(name).parent.parent) in frozen_roots
                                     and re.search(r"/launch_[^/]+/epoch_\d+\.json$",name)):
                if name in pins:
                    blob=archive.extractfile(entry).read()
                    require(hashlib.sha256(blob).hexdigest()==pins[name],f"Original scalar archive mismatch: {name}")
                    members[name]=blob

    def member(name, pin=None):
        blob=members[name]
        require(pin is None or hashlib.sha256(blob).hexdigest()==pin,f"Original scalar source mismatch: {name}")
        return blob

    frozen_config = json.loads(member(frozen_config_path))
    populations = {}
    for dataset in DATASETS:
        population_path = S5.parents[1]/f"{dataset}_data_identity.json"
        inv.evidence(population_path)
        population = read(population_path)
        original_population = frozen_config["data"][dataset]
        require(population["raw_sha256"]==RAW_SHA[dataset] and population["dataset"]==dataset
                and all(population[field]==original_population[field] for field in
                    ("raw_sha256","array_hashes","split_row_fingerprints","split_row_id_hashes",
                     "encoder_hash","scaler_hash","split_rows","preprocessing_fit")),
                "EXP068 original population fingerprints differ")
        populations[dataset] = digest(population)

    for k in sorted(expected):
        dataset,arm,seed,estimator=k
        row=endpoints[k+("selected",)]
        final=endpoints[k+("E50",)]
        def add():
            relative=Path(row["source_path"] or row["source_result"])
            if relative.is_absolute():
                relative=relative.relative_to(P)
            source_pin=row["source_sha256"] or row["source_result_sha256"]
            blob=member(str(relative),source_pin)
            for checkpoint in ("selected","E10","E50"):
                ep=endpoints[k+(checkpoint,)]
                require(all(ep[field]==row[field] for field in ("trajectory_id","source_hash","config_hash","source_sha256","source_path"))
                        and (checkpoint=="selected" or int(ep["epoch"])==int(checkpoint[1:])),
                        "EXP068 endpoint provenance/epoch differs")
            if relative.name=="selection_frozen.json":
                frozen=json.loads(blob)
                job, = [j for j in frozen_config["matrices"]["jobs"] if
                        (j["dataset"],j["arm"],j["seed"])==(dataset,arm,seed)]
                require(frozen["trajectory_id"]==row["trajectory_id"]
                        and frozen["configuration_frozen_sha256"]==pins[frozen_config_path]
                        and job["final_epochs"]==50,"Archived frozen trajectory differs")
                done_path=str(relative.with_name("DONE.json"))
                done=json.loads(member(done_path))
                require(done["completed"] and done["trajectory_id"]==row["trajectory_id"]
                        and done["files"]["selection_frozen.json"]==source_pin,"Archived DONE receipt mismatch")
                original=[]
                final_commits=[]
                for ep,pin in frozen["validation_files"].items():
                    event=json.loads(member(str(relative.parent/ep),pin))
                    if event["stage"]!=row["stage"]:
                        continue
                    metrics=event["validation"]
                    if "macro_auc" not in metrics:
                        metrics=metrics[estimator]
                    original.append(dict(epoch=event["epoch"],**metrics))
                    if event["epoch"]==50:
                        final_commits.append(event)
                curve=compare_curves(curves[k],original)
                for checkpoint in ("selected","E10","E50"):
                    point=frozen["endpoints"][estimator][checkpoint]
                    ep=endpoints[k+(checkpoint,)]
                    require(point["epoch"]==int(ep["epoch"]) and point["model_hash"]==ep["model_hash"],
                            "Archived frozen endpoint differs")
                    same_metrics(point["validation"],ep)
                require(len(final_commits)==1 and final_commits[0]["completed_final"]==50
                        and final_commits[0]["complete"] is True, "Archived final stage incomplete")
                completion_sha=pins[done_path]
            else:
                original=original_curves[row["trajectory_id"],estimator]
                curve=compare_curves(curves[k],original)
                require(all(historical_curve_key(dict(e,estimator=""))==k and e["key"]==row["trajectory_id"]
                            for e in original),"Five-seed curve trajectory alias differs")
                if relative.suffix==".json":
                    receipt=json.loads(blob)
                    job=receipt["job"]
                    require(receipt["epochs"]==50 and job["dataset"]==dataset and int(job["seed"])==seed
                            and job["key"]==row["trajectory_id"],"Archived result incomplete or wrong trajectory")
                    for checkpoint in ("selected","E10","E50"):
                        ep=endpoints[k+(checkpoint,)]
                        metrics=receipt["selected_validation" if checkpoint=="selected" else checkpoint+"_validation"][estimator]
                        hashes=receipt["selected_hashes" if checkpoint=="selected" else checkpoint+"_hashes"]
                        require(hashes[estimator]==ep["model_hash"],"Archived result endpoint hash differs")
                        same_metrics(metrics,ep)
                    require(receipt["selected_epochs"][estimator]==int(row["epoch"]),"Archived result selected epoch differs")
                    completion_sha=source_pin
                else:
                    require(relative.name=="validation_metrics.csv","Unknown original scalar source")
                    costs=legacy_costs[row["trajectory_id"]]
                    require(len(costs)==1,"Legacy control lacks unique original cost completion")
                    cost=costs[0]
                    cfg_path=P/cost["output_dir"]/"resolved_config.json"
                    cfg=read(cfg_path)
                    inv.evidence(cfg_path)
                    require(int(cost["epochs"])==cfg["epochs"]==50 and int(cost["global_step"])>0
                            and (cost["dataset"],int(cost["seed"]),cost["config_hash"],cost["run_hash"])
                            ==(dataset,seed,row["config_hash"],row["trajectory_id"])
                            and cfg["run_hash"]==row["trajectory_id"] and cfg["config_hash"]==row["config_hash"],
                            "Legacy control completion/config identity differs")
                    kind="online" if estimator=="online" else "H2" if dataset=="movielens" else "ema995"
                    raw_arm="A1_EMA" if arm=="GAUSSIAN_A1" else "A0" if estimator=="online" else "A0_EMA"
                    original_endpoints=[r for r in csv.DictReader(io.StringIO(blob.decode())) if
                        (r["dataset"],int(r["seed"]),r["run_hash"],r["model_kind"],r["arm"])
                        ==(dataset,seed,row["trajectory_id"],kind,raw_arm)]
                    require(len(original_endpoints)==3,"Legacy control endpoint roster differs")
                    for point in original_endpoints:
                        ep=endpoints[k+(point["checkpoint"],)]
                        require(point["config_hash"]==row["config_hash"] and int(point["epoch"])==int(ep["epoch"])
                                and point["model_hash"]==ep["model_hash"],"Legacy control endpoint identity differs")
                        same_metrics(point,ep)
                    completion_sha=sha(legacy_cost_path)
            normalized=[dict(epoch=int(e["epoch"]),macro_auc=math.fsum(float(e[f"d{d}t{t}_auc"])
                             for d in range(3) for t in range(2))/6) for e in curve]
            best=best_epoch(normalized)["epoch"]
            require(best==int(row["epoch"]),"Archived full-precision selected endpoint mismatch")
            fields={f"d{d}t{t}_{metric}" for d in range(3) for t in range(2) for metric in ("auc","logloss","count","positive")}
            for checkpoint in ("selected","E10","E50"):
                ep=endpoints[k+(checkpoint,)]
                same_metrics(ep,curve[int(ep["epoch"])-1],fields=fields)
            inv.add(source="EXP068",scope="fixed-budget registered comparison",role="primary",
                dataset=dataset,model=row["method"] or arm,config=arm,seed=seed,readout=estimator,
                policy="V",cap=50,last=50,best=best,stop_reason="fixed_budget",coverage="full archived curve and completed source",
                evidence=f"{archive_path}:{relative}",validation=numeric_metrics(row),source_hash=row["source_hash"],
                config_hash=row["config_hash"],trajectory_id=row["trajectory_id"],state_hash=row["model_hash"],
                data_hash=populations[dataset],population_source=f"{archive_path}:{frozen_config_path}",
                population_source_sha256=pins[frozen_config_path],
                key=safe_key("fixed",row["trajectory_id"],estimator),completion_sha256=completion_sha,
                source_file_sha256=source_pin,curve_sha256=sha(curve_path))
            for checkpoint in ("E10","E50"):
                ep=endpoints[k+(checkpoint,)]
                inv.add(source="EXP068-fixed",scope="registered fixed endpoint",role="fixed",
                    dataset=dataset,model=row["method"] or arm,config=arm,seed=seed,readout=estimator,
                    policy="F",cap=50,last=50,best=int(ep["epoch"]),stop_reason="fixed_budget",
                    coverage="full archived curve and completed source",evidence=f"{archive_path}:{relative}",
                    validation=numeric_metrics(ep),source_hash=row["source_hash"],config_hash=row["config_hash"],
                    trajectory_id=row["trajectory_id"],state_hash=ep["model_hash"],
                    data_hash=populations[dataset],population_source=f"{archive_path}:{frozen_config_path}",
                    population_source_sha256=pins[frozen_config_path],
                    key=safe_key("fixed",row["trajectory_id"],estimator,checkpoint),
                    completion_sha256=completion_sha,source_file_sha256=source_pin,curve_sha256=sha(curve_path),
                    selection=f"fixed {checkpoint}")
        try:
            add()
        except (ValueError,OSError,KeyError,TypeError,IndexError,StopIteration) as exc:
            inv.errors.append(dict(scope=f"EXP068/{k}",error=str(exc)))


def build(output: Path, *, require_current: bool):
    """Build a certified inventory. Preliminary mode permits pending current keys."""
    sha.cache_clear()
    s5_records.cache_clear()
    inv=Inventory()
    for model in BASELINES:
        for dataset in DATASETS:
            inv.attempt(f"EXP088/{model}/{dataset}",exp088_group,model,dataset)
            inv.attempt(f"EXP088-archive/{model}/{dataset}",archived_exp088,model,dataset)
    for dataset in DATASETS:
        for model in ("MMoE","PLE","STAR","MultiFS"):
            inv.attempt(f"EXP091/{model}/{dataset}",sync_group,"EXP091",model,dataset)
        inv.attempt(f"EXP092/PLE/{dataset}",sync_group,"EXP092","PLE",dataset)
    for dataset,arms in (("movielens",("D","E","G","S","T")),
                         ("kuairand",("A","D","E","E_order","G","S","T"))):
        for arm in arms:
            for model in ("PLE","MMoE"):
                inv.attempt(f"EXP093/{dataset}/{arm}/{model}",protocol_group,dataset,arm,model)
                if arm in (("E","S") if dataset=="movielens" else ("A","S")):
                    inv.attempt(f"EXP093-domain/{dataset}/{arm}/{model}",domain_group,dataset,arm,model)
    inv.attempt("EXP068",historical_exp068)
    for scope in ("R5","R7","R9"):
        inv.attempt(scope,fixed_round,scope)
    inv.attempt("R10",r10)
    inv.attempt("S5",s5_direct)
    inv.attempt("legacy-SOTA",legacy_sota)
    inv.attempt("VA-HAT",current)
    expected={"EXP088":84,"EXP091":130,"EXP092":20,"EXP092-reference":40,"EXP093":120,"EXP093-domain":120,
              "R5":60,"R7":155,"R9":146,"R10":175,"EXP068":110,"EXP068-fixed":220,
              "EXP068-reference":40,"EXP080":20,"legacy-SOTA":20}
    r9_counts=Counter(r["role"] for r in inv.rows if r["source"]=="R9")
    r9_screen = [r for r in inv.rows if r["source"]=="R9" and r["role"]=="screen"]
    r9_groups = {(r["dataset"],r["config"],r["seed"]) for r in r9_screen}
    if r9_counts != {"screen":140,"reference":6} or len(r9_groups)!=28 or any(
            k[2]!=2022 or {r["readout"] for r in r9_screen if (r["dataset"],r["config"],r["seed"])==k}
            != {"online","ema_fast","ema_slow","ema_teacher","mh_logit"} for k in r9_groups):
        inv.errors.append(dict(scope="R9",error=f"Role coverage differs: {r9_counts}"))
    if sum(r["source"]=="VA-HAT" for r in inv.rows)+3*len(inv.pending)!=195*3:
        inv.errors.append(dict(scope="VA-HAT",error="Complete/pending current readout coverage differs"))
    actual=Counter(r["source"] for r in inv.rows)
    for source,count in expected.items():
        if actual[source]!=count:
            inv.errors.append(dict(scope=source,error=f"Scope coverage {actual[source]} != {count}"))
    return inv.result(Path(output),require_current)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--require-current",action="store_true")
    args=parser.parse_args()
    manifest=build(args.output,require_current=args.require_current)
    print(json.dumps({k:manifest[k] for k in ("certified","complete","current_complete","scope_counts","errors")},indent=2))
    raise SystemExit(0 if manifest["certified"] else 1)
