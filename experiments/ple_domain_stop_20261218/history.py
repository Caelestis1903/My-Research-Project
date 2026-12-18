"""Frozen EXP093 Validation histories and the public per-domain callback."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

from ..ple_protocol_20261218 import runner as original
from ..ple_protocol_20261218.population import Population
from ..published_models_20261215.data import exp068, read_json
from ..published_models_20261215.runner import sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL_COMMIT = "79bd289f9b27504a4a6aa59caf99ecfe99846f33"
SEEDS = tuple(range(2022, 2027))
MODELS = ("PLE", "MMoE")
ARMS = {"movielens": ("E", "S"), "kuairand": ("A", "S")}
GROUPS = tuple((dataset, arm, model) for dataset, arms in ARMS.items()
               for arm in arms for model in MODELS)
CAP = 50
PATIENCE = 10
CELL_FIELDS = ("auc", "logloss", "count", "positive", "negative", "positive_rate")
TRAIN_FIELDS = ("route", "rows", "labels", "updates", "cumulative_updates", "objective", "domain_rows")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def domain_metrics(scores, d):
    return {f"d{d}t{t}_{field}": scores[f"d{d}t{t}_{field}"]
            for t in range(2) for field in CELL_FIELDS}


def domain_auc(scores, d):
    values = [scores[f"d{d}t{t}_auc"] for t in range(2)]
    require(all(v is not None and math.isfinite(v) for v in values), "Undefined domain AUC")
    return math.fsum(values) / 2


class DomainStop:
    def __init__(self):
        self.B = 0.0
        self.b = None
        self.w = 0
        self.epoch = 0
        self.H = None
        self.r = None
        self.branch = None

    def update(self, epoch, auc):
        require(self.H is None and epoch == self.epoch + 1 and epoch <= CAP,
                "Source callback epochs must be sequential and stop at its first decision")
        require(auc is not None and math.isfinite(auc), "Undefined domain AUC")
        self.epoch = epoch
        if auc > self.B:
            self.B, self.b, self.w = auc, epoch, 0
        else:
            self.w += 1
        if self.w == PATIENCE:
            self.H, self.r, self.branch = epoch, self.b, "patience"
        elif epoch == CAP:
            self.H, self.r, self.branch = epoch, epoch, "cap"
        return self.H is not None

    def record(self):
        status = "censored" if self.H is None else "covered"
        reason = None
        if self.H is not None and self.r is None:
            status, reason = "unavailable", "Patience restoration has no best weights (best_auc=0)"
        return dict(status=status, H=self.H, b=self.b, r=self.r, branch=self.branch,
                    best_auc=self.B, non_improvement=self.w, observed_epochs=self.epoch, reason=reason)


def inspect_domain(curve, d):
    stop = DomainStop()
    try:
        for entry in curve[:CAP]:
            if stop.update(entry["epoch"], domain_auc(entry["validation"], d)):
                break
    except ValueError as error:
        return stop.record() | dict(status="unavailable", reason=str(error))
    return stop.record()


def prepare_identity(args):
    """Validate the original receipt using its pinned commit, independent of current HEAD."""
    preparation = read_json(args.cache_dir / "PREPARATION.json")
    source = preparation["source"]
    require(source["repository_commit"] == ORIGINAL_COMMIT, "Original source commit mismatch")
    require(exp068.digest({k: v for k, v in source.items() if k != "sha256"}) == source["sha256"],
            "Original source receipt digest mismatch")
    for name, expected in source["files"].items():
        require(sha(ROOT / name) == expected, f"Original source dependency mismatch: {name}")
    explicit = source["explicit_config"]
    require(Path(explicit["path"]).resolve() == original.HERE / "matrix.json"
            and sha(Path(explicit["path"])) == explicit["sha256"], "Original matrix mismatch")
    require(tuple(original.MATRIX["seeds"]) == SEEDS and tuple(original.MATRIX["models"]) == MODELS
            and original.MATRIX["max_epochs"] == CAP and original.MATRIX["patience"] == PATIENCE,
            "Original experimental matrix mismatch")
    # The raw input paths come from the frozen receipt. The original helper only stats them.
    inputs = SimpleNamespace(**{name: Path(item["path"]) for name, item in preparation["inputs"].items()})
    require(original.raw_data_identity(inputs) == preparation["inputs"], "Raw input stat mismatch")
    audit_sha256 = sha(args.cache_dir / "AUDIT.json")
    approval = read_json(args.population_approval)
    require(audit_sha256 == preparation["audit_sha256"] == approval["audit_sha256"]
            and approval["source_commit"] == ORIGINAL_COMMIT, "Population approval mismatch")
    # Only supplement source files and the approved design are included in the new digest.
    paths = [HERE / name for name in ("history.py", "replay.py", "runner.py", "tables.py",
                                      "examples/run.py", "tests/test_domain_stop.py", "DESIGN.md")]
    files = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    receipt = dict(files=files, original_commit=ORIGINAL_COMMIT, original_source_sha256=source["sha256"],
                   cache_dir=str(args.cache_dir), population_approval=str(args.population_approval),
                   original_raw=str(args.original_raw), raw_inputs=preparation["inputs"],
                   preparation_sha256=sha(args.cache_dir / "PREPARATION.json"),
                   approval_sha256=sha(args.population_approval), audit_sha256=audit_sha256)
    receipt["sha256"] = exp068.digest(receipt)
    receipt["repository_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return preparation, receipt


class NotFrozen(Exception):
    pass


def validation_events(path, freeze_hash):
    """Read only the original Validation prefix. Stop at the freeze event."""
    start = None
    fits, peaks, complete = {}, {}, {}
    digest = sha256()
    with path.open("rb") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                if not line.endswith(b"\n"):
                    raise NotFrozen("Validation events still being written") from error
                raise
            digest.update(line)
            kind = event["event"]
            if kind == "start":
                start = event
            elif kind == "fit_start":
                fits[event["seed"]] = event
            elif kind == "validation_peak":
                peaks.setdefault(event["seed"], {})[event["epoch"]] = event
            elif kind == "fit_complete":
                complete[event["seed"]] = event
            elif kind == "configuration_frozen":
                require(event["configuration_sha256"] == freeze_hash, "Freeze event hash mismatch")
                break
        else:
            raise NotFrozen("Validation freeze event is pending")
    require(start is not None and set(fits) == set(peaks) == set(complete) == set(SEEDS),
            "Original Validation event prefix is incomplete")
    return start, fits, peaks, complete, digest.hexdigest()


def check_seed(run, frozen_seed, context, population, fit, peaks, complete):
    require(all(run[key] == val for key, val in context.items()), "Seed identity mismatch")
    event_context = {k: v for k, v in context.items() if k != "config"}
    require(all(event.get(k) == v for event in (fit, complete, *peaks.values())
                for k, v in event_context.items()), "Original seed event identity mismatch")
    selection, curve = run["selection"], run["curve"]
    require(dict(seed=run["seed"], **selection) == frozen_seed["selection"], "Frozen selection mismatch")
    L = run["last_epoch"]
    require(1 <= L <= original.MATRIX["extended_epochs"] and len(curve) == L
            and [e["epoch"] for e in curve] == list(range(1, L + 1)), "Nonconsecutive curve")
    require(len(selection["state_sha256"]) == len(run["initial_state_sha256"]) == 3,
            "Missing route state hash")
    best = max(curve, key=lambda e: e["validation"]["macro_auc"])
    require(selection["epoch"] == best["epoch"] and selection["validation"] == best["validation"]
            and run["last_validation"] == curve[-1]["validation"]
            and run["stages"]["selected"]["metrics"] == best["validation"]
            and run["stages"]["selected"]["epoch"] == best["epoch"]
            and run["stages"]["last"]["metrics"] == curve[-1]["validation"]
            and run["stages"]["last"]["epoch"] == L,
            "Original selection/last differs from its Validation curve")
    require(run["final_macro_auc_curve"] == [e["validation"]["macro_auc"] for e in curve],
            "Original AUC curve mismatch")
    for name in ("members", "initial_state_sha256", "batch_order_identity", "config"):
        require(run[name] == fit[name], f"Original fit_start {name} mismatch")
    require(complete["selection"] == selection and complete["last_epoch"] == L
            and complete["stop_reason"] == run["stop_reason"] and complete["extended"] == run["extended"],
            "Original fit_complete mismatch")
    require(len(run["members"]) == len(run["batch_order_identity"]) == len(fit["optimizers"]) == 3,
            "Original route metadata incomplete")
    for d, (member, ordering) in enumerate(zip(run["members"], run["batch_order_identity"], strict=True)):
        route_seed = run["seed"] + 100_000 * d
        require(member["route"] == member["domain"] == ordering["route"] == d and member["task"] is None
                and member["route_seed"] == ordering["route_seed"] == route_seed
                and ordering["batch_size"] == run["config"]["batch_size"]
                and ordering["algorithm"] == "torch.randperm, natural tail", "Original physical route identity mismatch")
    last_best = -math.inf
    expected_peaks = []
    for e in curve:
        scores = e["validation"]
        aucs = [scores[f"d{d}t{t}_auc"] for d in range(3) for t in range(2)]
        require(all(v is not None and math.isfinite(v) for v in aucs)
                and scores["macro_auc"] == math.fsum(aucs) / 6, "Original Macro AUC mismatch")
        epoch = e["epoch"]
        if scores["macro_auc"] > last_best:
            peak = peaks[epoch]
            expected_peaks.append(epoch)
            require(peak["validation"] == scores and len(peak["state_sha256"]) == 3
                    and peak["updates"] == [item["cumulative_updates"] for item in e["training"]],
                    "Original Validation peak metadata mismatch")
            last_best = scores["macro_auc"]
        require(len(e["training"]) == 3, "Original training routes incomplete")
        for d in range(3):
            roles = population.manifest["physical_domains"][d]["roles"]
            training = e["training"][d]
            n = roles["train"]["rows"]
            updates = math.ceil(n / run["config"]["batch_size"])
            require(training["route"] == d and training["rows"] == n and training["labels"] == 2 * n
                    and training["updates"] == updates and training["cumulative_updates"] == epoch * updates
                    and training["domain_rows"] == [n if i == d else 0 for i in range(3)]
                    and all(math.isfinite(x) for x in training["objective"].values()),
                    "Original training counts/objective mismatch")
            for t in range(2):
                cell = f"d{d}t{t}"
                count, positive = scores[f"{cell}_count"], scores[f"{cell}_positive"]
                require(count == roles["validation"]["rows"] and 0 < positive < count
                        and positive == curve[0]["validation"][f"{cell}_positive"]
                        and scores[f"{cell}_negative"] == count - positive
                        and scores[f"{cell}_positive_rate"] == positive / count
                        and math.isfinite(scores[f"{cell}_logloss"]), "Original Validation support mismatch")
    peak = peaks[selection["epoch"]]
    require(set(peaks) == set(expected_peaks) and all(peak[k] == v for k, v in selection.items()),
            "Original selected peak state mismatch")


def read_group(args, group, preparation):
    dataset, arm, model = group
    directory = args.original_raw / dataset / arm / model
    freeze_path = directory / "CONFIGURATION_FROZEN.json"
    if not freeze_path.is_file():
        raise NotFrozen("Original five-seed configuration freeze pending")
    freeze_hash = sha(freeze_path)
    start, fits, peaks, complete, prefix_hash = validation_events(directory / "events.jsonl", freeze_hash)
    frozen = read_json(freeze_path)
    config = original.config_for(dataset, arm, model)
    context = dict(dataset=dataset, arm=arm, model=model, config=config)
    require(all(frozen[k] == start[k] == v for k, v in context.items())
            and tuple(frozen["seeds"]) == tuple(start["seeds"]) == SEEDS
            and frozen["protocol"] == start["protocol"] == original.PROTOCOL,
            "Frozen configuration mismatch")
    source = preparation["source"]
    require(frozen["source"] == read_json(directory / "SOURCE.json") == source
            and frozen["preparation"] == preparation and start["source_sha256"] == source["sha256"]
            and start["audit_sha256"] == preparation["audit_sha256"]
            and start["inputs"] == preparation["inputs"], "Frozen preparation/source mismatch")
    population = Population(dataset, arm, args.cache_dir)
    require(frozen["population"] == read_json(directory / "POPULATION.json") == population.manifest,
            "Frozen population mismatch")
    require(population.manifest["dataset"] == dataset and population.manifest["arm"] == arm
            and population.manifest.get("base_arm", arm) == (ARMS[dataset][0] if arm == "S" else arm)
            and [d["physical_domain"] for d in population.manifest["physical_domains"]] == [0, 1, 2],
            "Frozen physical population/base-arm mapping mismatch")
    require(len(frozen["selections"]) == len(SEEDS), "Frozen selections incomplete")
    runs, records = {}, []
    for seed, selection in zip(SEEDS, frozen["selections"], strict=True):
        path = directory / f"seed_{seed}.json"
        seed_hash = sha(path)
        require(seed_hash == selection["seed_file_sha256"], f"Frozen seed SHA-256 mismatch: {path}")
        run = read_json(path)
        check_seed(run, selection, dict(context, seed=seed), population, fits[seed], peaks[seed], complete[seed])
        runs[seed] = run
        for d in range(3):
            decision = inspect_domain(run["curve"], d)
            costs = [e["training"][d]["seconds"] + e["validation_cost"]["members"][d]["seconds"]
                     for e in run["curve"][:CAP]]
            records.append(dict(dataset=dataset, arm=arm, model=model, seed=seed, physical_domain=d,
                                original_L=run["last_epoch"], original_sync=run["selection"]["epoch"],
                                original_extended=run["extended"], seed_sha256=seed_hash,
                                freeze_sha256=freeze_hash, original_device=start["hardware"]["device"],
                                original_device_name=start["hardware"]["device_name"],
                                max_replay_seconds_estimate=CAP * math.fsum(costs) / len(costs)
                                if decision["status"] == "censored" else 0,
                                saved_training_epochs=decision["H"] if decision["status"] == "covered" else 0,
                                **decision))
    return dict(frozen=frozen, population=population, runs=runs, records=records, context=context,
                original_directory=str(directory), population_sha256=exp068.digest(population.manifest),
                population_file_sha256=sha(directory / "POPULATION.json"), source_file_sha256=sha(directory / "SOURCE.json"),
                freeze_sha256=freeze_hash, validation_events_sha256=prefix_hash, hardware=start["hardware"],
                fits=fits, peaks=peaks)
