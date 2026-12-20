"""Validation-only extension of EXP093 physical-domain source stopping."""
from pathlib import Path
from types import SimpleNamespace
import math
import time


class DomainStop:
    """Original source callback with an independent loop ceiling."""
    def __init__(self, cap):
        self.cap = cap
        self.B, self.b, self.w, self.epoch = 0., None, 0, 0
        self.H = self.r = self.branch = None

    def update(self, epoch, auc):
        if self.H is not None or epoch != self.epoch + 1 or epoch > self.cap:
            raise ValueError("Domain callback requires sequential epochs through first stop")
        if auc is None or not math.isfinite(auc):
            raise ValueError("Undefined domain AUC")
        self.epoch = epoch
        if auc > self.B:
            self.B, self.b, self.w = auc, epoch, 0
        else:
            self.w += 1
        if self.w == 10:
            self.H, self.r, self.branch = epoch, self.b, "patience"
        elif epoch == self.cap:
            self.H, self.r, self.branch = epoch, epoch, "cap"
        return self.H is not None

    def record(self):
        return dict(status=("censored" if self.H is None else
                            "unavailable" if self.r is None else "covered"),
                    H=self.H, b=self.b, r=self.r, branch=self.branch, best_auc=self.B,
                    non_improvement=self.w, observed_epochs=self.epoch,
                    reason="Patience restoration has no best weights (best_auc=0)"
                    if self.H is not None and self.r is None else None)


def inspect(curve, domain, cap):
    stop = DomainStop(cap)
    for entry in curve:
        scores = entry["validation"]
        auc = math.fsum(scores[f"d{domain}t{task}_auc"] for task in range(2)) / 2
        if stop.update(entry["epoch"], auc):
            break
    return stop.record()


def load_context(raw):
    """Authenticate frozen EXP093 source, cache metadata, and domain scan."""
    from experiments.ple_domain_stop_20261218 import history as h
    from experiments.published_models_20261215.runner import sha
    from experiments.published_models_20261215.data import read_json

    old = read_json(raw / "SOURCE.json")
    args = SimpleNamespace(**{k: Path(old[k]) for k in
                             ("cache_dir", "population_approval", "original_raw")})
    preparation, current = h.prepare_identity(args)
    for key in ("original_commit", "original_source_sha256", "cache_dir", "population_approval",
                "original_raw", "raw_inputs", "preparation_sha256", "approval_sha256", "audit_sha256",
                "files", "sha256"):
        h.require(old[key] == current[key], f"Domain scan provenance mismatch: {key}")
    h.require(sha(args.cache_dir / "PREPARATION.json") == old["preparation_sha256"],
              "Domain preparation changed")
    return args, preparation, old


def load_group(raw, group_key):
    from experiments.ple_domain_stop_20261218 import history as h
    from experiments.published_models_20261215.data import read_json
    args, preparation, source = load_context(raw)
    group = h.read_group(args, group_key, preparation)
    coverage = read_json(raw / "coverage" / Path(*group_key) / "COVERAGE.json")
    for field in ("freeze_sha256", "validation_events_sha256", "population_sha256",
                  "population_file_sha256", "source_file_sha256", "original_directory",
                  "records", "hardware"):
        h.require(coverage[field] == group[field], f"Domain coverage mismatch: {group_key}/{field}")
    h.require(coverage["source_sha256"] == source["sha256"]
              and coverage["config"] == group["context"]["config"], "Domain source/config mismatch")
    return group, coverage


def original_domain_curve(run, d, peaks):
    from experiments.ple_domain_stop_20261218.history import domain_metrics
    curve = []
    for entry in run["curve"]:
        e = entry["epoch"]
        row = dict(epoch=e, training=entry["training"][d],
                   validation=domain_metrics(entry["validation"], d),
                   validation_cost=entry["validation_cost"]["members"][d],
                   segment="prefix", prefix_verified=True)
        if e in peaks:
            row["state_sha256"] = peaks[e]["state_sha256"][d]
        curve.append(row)
    return curve


def run(job, cap: int, output: Path, device):
    """Execute a single cap attempt. The supervisor repeats from initial state as needed."""
    import torch
    from importlib.metadata import version
    from experiments.ple_domain_stop_20261218 import replay as r
    from experiments.published_models_20261215.data import write_json, exp068
    from experiments.published_models_20261215.runner import emit

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    log = output / "events.jsonl"
    r.require(not log.exists(), "Domain output must be a fresh attempt")
    r.require(job["kind"] == "domain" and cap >= job["original_cap"] + 50
              and (cap - job["original_cap"]) % 50 == 0, "Invalid domain attempt cap")
    dataset, arm, model = (job[k] for k in ("dataset", "arm", "model"))
    seed, d = job["seed"], job["physical_domain"]
    group, coverage = load_group(Path(job["domain_raw"]), (dataset, arm, model))
    original = group["runs"][seed]
    record = next(x for x in group["records"] if x["seed"] == seed and x["physical_domain"] == d)
    r.require(record["b"] == record["H"] == job["original_cap"] == 50
              and record["freeze_sha256"] == job["freeze_sha256"]
              and record["seed_sha256"] == job["seed_sha256"], "Domain job lineage mismatch")
    original_curve = original_domain_curve(original, d, group["peaks"][seed])
    decision = inspect(original_curve, d, cap)
    reuse = decision["status"] == "covered"
    r.require(reuse == job["reuse"], "Original longer-curve coverage differs from inventory")
    result = dict(key=job["key"], cap=cap, status="running", kind="domain", role="domain",
                  dataset=dataset, model=model, seed=seed, arm=arm, physical_domain=d,
                  original_cap=job["original_cap"], original_last_epoch=original["last_epoch"],
                  original_selected_epoch=record["b"], original_validation=original_curve[49]["validation"],
                  seed_sha256=record["seed_sha256"], freeze_sha256=record["freeze_sha256"],
                  population_sha256=coverage["population_sha256"],
                  source_sha256=coverage["source_sha256"],
                  original_validation_events_sha256=coverage["validation_events_sha256"],
                  config=original["config"], reuse=reuse, test_access_count=0, saved_weights=0,
                  initial_verified=False, prefix_verified=False, prefix_verified_epochs=0, curve=[])
    started = time.perf_counter()
    emit(log, dict(event="start", key=job["key"], cap=cap, reuse=reuse))
    try:
        if reuse:
            result["curve"] = original_curve[:decision["H"]]
            result["initial_verified"] = True
            result["prefix_verified_epochs"] = decision["H"]
            result["initial_identity"] = dict(member=original["members"][d],
                state_sha256=original["initial_state_sha256"][d],
                batch_order_identity=original["batch_order_identity"][d],
                optimizer=group["fits"][seed]["optimizers"][d])
            for entry in result["curve"]:
                emit(log, dict(event="epoch", **entry))
        else:
            r.require(device.type == "cuda", "Domain replay uses the original CUDA backend")
            config, population = original["config"], group["population"]
            hardware = r.backend(device, group["hardware"]["threads"])
            torch.set_default_dtype(torch.float32)
            hardware["versions"] = {name: version(name) for name in ("numpy", "pandas", "scikit-learn")}
            for field, expected in group["hardware"].items():
                if field != "device":
                    r.exact(f"hardware.{field}", expected, hardware[field])
            result["hardware"] = hardware
            train = r.packed_domain(population, d, "train")
            validation = r.packed_domain(population, d, "validation")
            member = r.build_member(dataset, arm, model, config, population.features[d], train, seed, d, device)
            ordering = dict(route=d, route_seed=member.seed, row_id_sha256=exp068.state_digest(train.rows),
                            initial_generator_sha256=exp068.state_digest(member.generator.get_state()),
                            algorithm="torch.randperm, natural tail", batch_size=config["batch_size"])
            identity = dict(member=r.member_identity(member),
                            state_sha256=r.state_digests([member.model.state_dict()])[0],
                            batch_order_identity=ordering, optimizer=r.optimizer_settings(member),
                            roles={role: population.manifest["physical_domains"][d]["roles"][role]
                                   for role in ("train", "validation")})
            result["initial_identity"] = identity
            for field, expected in (("member", original["members"][d]),
                                    ("state_sha256", original["initial_state_sha256"][d]),
                                    ("batch_order_identity", original["batch_order_identity"][d]),
                                    ("optimizer", group["fits"][seed]["optimizers"][d])):
                r.exact(field, expected, identity[field])
            result["initial_verified"] = True
            emit(log, dict(event="fit_start", **identity))
            stop = DomainStop(cap)
            with torch.autocast(device_type=device.type, enabled=False):
                for e in range(1, cap + 1):
                    r.memory(device, reset=True)
                    training = r.train_epoch(member, train, config, device, "final", e, None)
                    scores, cost = r.score_domain(member, validation, config, device)
                    terminal = stop.update(e, r.domain_auc(scores, d))
                    entry = dict(epoch=e, training=training, validation=scores, validation_cost=cost,
                                 segment="prefix" if e <= len(original_curve) else "extension",
                                 prefix_verified=False)
                    result["curve"].append(entry)
                    if stop.b == e or terminal or e in group["peaks"][seed]:
                        entry["state_sha256"] = r.state_digests([member.model.state_dict()])[0]
                    if e <= len(original_curve):
                        ref = original_curve[e - 1]
                        r.exact("training", {k: ref["training"][k] for k in r.TRAIN_FIELDS},
                                {k: training[k] for k in r.TRAIN_FIELDS}, e)
                        r.exact("validation", ref["validation"], scores, e)
                        if "state_sha256" in ref:
                            r.exact("state_sha256", ref["state_sha256"], entry["state_sha256"], e)
                        entry["prefix_verified"] = True
                        result["prefix_verified_epochs"] = e
                    else:
                        r.require(result["prefix_verified_epochs"] == len(original_curve),
                                  "Extension requires complete verified prefix")
                    emit(log, dict(event="epoch", **entry))
                    if terminal:
                        break
            decision = stop.record()
        r.require(decision["status"] == "covered", "Domain stopping rule unavailable")
        curve = result["curve"]
        b, H, returned = (decision[k] for k in ("b", "H", "r"))
        r.require(b is not None and len(curve) == H, "Incomplete domain curve")
        result.update(status="complete", decision=decision, selected_epoch=b, last_epoch=H,
                      returned_epoch=returned, stop_reason=decision["branch"],
                      validation=curve[b-1]["validation"], returned_validation=curve[returned-1]["validation"],
                      last_validation=curve[-1]["validation"],
                      selected_state_sha256=curve[b-1].get("state_sha256"),
                      returned_state_sha256=curve[returned-1].get("state_sha256"),
                      prefix_selected_epoch=inspect(curve[:50], d, 50)["b"],
                    prefix_verified=result["prefix_verified_epochs"] >= min(H, len(original_curve)),
                    state_hash_coverage="available original synchronous peaks" if reuse else "source peak and terminal",
                    domain_macro_auc=decision["best_auc"],
                    domain_macro_logloss=math.fsum(curve[b-1]["validation"][f"d{d}t{t}_logloss"] for t in range(2))/2)
        emit(log, dict(event="fit_complete", **{k:v for k,v in result.items() if k != "curve"}))
        return result
    except BaseException as exc:
        result.update(status="failed", reason=str(exc), error_type=type(exc).__name__)
        if isinstance(exc, r.PrefixMismatch):
            result["first_mismatch"] = exc.detail
        emit(log, dict(event="failed", reason=str(exc), first_mismatch=result.get("first_mismatch")))
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
        write_json(output / "RESULT.json", result)
        write_json(output / "prefix_parity.json", {k:result.get(k) for k in
            ("initial_verified", "prefix_verified", "prefix_verified_epochs", "initial_identity",
             "first_mismatch", "original_last_epoch", "original_validation_events_sha256", "reuse")})
