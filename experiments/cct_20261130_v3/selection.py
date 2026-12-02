"""Dependency-ready numerical search and formal roster generation."""

from dataclasses import replace
import hashlib
from itertools import product
import math
from pathlib import Path

from experiments.conditional_history_shared_update_20261122.protocol import read, write

from .protocol import (DEV_SEEDS, EXCLUDED_DEFENSIVE_ARMS, FORMAL_SEEDS, M3OE, ROLES, STUDY,
                       RunSpec, digest, execution_id, execution_source, load_plan, resolve_config, validate_config)
from .runner import complete_run
from .state import lock

REFINEMENT = "REFINEMENT_FREEZE.json"
MATCHED = "MATCHED_CONFIG_FREEZE.json"
COMPETITIVE = "COMPETITIVE_CONFIG_FREEZE.json"
FINAL_TRANSFER = "FINAL_TRANSFER_FREEZE.json"
TRANSFER_KEYS = {"K", "M", "beta_h", "rho_ridge", "projection_salt", "lambda_cct",
                 "history_group", "control", "aggregation", "augmented_margin",
                 "alpha_pair", "gamma", "gaussian"}


def _optional(path, default=None):
    return read(path) if path.exists() else default


def selection_identity(protocol, matrix):
    """Record provenance digest of the registered selection parameters in the plan JSONs."""
    scope = protocol["execution_identity"]["selection_hash_scope"]
    protocol_paths = scope["protocol_json_paths"]
    matrix_paths = scope["experiment_matrix_json_paths"]
    if (protocol.get("seeds", {}).get("development") != list(DEV_SEEDS)
            or protocol.get("seeds", {}).get("formal") != list(FORMAL_SEEDS)):
        raise ValueError("Registered development and formal seeds must match the executable protocol")
    protocol_selection = {key: protocol[key] for key in protocol_paths}
    matrix_selection = {key: matrix[key] for key in matrix_paths}
    return digest(dict(protocol=protocol_selection, matrix=matrix_selection))


def _freeze(path, value):
    value = dict(study_id=STUDY, schema="cct-freeze-v1", **value)
    value["freeze_hash"] = digest(value)
    if path.exists() and read(path) != value:
        raise ValueError(f"Attempted to replace the numeric freeze {path.name}")
    write(path, value)
    return value


def _extend_freeze(path, datasets, **authority):
    current = _open_freeze(path)
    if current:
        if any(current.get(key) != value for key, value in authority.items()):
            raise ValueError(f"Cannot change frozen authority for {path.name}")
        for dataset, entries in current["datasets"].items():
            if any(datasets[dataset].get(key) != value for key, value in entries.items()):
                raise ValueError(f"Cannot alter already frozen configurations in {path.name}")
    out = dict(study_id=STUDY, schema="cct-freeze-v1", datasets=datasets, **authority)
    write(path, dict(out, freeze_hash=digest(out)))


def _open_freeze(path):
    if not path.exists():
        return None
    value = read(path)
    body = {k: v for k, v in value.items() if k != "freeze_hash"}
    if value["study_id"] != STUDY or value["freeze_hash"] != digest(body):
        raise ValueError(f"Invalid frozen source/config receipt {path.name}")
    return value


def _record(spec, index, **tags):
    row = spec.record()
    owner = index.setdefault(spec.run_id, dict(directory=spec.directory, spec=row))
    donor = RunSpec(**owner["spec"])
    if donor.source_hash != spec.source_hash or donor.config_hash != spec.config_hash:
        raise ValueError("Run index collision across incompatible scientific identities")
    return dict(spec=row, directory=owner["directory"], physical_spec=owner["spec"], **tags)


def physical_job(job):
    return dict(job, spec=job["physical_spec"], required_spec=job["spec"])


def read_roster(path):
    roster = read(path)
    body = {k: v for k, v in roster.items() if k != "roster_hash"}
    if roster["study_id"] != STUDY or roster["roster_hash"] != digest(body):
        raise ValueError("A roster requires the exact registered digest")
    plan = Path(roster["plan"])
    load_plan(plan)
    if roster.get("source_hash") != execution_source(plan=plan)["source_hash"]:
        raise ValueError("Roster is stale for the current training source")
    through_stage = roster.get("through_stage", 6)
    if type(through_stage) is not int or not 2 <= through_stage <= 6:
        raise ValueError("Roster stage ceiling must be between 2 and 6")
    if any(job["spec"]["stage"] > through_stage for job in roster["jobs"]):
        raise ValueError("Roster stage ceiling omits one or more preserved logical jobs")
    by_slot = {row["spec"]["slot_id"]: row for row in roster["jobs"]}
    if len(by_slot) != len(roster["jobs"]):
        raise ValueError("Duplicate logical slot or unresolved configuration")
    source_hashes = {"cct": roster["source_hash"]}
    for job in roster["jobs"]:
        spec = RunSpec(**job["spec"])
        physical = RunSpec(**job["physical_spec"])
        validate_config(spec.config)
        validate_config(physical.config)
        if (spec.role not in ROLES or physical.role not in ROLES or spec.run_id != physical.run_id
                or job["directory"] != physical.directory
                or not set(spec.readouts).issubset(physical.readouts)):
            raise ValueError("Alias points outside its frozen physical trajectory")
        if (spec.role == "dev" and spec.seed not in DEV_SEEDS
                or spec.role != "dev" and spec.seed not in FORMAL_SEEDS):
            raise ValueError("Roster seed is outside the frozen phase")
        scope = "cct" if spec.config["backbone"] == M3OE else "external"
        if scope not in source_hashes:
            source_hashes[scope] = execution_source(plan=plan, scope=scope)["source_hash"]
        if spec.source_hash != source_hashes[scope] or physical.source_hash != source_hashes[scope]:
            raise ValueError("Roster contains a trajectory from a stale runtime source")
    groups = {}
    for job in roster["jobs"]:
        spec = job["spec"]
        key = spec["dataset"], spec["method_id"], spec["role"], digest(spec["config"])
        groups.setdefault(key, set()).add(spec["seed"])
    for key, seeds in groups.items():
        expected = DEV_SEEDS if key[2] == "dev" else FORMAL_SEEDS
        if key[2] != "check" and seeds != set(expected):
            raise ValueError("Roster is missing a registered seed")
    return roster


def _grids(protocol):
    hpo = protocol["hpo"]
    return dict(alpha_pair=hpo["alpha_grid"], lambda_cct=hpo["lambda_grid"], beta_h=hpo["beta_h_grid"],
                rho_ridge=hpo["ridge_grid"], gamma=protocol["cct"]["nonnegative"]["gamma_grid"])


def _competitive_specs(protocol, matrix):
    expected = ("C05", "C06", "M03", "M04", "M06")
    families = protocol["hpo"].get("competitive_family_ids")
    if not isinstance(families, list) or len(families) != len(set(families)) or set(families) != set(expected):
        raise ValueError("HPO competitive_family_ids must register C05, C06, M03, M04, and M06 once each")
    rows = matrix["competitive"]
    by_method = {row["method_id"]: row for row in rows}
    if len(by_method) != len(rows) or set(by_method) != set(families):
        raise ValueError("Competitive matrix rows must match the registered HPO family IDs exactly")
    out = []
    for method in families:
        row = by_method[method]
        if row.get("family_id") != method:
            raise ValueError(f"{method} competitive family_id must equal its method_id")
        dimensions = row.get("search_dimensions")
        expected_dimension = "gamma" if method == "M06" else "lambda_cct"
        if dimensions != [expected_dimension]:
            raise ValueError(f"{method} competitive HPO must search only {expected_dimension}")
        grid = row.get("grid")
        if not isinstance(grid, dict) or set(grid) != {expected_dimension}:
            raise ValueError(f"{method} competitive row must provide its six-point grid by dimension")
        values = grid[expected_dimension]
        if (not isinstance(values, list) or len(values) != 6
                or len(set(values)) != 6
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                       for value in values)):
            raise ValueError(f"{method} competitive HPO requires six distinct finite nonnegative values")
        if row.get("stage") != 3:
            raise ValueError(f"{method} competitive formal arm must be assigned to stage 3")
        if row.get("alpha_rule") != ("zero" if method == "C06" else "inherit_positive"):
            raise ValueError(f"{method} competitive alpha rule does not match the registered comparison")
        if (row.get("fixed_shape") != "HPO_SELECTION.original_cct_nonzero"
                or row.get("development_seeds") != list(DEV_SEEDS)
                or row.get("max_dev_configs_per_dataset") != 6):
            raise ValueError(f"{method} competitive HPO must use the selected shape and six paired candidates")
        out.append((row, expected_dimension, values))
    return out


def _rank(trials, strength, *, positive=False):
    eligible = [row for row in trials if row.get("mean") is not None and
                (not positive or row["values"][strength] > 0)]
    return sorted(eligible, key=lambda r: (-r["mean"], r["values"][strength],
                                           r["values"].get("beta_h", .99),
                                           -r["values"].get("rho_ridge", .01), r["config_id"]))


def _candidate(values):
    return dict(values=values, config_id=digest(values))


def _trials_advance(protocol, dimensions, configured, *, original=False, grid_overrides=None):
    """Coordinate search over strength and shape dimensions without defensive padding."""
    grids = _grids(protocol)
    grids.update(grid_overrides or {})
    strength, *shapes = dimensions
    default = dict(beta_h=.99, rho_ridge=.01)
    state = {name: default[name] for name in shapes}
    trials = []

    def wave(settings):
        waiting = {}
        for values in settings:
            item = _candidate(values)
            key = item["config_id"]
            if key in {row["config_id"] for row in trials}:
                continue
            if key not in configured:
                waiting[key] = item
            else:
                trials.append(configured[key])
        return list(waiting.values())

    waiting = wave([dict(state, **{strength: value}) for value in grids[strength]])
    if waiting:
        return waiting, None
    positive = _rank(trials, strength, positive=True)
    if not positive:
        if original:
            raise ValueError("No eligible complete positive-strength trial exists")
        eligible = _rank(trials, strength)
        if not eligible:
            raise ValueError("No eligible complete trial exists for this scientific family")
        return [], dict(any=eligible[0], positive=None, trials=trials)
    intensity = positive[0]["values"][strength]
    for shape in shapes:
        waiting = wave([dict(state, **{strength: intensity, shape: value}) for value in grids[shape]
                        if value != state[shape]])
        if waiting:
            return waiting, None
        state = {key: _rank(trials, strength, positive=True)[0]["values"][key] for key in shapes}
    if shapes and original:
        used = set()
        best_shape = []
        for row in _rank(trials, strength, positive=True):
            shape = tuple(row["values"][key] for key in shapes)
            if shape not in used:
                used.add(shape)
                best_shape.append(dict(zip(shapes, shape)))
            if len(best_shape) == 2:
                break
        intensity = _rank(trials, strength, positive=True)[0]["values"][strength]
        nonzero = [value for value in grids[strength] if value > 0]
        index = nonzero.index(intensity)
        nearby = [nonzero[j] for j in (index - 1, index + 1) if 0 <= j < len(nonzero)]
        waiting = wave([dict(shape, **{strength: value}) for shape, value in product(best_shape, nearby)])
        if waiting:
            return waiting, None
    return [], dict(any=_rank(trials, strength)[0], positive=_rank(trials, strength, positive=True)[0],
                    trials=trials)


def _trial_results(artifacts, jobs):
    groups = {}
    latest = _optional(artifacts / "supervision" / "LATEST.json", {"results": {}})["results"]
    for job in jobs:
        spec = job["spec"]
        candidate = job["candidate"]
        key = (spec["dataset"], job["family"], candidate["config_id"])
        rows = groups.setdefault(key, dict(candidate, seeds={}, config=spec["config"]))
        result = complete_run(artifacts, physical_job(job))
        if result is None:
            outcome = latest.get(spec["run_id"], {})
            if outcome.get("status") == "FAILED_TECHNICAL":
                if "FloatingPointError" in outcome.get("error", ""):
                    rows["seeds"][str(spec["seed"])] = dict(status="NUMERICAL_FAILURE",
                                                              run_id=spec["run_id"], error=outcome["error"])
            continue
        readout = "online" if spec["method_id"] in ("B01", "B02") else "fixed_ema"
        rows["seeds"][str(spec["seed"])] = dict(status="COMPLETE_VALIDATION", run_id=spec["run_id"],
                                                chosen=result["selected"][readout],
                                                selection=result["selected"])
    complete = {}
    for (dataset, family, key), candidate in groups.items():
        if set(candidate["seeds"]) == {str(seed) for seed in DEV_SEEDS}:
            rows = list(candidate["seeds"].values())
            candidate["mean"] = (sum(row["chosen"]["macro_auc"] for row in rows) / len(DEV_SEEDS)
                                 if all("chosen" in row for row in rows) else None)
            complete.setdefault(dataset, {}).setdefault(family, {})[key] = candidate
    return complete, list(groups.values())


def _baseline_config(artifacts, method, dataset):
    from .baselines import baseline_config

    return baseline_config(method, dataset)


def _stages_completed(artifacts, formal):
    done = {}
    for job in formal:
        spec = job["spec"]
        if complete_run(artifacts, physical_job(job)) is not None:
            done.setdefault((spec["dataset"], spec["method_id"], spec["role"]), set()).add(spec["seed"])
    return {key for key, seeds in done.items() if seeds == set(FORMAL_SEEDS)}


def _ready_for_stage(dataset, stage, core, done, competitive=()):
    previous = [arm for arm in (*core.values(), *competitive)
                if arm["id"] not in EXCLUDED_DEFENSIVE_ARMS and 2 <= arm["stage"] < stage]
    return all((dataset, arm["id"], arm["role"]) in done for arm in previous)


def _original(protocol, dataset, results):
    trials = results.get(dataset, {}).get("alpha", {})
    alpha_phase = [_candidate({"alpha_pair": value}) for value in _grids(protocol)["alpha_pair"]]
    waiting = [item for item in alpha_phase if item["config_id"] not in trials]
    if waiting:
        return "alpha", waiting, None
    positive_alpha = _rank(list(trials.values()), "alpha_pair", positive=True)[0]
    alpha_any = _rank(list(trials.values()), "alpha_pair")[0]
    waiting, result = _trials_advance(protocol, ("lambda_cct", "beta_h", "rho_ridge"),
                                      results.get(dataset, {}).get("original", {}), original=True)
    if result is None:
        return "original", [dict(item, alpha_pair=positive_alpha["values"]["alpha_pair"]) for item in waiting], None
    return None, [], dict(alpha_any=alpha_any, alpha_positive=positive_alpha,
                          original_cct_any=result["any"], original_cct_nonzero=result["positive"],
                          alpha_trials=list(trials.values()), original_trials=result["trials"])


def _ready_gate(artifacts, gate, dataset):
    receipt = _optional(artifacts / "CONDITIONAL_GATES.json", {}).get("gates", {})
    return receipt.get(gate, {}).get(dataset, receipt.get(gate, {}).get("both", {})).get("status")


def _frozen_config(freeze, dataset, method):
    return freeze.get("datasets", {}).get(dataset, {}).get(method, None) if freeze else None


def _formal_config(artifacts, protocol, arm, dataset, original, competitive, refined, transfer=None):
    selector = arm["config_selector"]
    values, baseline = {}, None
    if selector in ("matched_pair", "cct_selected_nonzero"):
        if dataset not in original:
            return None
        record = original[dataset]["original_cct_nonzero"]
        values = dict(record["values"], alpha_pair=original[dataset]["alpha_positive"]["values"]["alpha_pair"])
        if selector == "matched_pair":
            values["lambda_cct"] = 0.0
    elif selector == "competitive_selected":
        record = _frozen_config(competitive, dataset, arm["id"])
        if record is None:
            return None
        return record["config"]
    elif selector == "published":
        baseline = _baseline_config(artifacts, arm["id"], dataset)
        if baseline is None:
            return None
    elif selector in ("final_clean", "final_gaussian", "final_method"):
        freeze = transfer if arm["role"] == "cross_backbone" else refined
        values = _frozen_config(freeze, dataset, selector)
        if values is None:
            return None
        if arm["backbone"] != M3OE:
            baseline = _baseline_config(artifacts, "B01" if arm["backbone"] == "HyperGate" else "MMoE", dataset)
            if baseline is None:
                return None
        if selector == "final_method" and arm["settings"]["treatment"] != "FINAL":
            values = {k: v for k, v in values.items() if k in ("alpha_pair", "M", "aggregation", "augmented_margin")}
            if not arm["settings"]["gaussian"]:
                values["augmented_margin"] = False
    return resolve_config(protocol, arm, dataset, values, baseline=baseline)


def _refinement_trials(artifacts, protocol, conditional, original, trials, add):
    if _ready_gate(artifacts, "REFINEMENT", "both") != "TRIGGERED":
        return
    budget = _optional(artifacts / "REFINEMENT_BUDGET.json")
    if budget is None:
        return
    structures = budget["structures"]
    if budget["study_id"] != STUDY or not 1 <= len(structures) <= 8:
        raise ValueError("Refinement budget requires one to eight registered structures")
    if len({row["id"] for row in structures}) != len(structures):
        raise ValueError("Refinement structure identifiers must be unique")
    for dataset, reference in original.items():
        inherited = dict(reference["original_cct_nonzero"]["values"],
                         alpha_pair=reference["alpha_positive"]["values"]["alpha_pair"])
        for row in structures:
            gaussian = row["gaussian"]
            if type(gaussian) is not bool:
                raise ValueError("Refinement view must be frozen as a boolean")
            arm = conditional["F01" if gaussian else "F00"]
            family = f"refinement:{row['id']}"
            base = dict(inherited, **row["settings"])
            nonnegative = base.get("control") == "NONNEG_PAIR"
            if nonnegative:
                base["lambda_cct"], base["gamma"] = 0.0, base.get("gamma", 1.0)
            strength = "gamma" if nonnegative else "lambda_cct"
            values = [{strength: value} for value in _grids(protocol)[strength]] if row["strength_scan"] else [{}]
            for settings in values:
                candidate = _candidate(settings)
                known = trials.get(dataset, {}).get(family, {})
                if candidate["config_id"] not in known:
                    add(arm, dataset, resolve_config(protocol, arm, dataset, dict(base, **settings)),
                        family=family, candidate=candidate, refinement_id=row["id"])


def _freeze_refinement(artifacts, datasets, results, source_hash, selection_hash):
    request = _optional(artifacts / "REFINEMENT_SELECTION.json")
    if request is None:
        return
    if request["study_id"] != STUDY:
        raise ValueError("Refinement selection does not belong to the current study")
    if type(request["final_gaussian"]) is not bool:
        raise ValueError("The final Gaussian choice must be a boolean")
    budget = read(artifacts / "REFINEMENT_BUDGET.json")
    ids = {row["id"] for row in budget["structures"]}
    structure = request["structure_id"]
    if structure not in ids or set(request["configs"]) != set(datasets):
        raise ValueError("Refinement must select one registered structure for both datasets")
    final = {}
    selected_trials = {}
    for dataset, candidate in request["configs"].items():
        trial = results[dataset][f"refinement:{structure}"][candidate]
        if trial["mean"] is None:
            raise ValueError("Refinement selection requires both complete Validation seeds")
        values = {key: value for key, value in trial["config"].items() if key in TRANSFER_KEYS}
        final[dataset] = dict(final_clean=dict(values, gaussian=False, augmented_margin=False),
                              final_gaussian=dict(values, gaussian=True),
                              final_method=dict(values, gaussian=request["final_gaussian"],
                                                augmented_margin=bool(request["final_gaussian"] and
                                                                      values.get("augmented_margin"))))
        selected_trials[dataset] = trial
    _freeze(artifacts / REFINEMENT, dict(datasets=final, source_hash=source_hash,
                                         selection_hash=selection_hash,
                                         structure_id=structure, selected_trials=selected_trials,
                                         budget_hash=digest(budget)))


def _current_rows(artifacts, plan, phase):
    roster = _optional(artifacts / f"{phase}_ROSTER.json", {"jobs": []})
    prior = roster["jobs"]
    hashes = {}
    rows = []
    for job in prior:
        scope = "cct" if job["spec"]["config"]["backbone"] == M3OE else "external"
        if scope not in hashes:
            hashes[scope] = execution_source(artifacts, plan, scope=scope)["source_hash"]
        if hashes[scope] == job["spec"]["source_hash"]:
            rows.append(job)
    return rows


def _freeze_transfer(artifacts, plan, protocol, formal, selection_hash):
    gate = _optional(artifacts / "CONDITIONAL_GATES.json", {}).get("gates", {})
    decision = gate.get("CROSS_BACKBONE", {}).get("both", {})
    if decision.get("status") != "TRIGGERED":
        return None
    method = decision["final_method"]
    role = decision.get("final_role", decision.get("role"))
    candidates = [job for job in formal if job["spec"]["method_id"] == method
                  and (role is None or job["spec"]["role"] == role)
                  and job["spec"]["config"]["backbone"] == M3OE]
    if len({job["spec"]["role"] for job in candidates}) > 1:
        raise ValueError("Cross-backbone freeze requires final_role when a method has multiple formal roles")
    final, donors = {}, {}
    for dataset in protocol["datasets"]:
        jobs = [job for job in candidates if job["spec"]["dataset"] == dataset]
        if {job["spec"]["seed"] for job in jobs} != set(FORMAL_SEEDS) or len(jobs) != len(FORMAL_SEEDS):
            return None
        config = jobs[0]["spec"]["config"]
        if any(job["spec"]["config"] != config for job in jobs) or "legacy_role" in config or method == "C07":
            raise ValueError("Cross-backbone final source lacks a transferable frozen configuration")
        records = []
        for job in jobs:
            result = complete_run(artifacts, physical_job(job))
            if result is None:
                return None
            records.append(dict(slot_id=job["spec"]["slot_id"], run_id=job["spec"]["run_id"],
                                execution_id=execution_id(job), curves_hash=result["curves_hash"],
                                selected_hash=digest(result["selected"])))
        final[dataset] = {"final_method": {key: value for key, value in config.items() if key in TRANSFER_KEYS}}
        donors[dataset] = records
    if len({entry["final_method"]["gaussian"] for entry in final.values()}) != 1:
        raise ValueError("Cross-backbone transfer requires a common final Gaussian decision")
    return _freeze(artifacts / FINAL_TRANSFER, dict(
        datasets=final, source_hash=execution_source(artifacts, plan)["source_hash"],
        selection_hash=selection_hash, final_method=method,
        final_role=candidates[0]["spec"]["role"], donors=donors))


def _compute(artifacts, plan, mode, *, update_freezes, through_stage=6):
    protocol, matrix, _, _ = load_plan(plan)
    selection_hash = selection_identity(protocol, matrix)
    core_hash = execution_source(artifacts, plan)["source_hash"]
    for name in ("HPO_SELECTION.json", MATCHED, COMPETITIVE, REFINEMENT, FINAL_TRANSFER):
        frozen = _open_freeze(artifacts / name)
        if frozen is not None and frozen.get("source_hash") != core_hash:
            raise ValueError(f"Stale numeric freeze {name}; its training source identity changed")
    audit = read(artifacts / "DATA_AUDIT.json")
    if audit["status"] != "TRAIN_VALIDATION_VERIFIED" or audit["study_id"] != STUDY:
        raise ValueError("Roster requires the Train/Validation audit")
    params = read(artifacts / "PARAMETER_MANIFEST.json")["datasets"]
    run_index = _optional(artifacts / "RUN_INDEX.json", {})
    prev_dev = _current_rows(artifacts, plan, "DEV")
    prev_formal = _current_rows(artifacts, plan, "FORMAL")
    previous = prev_dev if mode == "dev" else prev_formal
    trials, all_trials = _trial_results(artifacts, prev_dev)
    done = _stages_completed(artifacts, prev_formal)
    core = {arm["id"]: arm for arm in matrix["core"] if arm["id"] not in EXCLUDED_DEFENSIVE_ARMS}
    active_competitive = _competitive_specs(protocol, matrix)
    competitive_arms = [dict(core[row["method_id"]], role=row["role"], stage=row["stage"],
                             config_selector="competitive_selected")
                       for row, _, _ in active_competitive if row["method_id"] in core]
    original_file = _open_freeze(artifacts / "HPO_SELECTION.json")
    original = original_file["datasets"] if original_file else {}
    competitive = _open_freeze(artifacts / COMPETITIVE)
    refined = _open_freeze(artifacts / REFINEMENT)
    transfer = _freeze_transfer(artifacts, plan, protocol, prev_formal, selection_hash)
    external_hash = None
    jobs = {row["spec"]["slot_id"]: row for row in previous}
    pending = []
    new_original = dict(original)
    new_competitive = {name: dict(rows) for name, rows in (competitive or {}).get("datasets", {}).items()}

    def add(arm, dataset, config, **tags):
        nonlocal external_hash
        external = config["backbone"] != M3OE
        backbone = config["backbone"]
        if backbone not in params[dataset]:
            return False
        if external and external_hash is None:
            external_hash = execution_source(artifacts, plan, scope="external")["source_hash"]
        source_hash = external_hash if external else core_hash
        seeds = DEV_SEEDS if mode == "dev" else FORMAL_SEEDS
        run_arm = dict(arm, stage=3) if mode == "dev" and str(tags.get("family", "")).startswith("competitive:") else arm
        for seed in seeds:
            candidate = tags.get("candidate")
            spec = RunSpec.make(
                run_arm, "dev" if mode == "dev" else arm["role"], dataset, seed, config,
                source_hash, audit["datasets"][dataset], params[dataset][backbone]["manifest_hash"],
                logical_family=tags.get("family") if candidate else None,
                candidate_id=candidate.get("config_id") if candidate else None)
            if spec.stage > through_stage:
                continue
            if "refinement_id" in tags:
                spec = replace(spec, slot_id=digest([spec.slot_id, tags["refinement_id"]]))
            job = _record(spec, run_index, **tags)
            jobs[spec.slot_id] = job
        return True

    for dataset in protocol["datasets"]:
        if dataset not in original:
            family, waiting, choice = _original(protocol, dataset, trials)
            if choice is not None:
                new_original[dataset] = choice
            elif mode == "dev":
                for item in waiting:
                    arm = core["C02" if family == "alpha" else "C05"]
                    settings = dict(item["values"])
                    if family == "original":
                        settings["alpha_pair"] = item["alpha_pair"]
                    add(arm, dataset, resolve_config(protocol, arm, dataset, settings), family=family,
                        candidate=item)
        if mode == "dev" and through_stage >= 3 and dataset in original and _ready_for_stage(
                dataset, 3, core, done, competitive_arms):
            for item, strength_dim, strength_grid in active_competitive:
                method = item["method_id"]
                if method in new_competitive.get(dataset, {}) or method not in core:
                    continue
                arm = core[method]
                family = f"competitive:{method}"
                current = trials.get(dataset, {}).get(family, {})
                # Each family scans its registered strength grid while inheriting the matched CCT shape.
                waiting, choice = _trials_advance(protocol, (strength_dim,), current, original=False,
                                                   grid_overrides={strength_dim: strength_grid})
                alpha = original[dataset]["alpha_positive"]["values"]["alpha_pair"]
                inherited = {k: original[dataset]["original_cct_nonzero"]["values"][k] for k in ("beta_h", "rho_ridge")}
                for candidate in waiting:
                    alpha_value = 0.0 if item["alpha_rule"] == "zero" else alpha
                    settings = dict(inherited, alpha_pair=alpha_value, **candidate["values"])
                    add(dict(arm, stage=item["stage"]), dataset,
                        resolve_config(protocol, arm, dataset, settings), family=family,
                        candidate=candidate)
                if choice is not None:
                    new_competitive.setdefault(dataset, {})[method] = dict(
                        choice, config=choice["any"]["config"], selection_readout="fixed_ema")
        if mode != "formal":
            continue
        all_arms = [
            *core.values(),
            *(arm for arm in matrix["conditional"] if arm["id"] not in EXCLUDED_DEFENSIVE_ARMS),
            *competitive_arms,
        ]
        for arm in all_arms:
            if arm["stage"] > through_stage:
                continue
            method = arm["id"]
            info = dict(method_id=method, role=arm["role"], dataset=dataset,
                        stage=arm["stage"], seeds=list(FORMAL_SEEDS))
            gate = arm.get("trigger_gate")
            gate_status = _ready_gate(artifacts, gate, dataset) if gate else None
            if gate == "CROSS_GAUSSIAN_ANCHOR" and transfer is not None:
                gate_status = ("TRIGGERED" if transfer["datasets"][dataset]["final_method"]["gaussian"]
                               else "NOT_TRIGGERED")
            if gate and gate_status != "TRIGGERED":
                pending.append(dict(info, status=gate_status or "WAITING_GATE", dependency=gate))
                continue
            if dataset not in original or not _ready_for_stage(dataset, arm["stage"], core, done,
                                                                competitive_arms):
                pending.append(dict(info, status="WAITING_DEPENDENCY", dependency="stage_or_HPO"))
                continue
            config = _formal_config(artifacts, protocol, arm, dataset, original, competitive, refined, transfer)
            if config is None or not add(arm, dataset, config):
                pending.append(dict(info, status="WAITING_CONFIG"))

    if mode == "dev" and through_stage >= 5 and original:
        conditional = {arm["id"]: arm for arm in matrix["conditional"] if arm["id"] not in EXCLUDED_DEFENSIVE_ARMS}
        _refinement_trials(artifacts, protocol, conditional, original, trials, add)
    if update_freezes:
        write(artifacts / "DEV_RESULTS.json", dict(study_id=STUDY, candidates=all_trials))
        if through_stage >= 5:
            _freeze_refinement(artifacts, protocol["datasets"], trials, core_hash, selection_hash)
        if new_original != original or _open_freeze(artifacts / MATCHED) is None:
            _extend_freeze(artifacts / "HPO_SELECTION.json", new_original, source_hash=core_hash,
                           selection_hash=selection_hash,
                           selection_readout="fixed_ema")
            matched = {dataset: {arm["id"]: _formal_config(artifacts, protocol, arm, dataset,
                                                          new_original, None, None)
                                 for arm in core.values() if arm["backbone"] == M3OE}
                       for dataset in new_original}
            _extend_freeze(artifacts / MATCHED, matched, source_hash=core_hash,
                           selection_hash=selection_hash,
                           selection_readout="fixed_ema")
        if new_competitive != (competitive or {}).get("datasets", {}):
            _extend_freeze(artifacts / COMPETITIVE, new_competitive, source_hash=core_hash,
                           selection_hash=selection_hash,
                           selection_readout="fixed_ema")
    write(artifacts / "RUN_INDEX.json", run_index)
    return list(jobs.values()), pending


def roster(plan, mode, output, *, through_stage=6):
    output = Path(output).resolve()
    artifacts = output.parent
    if mode not in ("dev", "formal"):
        raise ValueError("Unknown roster mode")
    with lock(artifacts / "ROSTER.lock"):
        protocol, matrix, _, _ = load_plan(plan)
        current_selection_hash = selection_identity(protocol, matrix)
        current_source_hash = execution_source(artifacts, plan)["source_hash"]
        prior_roster = _optional(output, {})
        jobs, pending = _compute(artifacts, plan, mode, update_freezes=False,
                                 through_stage=through_stage)
        if prior_roster.get("source_hash") == current_source_hash:
            pending.extend(item for item in prior_roster.get("pending", [])
                           if item.get("stage", 0) > through_stage)
        highest_stage = max([through_stage, *(job["spec"]["stage"] for job in jobs),
                             *(item.get("stage", 0) for item in pending)])
        value = dict(study_id=STUDY, schema="cct-roster-v1", plan=str(Path(plan).resolve()),
                     mode=mode, through_stage=highest_stage, requested_through_stage=through_stage,
                     selection_hash=current_selection_hash,
                     source_hash=current_source_hash,
                     jobs=jobs, pending=pending, test_status="SEALED")
        write(output, dict(value, roster_hash=digest(value)))
        return read_roster(output)


def select_hparams(artifacts, plan, *, through_stage=6):
    artifacts = Path(artifacts)
    with lock(artifacts / "ROSTER.lock"):
        return _compute(artifacts, plan, "dev", update_freezes=True, through_stage=through_stage)


def hpo_readiness(artifacts, plan, through_stage):
    protocol, matrix, _, _ = load_plan(plan)
    core_hash = execution_source(artifacts, plan)["source_hash"]
    selection_hash = selection_identity(protocol, matrix)
    freezes = {name: _open_freeze(Path(artifacts) / name)
               for name in ("HPO_SELECTION.json", MATCHED, COMPETITIVE, REFINEMENT)}
    for name, frozen in freezes.items():
        if frozen is not None and frozen.get("source_hash") != core_hash:
            raise ValueError(f"Stale numeric freeze {name}; its training source identity changed")
    missing = []
    original = freezes["HPO_SELECTION.json"]
    matched = freezes[MATCHED]
    competitive = freezes[COMPETITIVE]
    required_matched = [arm["id"] for arm in matrix["core"]
                        if arm["id"] not in EXCLUDED_DEFENSIVE_ARMS
                        and arm["backbone"] == M3OE and arm["role"] == "matched"]
    competitive_ids = protocol["hpo"]["competitive_family_ids"]
    for dataset in protocol["datasets"]:
        selected = (original or {}).get("datasets", {}).get(dataset, {})
        if not selected.get("alpha_positive", {}).get("values") or not selected.get(
                "original_cct_nonzero", {}).get("values"):
            missing.append(f"{dataset}:original_hpo")
            continue
        matched_rows = (matched or {}).get("datasets", {}).get(dataset, {})
        absent = [method for method in required_matched if not matched_rows.get(method)]
        if absent:
            missing.append(f"{dataset}:matched={','.join(absent)}")
        c05 = matched_rows.get("C05")
        if c05 is None or c05.get("alpha_pair", 0) <= 0 or c05.get("lambda_cct", 0) <= 0:
            missing.append(f"{dataset}:C05_matched_nonzero")
        if through_stage >= 3:
            rows = (competitive or {}).get("datasets", {}).get(dataset, {})
            absent = [method for method in competitive_ids if not rows.get(method, {}).get("config")]
            if absent:
                missing.append(f"{dataset}:competitive={','.join(absent)}")
    if (through_stage >= 5 and _ready_gate(artifacts, "REFINEMENT", "both") == "TRIGGERED"
            and freezes[REFINEMENT] is None):
        missing.append("refinement_selection")
    return dict(status="READY" if not missing else "WAITING_SELECTION", ready=not missing,
                missing=missing, source_hash=core_hash, selection_hash=selection_hash)
