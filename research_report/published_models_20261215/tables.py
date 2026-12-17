"""Make audit CSVs or export selected Test endpoints from frozen EXP088 and EXP068 receipts."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
EXP068_COMMIT = "c8675ae2923c15b6965884b140b5b646690cd95e"
EXP068_BLOB = "a3d7aa3e2035f0b7ff55406e260fc59c880ba254"
EXP068_CSV_URL = (
    f"https://github.com/Caelestis1903/My-Research-Project/blob/{EXP068_COMMIT}/"
    "research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv"
)
PUBLISHED_SOURCE = "published_models_20261215"
POPULATION_PATH = HERE.parents[1] / (
    "experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/"
    "gradient_aug_20261031_v2/vendor_ga31/resolved_protocol.json"
)
PROTOCOL = {"population": "FULLTRAIN_NATURAL80_10_10", "selection": "AUC_SELECTED_V1"}
IDENTITY_FIELDS = (
    "raw_sha256", "array_hashes", "split_row_fingerprints", "split_row_id_hashes",
    "encoder_hash", "scaler_hash", "train_domain_counts", "split_rows",
)
SEEDS = tuple(range(2022, 2027))
ROLES = ("validation", "test")
MODELS = ("MGOE", "MMFI", "MPT-Rec", "STEM")
EXTRA_ROUTING = {"HiNet": "mdmt", "SDSP": "mdr", "AREAD": "mdr"}
DATASETS = ("movielens", "kuairand")
T95 = {4: 3.182446305284263, 5: 2.776445105197799}
REFERENCES = {
    ("A0", "online"): "M3oE",
    ("HYPERGATE", "online"): "HyperGate",
    ("AUTOIFS", "online"): "AutoIFS",
}
HISTORICAL = (
    ("A0", "online"), ("A0", "fixed_ema"), ("HYPERGATE", "online"), ("AUTOIFS", "online"),
    ("GAUSSIAN_A1", "fixed_ema"),
    *((arm, estimator) for arm in ("C_MIX", "P01", "C_MIX_P01_SERIAL_V1")
      for estimator in ("online", "fixed_ema")),
)
MGOE_VARIANTS = tuple(key for key in HISTORICAL if key not in REFERENCES)
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
REGIONS = {"macro": CELLS, **{cell: (cell,) for cell in CELLS}}
REGIONS.update({f"domain{d}_macro": CELLS[2*d:2*d+2] for d in range(3)})
REGIONS.update({f"task{t}_macro": CELLS[t::2] for t in range(2)})
METRICS = ("auc", "logloss")
SUPPORT = tuple(f"{cell}_{field}" for cell in CELLS for field in ("count", "positive", "negative"))
ENDPOINT_IDS = ("trajectory_id", "selection_id", "endpoint_id", "independent_run_id")
FIT_COST = (
    "seconds", "build_seconds", "train_seconds", "train_accelerator_seconds",
    "refresh_seconds", "refresh_accelerator_seconds", "validation_seconds",
    "validation_accelerator_seconds", "graph_coverage_accelerator_seconds", "accelerator_seconds",
    "optimizer_calls", "train_examples", "train_labels", "accelerator_peak_allocated_bytes",
    "accelerator_peak_reserved_bytes", "host_peak_rss_bytes",
)
COST_TIMES = ("seconds", "accelerator_seconds")
SDSP_PHASES = ("warmup", "search")
SDSP_COUNTS = ("rows", "labels", "optimizer_calls")
AREAD_STAGES = (
    "train_item_identity", "augmentation_construction", "warmup", "mask_refresh",
    "candidate_adaptation", "candidate_scoring",
)
AREAD_COUNTS = (
    "natural_rows", "natural_labels", "counterfactual_rows", "counterfactual_labels",
    "optimizer_calls", "forwards",
)
AREAD_UPDATES = ("natural_optimizer_calls", "native_optimizer_calls", "optimizer_calls_including_native")
ATTEMPT_RECEIPTS = (
    "events.jsonl", "SOURCE.json", "POPULATION.json", "LR_SEARCH.json", "SELECTION_FROZEN.json",
    "TEST_AUTHORIZED.json", "RECOVERY.json", "RECOVERY_SOURCE.json",
)
COST_ID = ("model", "dataset", "seed", "routing", "command", "result_path", "events_path", "lr_search_receipt")
GROUP_ID = ("source", "model", "arm", "estimator", "dataset", "role")
PAIR_ID = (*GROUP_ID, "reference_model", "reference_arm", "reference_estimator", "region", "metric")
TEST_REGIONS = ("macro", *CELLS)
PUBLISHED_RECEIPTS = (
    "result_path", "configuration_path", "selection_receipt", "authorization_receipt",
    "population_receipt", "source_receipt", "events_path",
)
ORIGINAL_2026_KEY = ("MGOE", "kuairand", 2026)
ORIGINAL_2026_CONFIGURATION = "CONFIGURATION_FROZEN_2026_ORIGINAL.json"
ORIGINAL_2026_ATTEMPT = Path("seed_2026_attempts/run_y6f0mg_g")
ORIGINAL_2026_SHA256 = {
    "CONFIGURATION_FROZEN.json": "9c958ec11d73189b11a7aec9f33adf7c619f001ed71a19e17e3c814e2e89ab90",
    "seed_2026.json": "54285efc13c6be79450a139aea090dd327bbadd2d2520b570fdf4e03dbec7b93",
    ORIGINAL_2026_ATTEMPT / "SOURCE.json": "b273204333c33f48b309b88ec14bccada26f40b94840da7b7fcb90b308a58cda",
    ORIGINAL_2026_ATTEMPT / "POPULATION.json": "2c4d81d32b409455d8f87ad0660a007dffdbbc91c52811e4977064d58f2ecaf7",
    ORIGINAL_2026_ATTEMPT / "SELECTION_FROZEN.json": "ee66e415cb2292be148dd0124e300403d262e8e0d1ca96a904418e4a883338e1",
    ORIGINAL_2026_ATTEMPT / "TEST_AUTHORIZED.json": "14fea292d97547b2b7714e75e32a74c071f35c2d321654f51317eb0d396a4757",
    ORIGINAL_2026_ATTEMPT / "events.jsonl": "9c1eaf8b8f1b1aeb0f0d146266a576bbe4e1ad939dfca5c0a481e3ecd8ed3828",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def measures(row, context):
    result = {}
    for key in SUPPORT:
        value = float(row[key])
        require(value.is_integer() and value > 0, f"{context}: invalid support {key}")
        result[key] = int(value)
    for cell in CELLS:
        require(result[f"{cell}_count"] == result[f"{cell}_positive"] + result[f"{cell}_negative"],
                f"{context}: inconsistent counts at {cell}")
        result[f"{cell}_positive_rate"] = result[f"{cell}_positive"] / result[f"{cell}_count"]
        for metric in METRICS:
            value = float(row[f"{cell}_{metric}"])
            require(math.isfinite(value) and value >= 0 and (metric != "auc" or value <= 1),
                    f"{context}: invalid {cell} {metric}")
            result[f"{cell}_{metric}"] = value
    for region, cells in REGIONS.items():
        if region in CELLS:
            continue
        for metric in METRICS:
            key = f"{region}_{metric}"
            value = math.fsum(result[f"{cell}_{metric}"] for cell in cells) / len(cells)
            require(math.isclose(float(row[key]), value, abs_tol=1e-14, rel_tol=0),
                    f"{context}: inconsistent {key}")
            result[key] = float(row[key])
    return result


def check_support(populations, dataset, role, measures, context):
    values = tuple(measures[key] for key in SUPPORT)
    frozen = populations.setdefault((dataset, role), values)
    require(values == frozen, f"{context}: {role} six-cell population differs")


def historical_model(arm, estimator):
    return "CP" if arm == "C_MIX_P01_SERIAL_V1" else REFERENCES.get((arm, estimator), arm)


def read_historical(path, populations):
    content = path.read_bytes()
    header = f"blob {len(content)}\0".encode()
    require(hashlib.sha1(header + content).hexdigest() == EXP068_BLOB,
            f"{path}: does not match EXP068 Git blob {EXP068_BLOB}")
    indexed = {}
    for number, row in enumerate(csv.DictReader(io.StringIO(content.decode())), 2):
        if row["checkpoint"] != "selected":
            continue
        dataset, arm, estimator, role = (row[key] for key in ("dataset", "arm", "estimator", "split"))
        seed = int(row["seed"])
        context = f"{path}:{number} EXP068/{arm}/{estimator}/{dataset}/{seed}/{role}"
        key = (dataset, arm, estimator, seed, role)
        require(key not in indexed, f"{context}: duplicate historical endpoint")
        require(row["data_protocol"] == PROTOCOL["population"] and row["protocol_id"] == PROTOCOL["selection"],
                f"{context}: historical protocol mismatch")
        values = measures(row, context)
        check_support(populations, dataset, role, values, context)
        indexed[key] = dict(
            source="EXP068", model=historical_model(arm, estimator), arm=arm,
            estimator=estimator, dataset=dataset, role=role, seed=seed,
            method=row["method"], model_role=row["role"], stage=row["stage"],
            selected_epoch=int(row["epoch"]), configuration=row["configuration"],
            configuration_sha256=row["config_hash"], source_sha256=row["source_hash"],
            state_sha256=row["model_hash"], historical_source_commit=EXP068_COMMIT,
            historical_endpoint_blob=EXP068_BLOB, historical_csv_line=number,
            historical_source_result=row["source_path"], historical_source_result_sha256=row["source_sha256"],
            reused=row["reused"], **{key: row[key] for key in ENDPOINT_IDS}, **values,
        )
    expected = {(ds, arm, estimator, seed, role) for ds in DATASETS
                for arm, estimator in HISTORICAL for seed in SEEDS for role in ROLES}
    require(indexed.keys() == expected,
            f"{path}: EXP068 missing {sorted(expected - indexed.keys())}, "
            f"unexpected {sorted(indexed.keys() - expected)}")
    for dataset, arm, estimator, seed, role in sorted(expected):
        if role == "test":
            validation = indexed[dataset, arm, estimator, seed, "validation"]
            test = indexed[dataset, arm, estimator, seed, role]
            shared = ("trajectory_id", "selection_id", "independent_run_id", "state_sha256",
                      "selected_epoch", "configuration_sha256", "source_sha256")
            require(all(test[key] == validation[key] for key in shared),
                    f"{path}: different selected states in {dataset}/{arm}/{estimator}/{seed}")
    return list(indexed.values())


def read_matrix(path, model, dataset, identity):
    frozen = read_json(path)
    require(frozen["status"] == "FROZEN" and frozen["selection_seed"] == SEEDS[0]
            and frozen["validation_only_selection"] is True and frozen["test_opened"] is False,
            f"{path}: invalid configuration freeze")
    require((frozen["model"], frozen["dataset"], frozen["protocol"], frozen["data_identity"])
            == (model, dataset, PROTOCOL, identity), f"{path}: wrong frozen configuration identity")
    if model in EXTRA_ROUTING:
        require(frozen["routing"] == EXTRA_ROUTING[model], f"{path}: wrong {model} routing")
    candidates = frozen["candidate_selection"]
    rates = frozen["config"]["learning_rates"]
    require(len(rates) == 2 and len(set(rates)) == 2 and [row["lr"] for row in candidates] == rates,
            f"{path}: invalid candidate matrix")
    winner = max(candidates, key=lambda row: row["validation"]["macro_auc"])
    require(frozen["selected_lr"] == winner["lr"], f"{path}: wrong validation-only LR winner")
    fields = ("model", "dataset", "routing", "protocol", "config", "data_identity",
              "source_sha256", "graph_source_receipt")
    common = {field: frozen[field] for field in fields}
    require(frozen["matrix"] == [dict(**common, seed=seed, lr=winner["lr"]) for seed in SEEDS],
            f"{path}: wrong frozen seed matrix")
    return frozen, sha(path)


def cuda_device(device):
    if not isinstance(device, str):
        return False
    kind, separator, index = device.partition(":")
    return kind == "cuda" and (not separator or (index.isascii() and index.isdecimal()))


def read_original_2026(configuration_path, identity):
    directory = configuration_path.parent
    for relative, expected in ORIGINAL_2026_SHA256.items():
        path = configuration_path if relative == "CONFIGURATION_FROZEN.json" else directory / relative
        require(path.is_file() and not path.is_symlink() and sha(path) == expected,
                f"{path}: original 2026 byte identity mismatch")
    storage = directory / ORIGINAL_2026_ATTEMPT.parent
    authorization = directory / ORIGINAL_2026_ATTEMPT / "TEST_AUTHORIZED.json"
    require(list(storage.glob("run_*/TEST_AUTHORIZED.json")) == [authorization],
            f"{storage}: expected the sole original 2026 Test authorization")
    result_path = directory / "seed_2026.json"
    result = read_json(result_path)
    require(cuda_device(result["backend"]["device"])
            and Path(result["attempt"]).parts[-2:] == ORIGINAL_2026_ATTEMPT.parts,
            f"{result_path}: expected original CUDA attempt")
    return read_matrix(configuration_path, *ORIGINAL_2026_KEY[:2], identity)


def original_2026_equivalent(frozen, original):
    index = SEEDS.index(ORIGINAL_2026_KEY[2])
    return digest(frozen["matrix"][index]) == digest(original["matrix"][index])


def verify_curves(path, fits, populations, dataset, *, completion=None):
    validations = defaultdict(list)
    authorized = completed = False
    if completion is not None:
        seal = completion["test"]["selection"]
        authorization = dict(event="test_authorized", seed=completion["seed"], epoch=seal["epoch"],
                             state_sha256=seal["state_sha256"])
    with path.open() as handle:
        for line in handle:
            event = json.loads(line)
            if event["event"] == "validation":
                require(not authorized, f"{path}: validation event after Test authorization")
                require(event["seed"] == fits[0]["seed"], f"{path}: wrong validation seed")
                values = measures(event["metrics"], path)
                check_support(populations, dataset, "validation", values, path)
                auc = math.fsum(values[f"{cell}_auc"] for cell in CELLS) / len(CELLS)
                require(event["metrics"]["macro_auc"] == auc, f"{path}: wrong strict selector value")
                validations[event["lr"]].append(event)
            elif completion is not None:
                if event["event"] == "test_authorized":
                    require(not authorized and not completed and event == authorization,
                            f"{path}: duplicate or mismatched test_authorized event")
                    authorized = True
                elif event["event"] == "complete":
                    require(authorized and not completed and digest(event) == digest(completion),
                            f"{path}: complete event must follow Test authorization and match the official result")
                    completed = True
    if completion is not None:
        require(authorized and completed, f"{path}: missing test_authorized or complete event")
    require(validations.keys() == {fit["lr"] for fit in fits}, f"{path}: missing or unexpected LR curve")
    for fit in fits:
        curve = validations[fit["lr"]]
        require([event["epoch"] for event in curve] == list(range(1, fit["last_epoch"] + 1)),
                f"{path}: incomplete or unordered validation curve")
        winner = max(curve, key=lambda row: row["metrics"]["macro_auc"])
        require(winner["epoch"] == fit["best_epoch"] and winner["metrics"] == fit["validation"]
                and curve[-1]["metrics"] == fit["last_validation"]
                and fit["epochs_after_best"] == fit["last_epoch"] - winner["epoch"],
                f"{path}: fit differs from the earliest validation maximum")
        if "selected_masks" in fit:
            require([route["scored_mask"] for route in winner["training"]] == fit["selected_masks"],
                    f"{path}: selected masks differ from the scored masks at LR {fit['lr']}")
        routes = [member["route"] for member in fit["members"]]
        require(routes == list(range(len(routes)))
                and all([member["route"] for member in event["training"]] == routes for event in curve),
                f"{path}: wrong validation training routes for LR {fit['lr']}")
        training = [member for epoch in curve for member in epoch["training"]]
        for total, field in (("train_examples", "rows"), ("train_labels", "labels"),
                             ("optimizer_calls", "optimizer_calls")):
            require(fit["cost"][total] == sum(member[field] for member in training),
                    f"{path}: {total} differs from its route records")
        steps = [sum(epoch["training"][route]["optimizer_calls"] for epoch in curve[:winner["epoch"]])
                 for route in routes]
        yield steps, training


def read_seed(path, model, dataset, seed, frozen, matrix_sha, populations, raw_dir, *,
              test_only=False, configuration_path=None, require_cuda=False):
    result = read_json(path)
    if configuration_path is None:
        configuration_path = path.parent / "CONFIGURATION_FROZEN.json"
    if require_cuda:
        require(cuda_device(result["backend"]["device"]), f"{path}: expected CUDA backend")
    strict_receipts = test_only or require_cuda or model in EXTRA_ROUTING or (
        configuration_path.name == ORIGINAL_2026_CONFIGURATION
    )
    endpoint, fit = result["test"], result["fit"]
    require((result["status"], result["event"], result["model"], result["dataset"], result["seed"])
            == ("COMPLETE", "complete", model, dataset, seed) and endpoint["role"] == "test",
            f"{path}: mismatched official completion identity")
    suffix = Path(result["attempt"])
    storage = f"seed_{seed}_attempts"
    require(suffix.parent.name == storage and suffix.name.startswith("run_"),
            f"{path}: attempt is outside the seed's receipt directory")
    attempt = path.parent / storage / suffix.name
    seal_path = attempt / "SELECTION_FROZEN.json"
    receipt_path = attempt / "TEST_AUTHORIZED.json"
    source_path = attempt / "SOURCE.json"
    population_path = attempt / "POPULATION.json"
    events_path = attempt / "events.jsonl"
    lr_path = attempt / "LR_SEARCH.json"
    result_sha = sha(path)
    if (require_cuda and (model, dataset, seed) == ORIGINAL_2026_KEY
            and configuration_path.name != ORIGINAL_2026_CONFIGURATION):
        original_events = ORIGINAL_2026_ATTEMPT / "events.jsonl"
        require(result_sha != ORIGINAL_2026_SHA256[path.name]
                and suffix.parts[-2:] != ORIGINAL_2026_ATTEMPT.parts
                and sha(events_path) != ORIGINAL_2026_SHA256[original_events],
                f"{path.parent / ORIGINAL_2026_CONFIGURATION}: required for the original 2026 CUDA result")
    if strict_receipts:
        require(list((path.parent / storage).glob("run_*/TEST_AUTHORIZED.json")) == [receipt_path],
                f"{path}: expected one Test authorization in the official seed attempt")
    seal, receipt, source, population = map(read_json, (seal_path, receipt_path, source_path, population_path))
    entry = frozen["matrix"][SEEDS.index(seed)]
    identity = entry["data_identity"]
    require(seal == endpoint["selection"] and seal["matrix_entry"] == entry
            and seal["matrix_sha256"] == matrix_sha and seal["test_opened"] is False
            and seal["epoch"] == fit["best_epoch"] and seal["validation"] == fit["validation"]
            and fit["seed"] == seed and fit["lr"] == entry["lr"],
            f"{path}: result does not match the frozen selected fit")
    require(source["sha256"] == digest(source["files"]) == entry["source_sha256"]
            and all(population[field] == identity[field] for field in IDENTITY_FIELDS),
            f"{attempt}: source or population receipt differs from the freeze")
    require(receipt == dict(protocol=PROTOCOL, seed=seed, selection_sha256=sha(seal_path),
                            configuration_sha256=matrix_sha, state_sha256=seal["state_sha256"],
                            test_split_row_fingerprint=identity["split_row_fingerprints"]["test"],
                            test_split_row_id_hash=identity["split_row_id_hashes"]["test"])
            and sha(receipt_path) == endpoint["test_receipt_sha256"],
            f"{path}: Test authorization does not match the selected state")

    route_count = {"mdmt": 1, "mdr": 2, "mtl": 3}[entry["routing"]]
    candidates = [fit]
    extra = None
    winner = 0
    if seed == SEEDS[0]:
        search = read_json(lr_path)
        candidates = search["candidates"]
        require([{key: row[key] for key in ("lr", "best_epoch", "validation")} for row in candidates]
                == frozen["candidate_selection"], f"{lr_path}: candidates differ from the freeze")
        if model == "SDSP":
            frozen_fits = frozen.get("candidates")
            context = f"{lr_path}: SDSP seed {seed} frozen candidate"
            require(isinstance(frozen_fits, list) and len(frozen_fits) == len(candidates)
                    and all(isinstance(row, dict) for row in frozen_fits),
                    f"{context} states missing or invalid")
            for index, (candidate, frozen_fit) in enumerate(zip(candidates, frozen_fits, strict=True), 1):
                state = candidate.get("selected_state_sha256")
                require(isinstance(state, list) and len(state) == route_count
                        and all(isinstance(digest, str) and digest for digest in state)
                        and state == frozen_fit.get("selected_state_sha256"),
                        f"{context} {index} selected_state_sha256 missing or mismatched")
        winner = max(range(len(candidates)), key=lambda i: candidates[i]["validation"]["macro_auc"])
        require(search["winner"] == winner and candidates[winner] == fit,
                f"{lr_path}: retained seed differs from the promoted candidate")
        extra = candidates[1 - winner]
    curves = list(verify_curves(events_path, candidates, populations, dataset,
                                completion=result if strict_receipts else None))
    require(len(seal["state_sha256"]) == route_count
            and all(len(candidate["members"]) == route_count for candidate in candidates)
            and seal["optimizer_steps"] == curves[winner][0]
            and seal["member_graph_cache_keys"] == [
                member.get("graph_receipt", {}).get("cache_key") for member in fit["members"]],
            f"{path}: wrong selected route state")
    if model in EXTRA_ROUTING:
        expected_routes = [(None, task) for task in (0, 1)] if route_count == 2 else [(None, None)]
        require(all([(member["domain"], member["task"]) for member in candidate["members"]]
                    == expected_routes for candidate in candidates), f"{path}: wrong {model} route identities")
    if model == "SDSP":
        require(seal["state_sha256"] == fit["selected_state_sha256"]
                and all(len(candidate["selected_masks"]) == route_count for candidate in candidates),
                f"{path}: SDSP selected state differs from its fit receipt")
    def link(file):
        return file.relative_to(raw_dir).as_posix()

    common = dict(
        source=PUBLISHED_SOURCE, model=model, arm=model, estimator="online",
        dataset=dataset, seed=seed, model_role="PUBLISHED_BASELINE", stage="train",
        routing=entry["routing"], selected_epoch=seal["epoch"], selected_lr=fit["lr"],
        selected_optimizer_calls=sum(seal["optimizer_steps"]), configuration_sha256=matrix_sha,
        source_sha256=entry["source_sha256"], state_sha256=json.dumps(seal["state_sha256"]),
        selection_id=receipt["selection_sha256"], test_receipt_sha256=endpoint["test_receipt_sha256"],
        trajectory_id=result_sha, independent_run_id=result_sha,
        result_path=link(path), result_sha256=result_sha, attempt_path=link(attempt),
        configuration_path=link(configuration_path),
        selection_receipt=link(seal_path), authorization_receipt=link(receipt_path),
        population_receipt=link(population_path), source_receipt=link(source_path),
        events_path=link(events_path), lr_search_receipt=link(lr_path) if extra else "",
    )
    rows = []
    readings = [("test", endpoint["metrics"])]
    if not test_only:
        readings.insert(0, ("validation", fit["validation"]))
    for role, scores in readings:
        values = measures(scores, f"{path} {role}")
        check_support(populations, dataset, role, values, path)
        rows.append(dict(**common, role=role, raw_sha256=identity["raw_sha256"],
                         endpoint_id=common["selection_id" if role == "validation" else "test_receipt_sha256"],
                         split_row_fingerprint=identity["split_row_fingerprints"][role],
                         split_row_id_hash=identity["split_row_id_hashes"][role], **values))
    if test_only:
        return rows, None, []
    costs, graphs = seed_cost(result, fit, extra, common, path)
    if model in {"SDSP", "AREAD"}:
        costs.update(native_cost(result, candidates, [training for _, training in curves], winner, events_path))
    return rows, costs, graphs


def seed_cost(result, fit, extra, common, path):
    cost = {key: common[key] for key in COST_ID if key != "command"}
    cost.update(command=json.dumps(result["command"]), **result["backend"],
                selected_epoch=fit["best_epoch"], last_epoch=fit["last_epoch"],
                epochs_after_best=fit["epochs_after_best"], stop_reason=fit["stop_reason"],
                selected_lr=fit["lr"], selected_optimizer_calls=common["selected_optimizer_calls"],
                validation_macro_auc_best=fit["validation"]["macro_auc"],
                validation_macro_auc_last=fit["last_validation"]["macro_auc"],
                validation_macro_auc_gap=fit["validation"]["macro_auc"] - fit["last_validation"]["macro_auc"],
                n_routes=len(fit["members"]), extra_search_lr=extra["lr"] if extra else "",
                extra_search_selected_epoch=extra["best_epoch"] if extra else "",
                extra_search_last_epoch=extra["last_epoch"] if extra else "",
                extra_search_stop_reason=extra["stop_reason"] if extra else "",
                pretraining_seconds=0, seed_wall_seconds=result["wall_seconds"])
    for key in ("trainable_parameters", "total_parameters"):
        cost[key] = sum(member[key] for member in fit["members"])
        require(cost[key] == fit["cost"][key], f"{path}: parameter total differs from its members")
    for key in FIT_COST:
        cost[f"fit_{key}"] = fit["cost"][key]
        cost[f"extra_search_{key}"] = extra["cost"][key] if extra else 0
    require(math.isclose(result["extra_search_seconds"], cost["extra_search_seconds"])
            and math.isclose(result["tuning_seconds"],
                             cost["extra_search_seconds"] + (cost["fit_seconds"] if extra else 0)),
            f"{path}: tuning accounting does not match the official candidates")
    cost["tuning_seconds_including_promoted_fit"] = result["tuning_seconds"]
    cost["all_fit_seconds"] = cost["fit_seconds"] + cost["extra_search_seconds"]
    cost["all_fit_accelerator_seconds"] = cost["fit_accelerator_seconds"] + cost["extra_search_accelerator_seconds"]
    preprocessing, test = result["preprocessing"], result["test"]
    cost.update(
        population_cache_hit=preprocessing["cache_hit"],
        population_access_seconds=preprocessing["seconds"],
        population_cache_bytes=preprocessing["cache_bytes"],
        preprocessing_seconds=preprocessing["total_seconds"],
        test_preprocessing_seconds=test["cost"]["preprocessing_seconds"],
        test_endpoint_wall_seconds=test["cost"]["endpoint_wall_seconds"],
        test_metrics_seconds=test["cost"]["metrics_seconds"],
        test_forward_seconds=math.fsum(member["seconds"] for member in test["cost"]["members"]),
        test_accelerator_seconds=test["cost"]["accelerator_seconds"],
        all_accelerator_seconds=cost["all_fit_accelerator_seconds"] + test["cost"]["accelerator_seconds"],
    )
    for key in ("accelerator_peak_allocated_bytes", "accelerator_peak_reserved_bytes", "host_peak_rss_bytes"):
        cost[f"test_{key}"] = test["cost"].get(key, 0)
        cost[key] = max(cost[f"fit_{key}"], cost[f"extra_search_{key}"], cost[f"test_{key}"])

    graph_groups = {
        "fit_graph": ("train_graph", [member.get("graph_receipt") for member in fit["members"]]),
        "extra_search_graph": ("train_graph", [member.get("graph_receipt") for member in extra["members"]]
                               if extra else []),
        "fit_graph_keys": ("row_keys", [preprocessing["graph_source_receipt"]]),
        "test_graph_keys": ("row_keys", [test["graph_source_receipt"]]),
    }
    graph_rows = []
    for phase, (kind, receipts) in graph_groups.items():
        rows = []
        for receipt in filter(None, receipts):
            rows.append(dict(
                model=common["model"], dataset=common["dataset"], seed=common["seed"],
                phase=phase, kind=kind, cache_key=receipt["cache_key"], domain=receipt.get("domain", ""),
                cache_hit=receipt["cache_hit"], cache_bytes=receipt["cache_bytes"],
                access_seconds=receipt["access_seconds"], artifact_build_seconds=receipt["build_seconds"],
                observed_build_seconds=0 if receipt["cache_hit"] else receipt["build_seconds"],
                artifact_process_peak_rss_bytes=receipt["process_peak_rss_bytes"],
                result_path=common["result_path"], lr_search_receipt=common["lr_search_receipt"],
            ))
        cost[f"{phase}_access_seconds"] = math.fsum(row["access_seconds"] for row in rows)
        cost[f"{phase}_observed_build_seconds"] = math.fsum(row["observed_build_seconds"] for row in rows)
        graph_rows.extend(rows)
    cost["seed_wall_seconds_excluding_observed_graph_build"] = cost["seed_wall_seconds"] - math.fsum(
        row["observed_build_seconds"] for row in graph_rows
    )
    return cost, graph_rows


def sum_cost(records, times, counts=()):
    return {**{key: math.fsum(row[key] for row in records) for key in times},
            **{key: sum(row[key] for row in records) for key in counts}}


def reconcile_cost(receipt, totals, context):
    for key, expected in totals.items():
        actual = receipt[key]
        if key.endswith("seconds"):
            matches = math.isfinite(expected) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
        else:
            matches = actual == expected
        require(matches, f"{context}: {key} is {actual}, expected {expected}")


def sdsp_cost(fit, routes, context):
    groups = group_by(routes, ("phase",))
    require(all(phase in SDSP_PHASES for (phase,) in groups), f"{context}: invalid SDSP training phase")
    phases = {phase: sum_cost(groups.get((phase,), []), COST_TIMES, SDSP_COUNTS) for phase in SDSP_PHASES}
    detail = {f"{phase}_train_{key}": value for phase, totals in phases.items() for key, value in totals.items()}
    reconcile_cost(fit, {key: value for key, value in detail.items() if key.endswith("seconds")}, context)
    train = sum_cost(list(phases.values()), COST_TIMES, SDSP_COUNTS)
    refresh = {f"refresh_{key}": value for key, value in
               sum_cost([route["refresh_cost"] for route in routes], COST_TIMES).items()}
    reconcile_cost(fit, {**{f"train_{key}": train[key] for key in COST_TIMES}, **refresh,
                         "train_examples": train["rows"], "train_labels": train["labels"],
                         "optimizer_calls": train["optimizer_calls"]}, context)
    return detail


def aread_stage_totals(records):
    return {name: sum_cost(group, COST_TIMES, AREAD_COUNTS)
            for (name,), group in group_by(records, ("stage",)).items()}


def reconcile_aread_stages(actual, expected, context):
    require(actual.keys() == expected.keys(),
            f"{context}: native_stages missing {sorted(expected.keys() - actual.keys())}, "
            f"unexpected {sorted(actual.keys() - expected.keys())}")
    for name, values in expected.items():
        reconcile_cost(actual[name], values, f"{context}: native_stages.{name}")


def aread_cost(fit, routes, preprocessing, *, first, context):
    records = [stage for route in routes for stage in route["native_stages"]]
    stages = aread_stage_totals(records)
    require(stages.keys() <= set(AREAD_STAGES), f"{context}: unrecognized AREAD native stage")
    reconcile_aread_stages(fit["native_stages"], stages, context)
    for index, route in enumerate(routes):
        native = route["native_stages"]
        reconcile_cost(route["refresh_cost"], sum_cost(native, COST_TIMES), f"{context}: route record {index}")
    refresh = sum_cost([route["refresh_cost"] for route in routes], COST_TIMES)
    reconcile_cost(fit, {f"refresh_{key}": value for key, value in refresh.items()}, context)

    shared = [stage for stage in records if stage["stage"] == "train_item_identity"]
    require(len(shared) == int(first) and (not first or shared[0] in routes[0]["native_stages"]),
            f"{context}: train_item_identity must occur once in the first fit's first route record")
    shared_seconds = shared[0]["seconds"] if first else 0
    if first:
        reconcile_cost(preprocessing, {"train_item_identity_seconds": shared_seconds,
                                       "wall_seconds_including_train_item_identity":
                                           preprocessing["total_seconds"] + shared_seconds}, context)
    calls = sum(stage["optimizer_calls"] for stage in stages.values())
    reconcile_cost(fit, {"seconds": fit["measured_fit_wall_seconds"] + shared_seconds,
                         "native_optimizer_calls": calls,
                         "optimizer_calls_including_native": fit["optimizer_calls"] + calls}, context)
    return dict(native_stages=stages, natural_optimizer_calls=fit["optimizer_calls"],
                native_optimizer_calls=calls, optimizer_calls_including_native=fit["optimizer_calls"] + calls)


def native_cost(result, fits, training, winner, events_path):
    model = result["model"]
    contexts = [f"{events_path}: {model} LR {fit['lr']} cost" for fit in fits]
    if model == "SDSP":
        detail = [sdsp_cost(fit["cost"], routes, context)
                  for fit, routes, context in zip(fits, training, contexts, strict=True)]
    else:
        receipt = result["native_cost"]
        detail = []
        for index, (fit, routes, context) in enumerate(zip(fits, training, contexts, strict=True)):
            detail.append(aread_cost(fit["cost"], routes, result["preprocessing"], first=index == 0, context=context))
        summaries = {"promoted_fit": detail[winner],
                     "extra_search": detail[1 - winner] if len(fits) == 2 else
                     dict(native_stages={}, **dict.fromkeys(AREAD_UPDATES, 0)),
                     "all_fits": dict(native_stages=aread_stage_totals([
                         dict(stage=name, **values) for cost in detail for name, values in cost["native_stages"].items()
                     ]), **sum_cost(detail, (), AREAD_UPDATES))}
        for key, expected in summaries.items():
            context = f"{events_path}: native_cost.{key}"
            reconcile_aread_stages(receipt[key]["native_stages"], expected["native_stages"], context)
            reconcile_cost(receipt[key], {field: expected[field] for field in AREAD_UPDATES}, context)
        detail = [{**{f"{name}_{key}": cost["native_stages"].get(name, {}).get(key, 0)
                      for name in AREAD_STAGES for key in (*COST_TIMES, *AREAD_COUNTS)},
                   **{key: cost[key] for key in AREAD_UPDATES}} for cost in detail]

    promoted = detail[winner]
    extra = detail[1 - winner] if len(fits) == 2 else dict.fromkeys(promoted, 0)
    columns = {f"{prefix}_{key}": value for prefix, costs in (
        ("fit", promoted), ("extra_search", extra),
        ("all_fit", {key: promoted[key] + extra[key] for key in promoted}),
    ) for key, value in costs.items()}
    for key in FIT_COST:
        if key not in {"seconds", "accelerator_seconds"}:
            values = [fit["cost"][key] for fit in fits]
            columns[f"all_fit_{key}"] = max(values) if key.endswith("_bytes") else sum(values)
    return columns


def group_by(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def seed_subsets(cohort, five_seeds_only):
    yield cohort
    if not five_seeds_only:
        yield [row for row in cohort if row["seed"] != SEEDS[0]]


def summary(rows, *, regions=REGIONS, five_seeds_only=False):
    for group, cohort in group_by(rows, GROUP_ID).items():
        require(tuple(sorted(row["seed"] for row in cohort)) == SEEDS,
                f"{group}: incomplete endpoint cohort")
        for subset in seed_subsets(cohort, five_seeds_only):
            for region in regions:
                for metric in METRICS:
                    values = [row[f"{region}_{metric}"] for row in subset]
                    yield dict(zip(GROUP_ID, group), region=region, metric=metric,
                               n=len(values), seeds=" ".join(str(row["seed"]) for row in subset),
                               mean=mean(values), sample_sd=stdev(values))


def pairs(rows, *, regions=REGIONS, source=None, model=None, reference_keys=REFERENCES):
    references = {(row["arm"], row["estimator"], row["dataset"], row["seed"], row["role"]): row
                  for row in rows if row["source"] == "EXP068" and (row["arm"], row["estimator"]) in reference_keys}
    for row in rows:
        if source is not None and row["source"] != source:
            continue
        if model is not None and row["model"] != model:
            continue
        for arm, estimator in reference_keys:
            baseline = references[arm, estimator, row["dataset"], row["seed"], row["role"]]
            if row is baseline:
                continue
            key = {field: row[field] for field in GROUP_ID}
            for region in regions:
                for metric in METRICS:
                    model_value = row[f"{region}_{metric}"]
                    reference_value = baseline[f"{region}_{metric}"]
                    yield dict(
                        **key, reference_model=baseline["model"], reference_arm=baseline["arm"],
                        reference_estimator=baseline["estimator"], seed=row["seed"],
                        region=region, metric=metric, value=model_value, reference_value=reference_value,
                        delta=model_value-reference_value, endpoint_id=row["endpoint_id"],
                        reference_endpoint_id=baseline["endpoint_id"],
                    )


def paired_summary(rows, *, five_seeds_only=False):
    for group, cohort in group_by(rows, PAIR_ID).items():
        require(tuple(sorted(row["seed"] for row in cohort)) == SEEDS, f"{group}: missing paired seeds")
        metric = group[-1]
        for subset in seed_subsets(cohort, five_seeds_only):
            deltas = [row["delta"] for row in subset]
            n = len(deltas)
            average, sd = mean(deltas), stdev(deltas)
            margin = T95[n] * sd / math.sqrt(n)
            wins = sum((delta > 0 if metric == "auc" else delta < 0) for delta in deltas)
            ties = deltas.count(0)
            yield dict(zip(PAIR_ID, group), n=n, mean_delta=average, sample_sd=sd,
                       seeds=" ".join(str(row["seed"]) for row in subset),
                       t95_low=average-margin, t95_high=average+margin,
                       wins=wins, ties=ties, losses=n-wins-ties)


def cost_summary(costs):
    for (model, dataset), cohort in group_by(costs, ("model", "dataset")).items():
        for key, value in cohort[0].items():
            if type(value) not in (int, float) or key in {"seed", "threads"}:
                continue
            values = [row[key] for row in cohort]
            if any(type(value) not in (int, float) for value in values):
                continue
            additive = key.endswith(("_seconds", "_calls", "_examples", "_labels", "_rows", "_forwards",
                                     "_calls_including_native"))
            yield dict(model=model, dataset=dataset, quantity=key, n=len(values),
                       mean=mean(values), sample_sd=stdev(values), maximum=max(values),
                       sum=math.fsum(values) if additive else "")


def graph_summary(graphs):
    artifacts = []
    for (model, dataset, key), accesses in group_by(graphs, ("model", "dataset", "cache_key")).items():
        phases = sorted({row["phase"] for row in accesses})
        misses = [row for row in accesses if not row["cache_hit"]]
        exemplar = (misses or accesses)[0]
        artifacts.append(dict(
            model=model, dataset=dataset, cache_key=key, kind=exemplar["kind"], domain=exemplar["domain"],
            phases=" ".join(phases), access_count=len(accesses), observed_build_count=len(misses),
            access_seconds=math.fsum(row["access_seconds"] for row in accesses),
            observed_build_seconds=math.fsum(row["observed_build_seconds"] for row in accesses),
            one_build_seconds=exemplar["artifact_build_seconds"],
            preexisting_cache_build_seconds=0 if misses else exemplar["artifact_build_seconds"],
            cache_bytes=exemplar["cache_bytes"],
            build_peak_rss_bytes=exemplar["artifact_process_peak_rss_bytes"],
            artifact_receipt_result=exemplar["result_path"],
        ))
    cohort_cost = []
    for (model, dataset), objects in group_by(artifacts, ("model", "dataset")).items():
        one_build = math.fsum(row["one_build_seconds"] for row in objects)
        cohort_cost.append(dict(
            model=model, dataset=dataset, graph_objects=len(objects),
            cold_single_seed_graph_build_seconds=one_build,
            cold_train_graph_build_seconds=math.fsum(
                row["one_build_seconds"] for row in objects if row["kind"] == "train_graph"),
            cold_row_key_build_seconds=math.fsum(
                row["one_build_seconds"] for row in objects if row["kind"] == "row_keys"),
            five_seed_amortized_graph_build_seconds=one_build / len(SEEDS),
            observed_build_seconds=math.fsum(row["observed_build_seconds"] for row in objects),
            preexisting_cache_build_seconds=math.fsum(row["preexisting_cache_build_seconds"] for row in objects),
            access_seconds=math.fsum(row["access_seconds"] for row in objects),
        ))
    return artifacts, cohort_cost


def write_csv(path, rows, first_fields=()):
    rows = list(rows)
    fields = dict.fromkeys(first_fields)
    for row in rows:
        fields.update(dict.fromkeys(row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def selected_models(include_extra):
    return (*MODELS, *(model for model in EXTRA_ROUTING if model in include_extra))


def require_started_models(raw_dir, models):
    for model in EXTRA_ROUTING:
        if model in models:
            continue
        for dataset in DATASETS:
            directory = raw_dir / model / dataset
            receipts = [directory / "CONFIGURATION_FROZEN.json"]
            for seed in SEEDS:
                receipts.append(directory / f"seed_{seed}.json")
                for attempt in (directory / f"seed_{seed}_attempts").glob("run_*"):
                    receipts.extend(attempt / name for name in ATTEMPT_RECEIPTS)
            started = next((path for path in receipts if path.is_file()), None)
            require(started is None, f"{started}: EXP088 {model}/{dataset} has started, use --include-extra {model}")


def collect_endpoints(raw_dir, endpoints_path, *, test_only=False, models=MODELS, require_cuda=False):
    coverage, complete, missing_keys = [], [], []
    for model in models:
        for dataset in DATASETS:
            directory = raw_dir / model / dataset
            paths = {seed: directory / f"seed_{seed}.json" for seed in SEEDS}
            missing = [seed for seed, path in paths.items() if not path.is_file()]
            coverage.append(dict(model=model, dataset=dataset, official_files=len(SEEDS)-len(missing),
                                 expected_seeds=len(SEEDS), missing_seeds=" ".join(map(str, missing)),
                                 status="INCOMPLETE" if missing else "COMPLETE"))
            if not missing:
                complete.append((model, dataset, directory, paths))
            elif test_only or require_cuda or model in EXTRA_ROUTING:
                missing_keys.extend((PUBLISHED_SOURCE, model, model, "online", dataset, "test", seed)
                                    for seed in missing)
    require(not missing_keys, f"EXP088 missing official Test keys in {raw_dir}: {missing_keys}")

    populations = {}
    rows = read_historical(endpoints_path, populations)
    identities = read_json(POPULATION_PATH)["datasets"]
    costs, graphs = [], []
    for model, dataset, directory, paths in complete:
        cohort = f"EXP088/{model}/{model}/online/{dataset}"
        identity = {key: identities[dataset][key] for key in IDENTITY_FIELDS}
        configuration_path = directory / "CONFIGURATION_FROZEN.json"
        path = configuration_path
        try:
            frozen, matrix_sha = read_matrix(configuration_path, model, dataset, identity)
            for seed, path in paths.items():
                binding, bound_sha, bound_path = frozen, matrix_sha, configuration_path
                if (model, dataset, seed) == ORIGINAL_2026_KEY:
                    original_path = directory / ORIGINAL_2026_CONFIGURATION
                    if original_path.exists() or original_path.is_symlink():
                        binding, bound_sha = read_original_2026(original_path, identity)
                        require(frozen["selected_lr"] == binding["selected_lr"] == 0.005
                                and original_2026_equivalent(frozen, binding),
                                f"{original_path}: incompatible 2026 configuration freezes")
                        bound_path = original_path
                endpoints, cost, graph = read_seed(
                    path, model, dataset, seed, binding, bound_sha, populations, raw_dir,
                    test_only=test_only, configuration_path=bound_path, require_cuda=require_cuda,
                )
                rows.extend(endpoints)
                if cost is not None:
                    costs.append(cost)
                graphs.extend(graph)
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError(f"{cohort} {path}: {exc}") from exc
    return rows, coverage, costs, graphs


def log_export(output_dir, models, rows):
    test = [row for row in rows if row["role"] == "test"]
    published = sum(row["source"] == PUBLISHED_SOURCE for row in test)
    print(f"{output_dir}: models={', '.join(models)}, EXP088={published}, EXP068={len(test) - published}")


def build_tables(raw_dir, endpoints_path, output_dir, *, include_extra=(), require_cuda=False):
    models = selected_models(include_extra)
    rows, coverage, costs, graphs = collect_endpoints(
        raw_dir, endpoints_path, models=models, require_cuda=require_cuda,
    )
    paired = list(pairs(rows))
    artifacts, cohort_graphs = graph_summary(graphs)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cohorts": (coverage, ()),
        "seed_metrics": (rows, (*GROUP_ID, "seed", "selected_epoch", *ENDPOINT_IDS)),
        "metric_summary": (summary(rows), ()),
        "paired_seed": (paired, PAIR_ID),
        "paired_summary": (paired_summary(paired), PAIR_ID),
        "seed_cost": (costs, COST_ID),
        "cost_summary": (cost_summary(costs), ("model", "dataset", "quantity", "n", "mean", "sample_sd")),
        "graph_access": (graphs, ("model", "dataset", "seed", "phase", "cache_key")),
        "graph_artifacts": (artifacts, ("model", "dataset", "cache_key")),
        "graph_cost_summary": (cohort_graphs, ("model", "dataset", "graph_objects")),
    }
    for name, (records, fields) in outputs.items():
        write_csv(output_dir / f"{name}.csv", records, fields)
    log_export(output_dir, models, rows)


FINAL_README = """# 最终选点 Test 性能

- [性能主表](test_performance.csv)
- [逐 seed 指标与凭证](test_seed_metrics.csv)
- [逐 seed 配对差值](test_paired_seed.csv)
- [配对汇总](test_paired_summary.csv)
- [MGOE 对 EXP068 八组自研变体的逐 seed 配对差值](test_mgoe_variant_pairs.csv)

`movielens` 为 MovieLens-1M，`kuairand` 为 KuaiRand-Pure。六格 `d0t0` 至 `d2t1`
对应三个域和两个任务。MovieLens 的域按年龄 `{1,18}`、`{25}`、`{35,45,50,56}` 排列，
两个任务为 `rating > 3` 与 `rating > 4`。KuaiRand 的域为 `tab=0`、`tab=1`、`tab=4`，
两个任务为 `is_click` 与 `long_view`。 [数据、路由与选点](../REPRODUCTION.md#数据路由与选点)

端点采用 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。每个 seed 的 Macro 对六格取
等权均值。主表与配对汇总使用 seeds 2022–2026，样本 SD 的
分母为 4。配对差值为模型减参照，正 AUC 差值和负 LogLoss 差值计为胜，零差值计为平。
配对区间采用双侧 95% Student t 区间。

逐 seed 表的 `endpoint_id` 连接配对表两端。`published_models_20261215` 指 EXP088，
凭证路径相对于本目录，官方结果的 `test.metrics` 对应逐 seed 指标。EXP068 使用
`historical_csv_url` 定位固定提交的 CSV 行，历史结果路径相对于该历史仓库根目录。
"""


def publish_final(final_dir, outputs):
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".final-tables-", dir=final_dir.parent) as work_dir:
        staged = Path(work_dir) / "export"
        staged.mkdir()
        for name, (rows, fields, size) in outputs.items():
            require(len(rows) == size and all(row["role"] == "test" for row in rows),
                    f"{name}: expected {size} Test rows, got {len(rows)} rows")
            write_csv(staged / name, rows, fields)
        (staged / "README.md").write_text(FINAL_README, encoding="utf-8")

        directory_fd = os.open(final_dir.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            previous = Path(work_dir) / "previous"
            require(not final_dir.is_symlink(), f"{final_dir}: expected a final export directory")
            if final_dir.exists():
                require(final_dir.is_dir() and all(
                    child.is_file() and child.name in {*outputs, "README.md"}
                    for child in final_dir.iterdir()
                ), f"{final_dir}: contains files outside the final export")
                final_dir.rename(previous)
            try:
                staged.rename(final_dir)
            except OSError:
                if previous.exists():
                    previous.rename(final_dir)
                raise
        finally:
            os.close(directory_fd)


def build_final(raw_dir, endpoints_path, final_dir, *, include_extra=(), require_cuda=False):
    published_models = selected_models(include_extra)
    require_started_models(raw_dir, published_models)
    rows, _, _, _ = collect_endpoints(
        raw_dir, endpoints_path, test_only=True, models=published_models, require_cuda=require_cuda,
    )
    models = [(PUBLISHED_SOURCE, model, model, "online") for model in published_models]
    models += [("EXP068", historical_model(arm, estimator), arm, estimator)
               for arm, estimator in HISTORICAL]
    fields = (*GROUP_ID, "seed")
    expected = [(*model, dataset, "test", seed) for dataset in DATASETS for model in models for seed in SEEDS]
    indexed, endpoint_ids = {}, set()
    for row in rows:
        if row["source"] == "EXP068" and row["role"] == "validation":
            continue
        key = tuple(row[field] for field in fields)
        require(key not in indexed, f"{key}: duplicate Test key")
        endpoint_id = row["endpoint_id"]
        require(endpoint_id and endpoint_id not in endpoint_ids, f"{key}: missing or duplicate endpoint ID")
        indexed[key] = row
        endpoint_ids.add(endpoint_id)
    missing = set(expected) - indexed.keys()
    unexpected = indexed.keys() - set(expected)
    require(not missing and not unexpected,
            f"Final Test keys missing {sorted(missing)}, unexpected {sorted(unexpected)}")
    test_rows = [indexed[key] for key in expected]

    performance_fields = ("dataset", "region", "source", "model", "arm", "estimator", "role", "n", "seeds")
    grouped = group_by(summary(test_rows, regions=TEST_REGIONS, five_seeds_only=True), performance_fields)
    performance = []
    for dataset in DATASETS:
        for region in TEST_REGIONS:
            for model in models:
                key = (dataset, region, *model, "test", len(SEEDS), " ".join(map(str, SEEDS)))
                stats = dict(zip(performance_fields, key))
                for metric in grouped[key]:
                    stats[f"{metric['metric']}_mean"] = metric["mean"]
                    stats[f"{metric['metric']}_sample_sd"] = metric["sample_sd"]
                require(all(f"{metric}_mean" in stats for metric in METRICS), f"{key}: missing summary metric")
                performance.append(stats)

    provenance = ("configuration_sha256", "source_sha256", "state_sha256", *PUBLISHED_RECEIPTS,
                  "result_sha256", "test_receipt_sha256", "split_row_fingerprint", "split_row_id_hash",
                  "historical_source_commit", "historical_endpoint_blob", "historical_csv_line",
                  "historical_csv_url", "historical_source_result", "historical_source_result_sha256")
    seed_fields = (*fields, "selected_epoch",
                   *(f"{region}_{metric}" for region in TEST_REGIONS for metric in METRICS),
                   *ENDPOINT_IDS, *provenance)
    seed_rows = []
    for row in test_rows:
        record = {field: row[field] for field in seed_fields if field in row}
        if row["source"] == PUBLISHED_SOURCE:
            for field in PUBLISHED_RECEIPTS:
                record[field] = Path(os.path.relpath(raw_dir / row[field], final_dir)).as_posix()
        else:
            record["historical_csv_url"] = f"{EXP068_CSV_URL}#L{row['historical_csv_line']}"
        seed_rows.append(record)

    paired = list(pairs(test_rows, regions=TEST_REGIONS, source=PUBLISHED_SOURCE))
    pair_stats = list(paired_summary(paired, five_seeds_only=True))
    variants = list(pairs(test_rows, regions=TEST_REGIONS, source=PUBLISHED_SOURCE,
                          model="MGOE", reference_keys=MGOE_VARIANTS))
    m = len(published_models)
    outputs = {
        "test_performance.csv": (performance, performance_fields, 14 * (m + len(HISTORICAL))),
        "test_seed_metrics.csv": (seed_rows, seed_fields, 10 * (m + len(HISTORICAL))),
        "test_paired_seed.csv": (paired, PAIR_ID, 420 * m),
        "test_paired_summary.csv": (pair_stats, PAIR_ID, 84 * m),
        "test_mgoe_variant_pairs.csv": (variants, PAIR_ID, 1120),
    }
    require_started_models(raw_dir, published_models)
    publish_final(final_dir, outputs)
    log_export(final_dir, published_models, test_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp068-endpoints", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=HERE / "raw")
    parser.add_argument("--include-extra", choices=EXTRA_ROUTING, action="append", default=[],
                        help="include a complete additional model cohort (repeat for multiple models)")
    parser.add_argument("--require-cuda", action="store_true",
                        help="require a complete CUDA cohort for every included model")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path, help="write audit tables")
    output.add_argument("--final-dir", type=Path, help="write the complete selected Test export")
    args = parser.parse_args()
    try:
        if args.final_dir is None:
            build_tables(args.raw_dir, args.exp068_endpoints, args.output_dir,
                         include_extra=args.include_extra, require_cuda=args.require_cuda)
        else:
            build_final(args.raw_dir, args.exp068_endpoints, args.final_dir,
                        include_extra=args.include_extra, require_cuda=args.require_cuda)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
