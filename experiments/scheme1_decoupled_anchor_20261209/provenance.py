"""Read and authenticate the frozen KuaiRand Train/Validation inputs and references."""

import argparse
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np

from experiments.kuairand_diagnosis_20261205 import build_tables as metrics
from experiments.kuairand_diagnosis_20261205 import provenance as frozen

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "research_report" / HERE.name
INPUT_ROOT = frozen.INPUT_ROOT
DATA_HASH = metrics.CURRENT_DATA_HASH
HISTORICAL_ROOT = Path("/home_new/xzf/kuairand_diagnosis_20261205/research_report")
SOURCE_REV = "2aa9fe513a4ab369d688465a34b89d19cb9c1aec"
GD0, ON, EMA, CTRL = ARMS = (
    "S1_M3_GD0", "S1_M3_ANCHOR_ON", "S1_M3_ANCHOR_EMA", "S1_M3_ROUTER_CTRL",
)
WD, HG = "S2_M3_WD", "A2_HG_SHADOW_EMA"
SEEDS, EPOCHS = metrics.SEEDS, metrics.EPOCHS
ONLINE, FAST = "online", "ema_fast"
READOUTS = (ONLINE, FAST)
EXPOSURE, UPDATES = metrics.EXPOSURE, 1960
CELLS, METRICS = metrics.CELLS, metrics.METRICS
COUNTS = tuple(f"{cell}_{name}" for cell in CELLS for name in ("n", "positives", "negative"))
TRAIN_COUNTS, VAL_COUNTS = frozen.TRAIN_COUNTS, frozen.VAL_COUNTS
TRAIN_POSITIVES = ((15704, 7121), (658901, 446583), (55180, 43367))
VAL_POSITIVES = frozen.VAL_POSITIVES
IDENTITY = (
    "arm", "seed", "dataset", "split", "data_hash", "source_hash", "config_hash",
    "init_hash", "test_access_count", "trajectory_id",
)
RUN_IDENTITY = (*IDENTITY[:-1], "base_init_hash", "base_same_name_hash", "reference_hash", "version", "trajectory_id")
NEW_COUNTERS = ("enhanced_rows", "natural_forwards", "enhanced_forwards", "batch_size", "last_batch_size", "lr")
RESOURCE_FIELDS = ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "cuda_reserved_bytes", "rss_peak_bytes")
COST_FIELDS = ("train_seconds", "validation_seconds", "wall_seconds")
ARCHIVES = {
    HG: ("kuairand_diagnosis_20261205", "ece7133ad3f262d99ea72a8ed3604496dbcdacbb",
         {ONLINE: 0.6956003222399485, FAST: 0.697053561542072}),
    WD: ("kuairand_step2_20261207", "872037a92ed70f0751736646745cdcf3f79316f0",
         {ONLINE: 0.6942382614192627, FAST: 0.6977406614134218}),
}
REFERENCE_FILES = ("run_manifest.json", "_SUCCESS.json", "validation_epochs.csv",
                   *(f"epoch_{epoch:03d}.json" for epoch in EPOCHS))
PROTOCOL = dict(batch_size=1024, eval_batch_size=40960, epochs=50, lr=.001, dropout=.3,
                weight_decay=1e-5, rho=.999, betas=[.9, .999], eps=1e-8, expected_updates=98000,
                adam_backend={}, precision="float32", amp=False, tf32=False)
MODEL = "m3oe-fixed1-a1"
require, read_json, sha_file, digest = metrics.require, metrics.read_json, frozen.sha_file, frozen.digest


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def git_blob_hashes(revision, paths):
    request = "".join(f"{revision}:{path}\n" for path in paths)
    objects = subprocess.check_output(
        ["git", "cat-file", "--batch"], cwd=REPO, input=request.encode("utf-8")
    )
    result = {}
    with io.BytesIO(objects) as stream:
        for path in paths:
            header = stream.readline().decode().split()
            require(len(header) == 3 and header[1] == "blob", f"Frozen Git blob missing: {revision}:{path}")
            blob = stream.read(int(header[2]))
            require(stream.read(1) == b"\n", f"Invalid Git blob data: {revision}:{path}")
            result[path] = hashlib.sha256(blob).hexdigest()
    return result


def verify_local_sources():
    source_paths = [
        f"experiments/kuairand_diagnosis_20261205/{name}"
        for name in ("train.py", "provenance.py", "sources.py", "SOURCE_LOCK.json", "build_tables.py")
    ]
    source_paths.extend(("experiments/kuairand_step2_20261207/worker.py",
                         "experiments/direction_a_phase1_20261208/models.py"))
    for name, expected in git_blob_hashes(SOURCE_REV, source_paths).items():
        require(sha_file(REPO / name) == expected, f"Frozen source differs: {name}")
    files = frozen.verify_local_sources()
    for path in [*(REPO / name for name in source_paths),
                 *(HERE / name for name in ("models.py", "worker.py", "diagnostics.py", "provenance.py", "examples/train.py")),
                 REPORT / "DESIGN_SPECIFICATION.md"]:
        files[str(path.relative_to(REPO))] = sha_file(path)
    return files


def load_inputs(data_root=INPUT_ROOT):
    data_root = Path(data_root)
    require(data_root.is_absolute() and data_root.resolve() == INPUT_ROOT.resolve(),
            f"Expected frozen data root {INPUT_ROOT}")
    bundle = frozen.load_inputs()
    for name, x, y, expected in (
        ("Train", bundle.train_x, bundle.train_y, TRAIN_POSITIVES),
        ("Validation", bundle.val_x, bundle.val_y, VAL_POSITIVES),
    ):
        domains = x[:, -1]
        counts = tuple(tuple(y[domains == domain].sum(axis=0)) for domain in range(3))
        require(counts == expected, f"Frozen {name} domain/task positives differ: {counts}")
    return bundle


def input_metadata():
    return {
        "data_manifest_sha256": sha_file(INPUT_ROOT / "DATA_MANIFEST.json"),
        "features_sha256": sha_file(INPUT_ROOT / "train_validation_inputs/kuairand/features.json"),
        "data_hash": DATA_HASH,
        "exp069_data_hash": frozen.LOCK["data"]["exp069_data_hash"],
        "array_file_sha256": frozen.LOCK["data"]["exp069_cache_sha256"],
        "split_row_id_hashes": frozen.LOCK["data"]["split_row_id_hashes"],
        "split_row_fingerprints": frozen.LOCK["data"]["split_row_fingerprints"],
    }


def order_hashes(bundle):
    orders = {}
    for seed in SEEDS:
        orders[seed] = {}
        for epoch in EPOCHS:
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1, 1, 1, epoch])))
            order = rng.permutation(len(bundle.train_row_ids))
            orders[seed][epoch] = frozen.bytes_sha(bundle.train_row_ids[order])
    return orders


def validate_protocol(manifest, arm):
    config = manifest["config"]
    expect = PROTOCOL.copy()
    if arm == HG:
        expect.update(eval_batch_size=512, weight_decay=0.,
                      rho={"ema_equiv": .995 ** (49 / 1959), FAST: .999},
                      domains=[], mix_lambda=0., kappa=0.)
        require(manifest["hypergate"] == frozen.LOCK["exp068_hypergate"], "EXP085 HyperGate model differs")
    for name, value in expect.items():
        require(config.get(name) == value, f"Training configuration differs at {name}")
    if arm == WD:
        require(config["model"] == MODEL and config["base_arm"] == metrics.A1
                and config["regularizer"] == "none" and config["dombal"] is False
                and all(config[k] is None for k in ("kappa", "lambda_p", "lambda_tr")),
                "EXP086 M3oE WD model or regularizer differs")
        model_path = next(p for p in frozen.LOCK["runtime_source_files"] if p.endswith("resolved_protocol.json"))
        expected_model = read_json(REPO / model_path)["model"] | {"hidden_relu_dropout": .3}
        require(config["architecture"] == expected_model, "EXP086 frozen M3oE architecture differs")


def validate_trajectory(path, arm, seed, orders, *, historical=False):
    """Validate an entire trajectory, including unrounded selection and scalar receipts."""
    try:
        return _validate_trajectory(path, arm, seed, orders, historical)
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise ValueError(f"{path}: {error}") from error


def _validate_trajectory(path, arm, seed, orders, historical):
    manifest = read_json(path / "run_manifest.json")
    receipt = read_json(path / "_SUCCESS.json")
    csv_path = path / "validation_epochs.csv"
    identity_fields = IDENTITY if historical else RUN_IDENTITY
    identity = {key: manifest[key] for key in identity_fields}
    expected_identity = dict(arm=arm, seed=seed, dataset="kuairand", split="validation",
                             data_hash=DATA_HASH, test_access_count=0)
    require(all(identity[k] == v for k, v in expected_identity.items()) and manifest["inputs"] == frozen.LOCK["data"]
            and all(receipt[k] == v for k, v in identity.items()), "Unexpected manifest or receipt identity")
    readouts = (ONLINE, "ema_equiv", FAST) if arm == HG else READOUTS
    require(receipt["complete"] is True and receipt["epochs"] == len(EPOCHS)
            and receipt["row_count"] == len(EPOCHS) * len(readouts)
            and receipt["optimizer_steps"] == UPDATES * len(EPOCHS)
            and receipt["exposure_rows"] == EXPOSURE * len(EPOCHS)
            and receipt["csv_sha256"] == sha_file(csv_path)
            and set(receipt["selected"]) == set(readouts)
            and tuple(receipt.get("readouts", readouts)) == readouts
            and tuple(manifest.get("readouts", readouts)) == readouts, "Unexpected completion receipt or CSV hash")
    config_for_hash = dict(manifest["config"], hypergate=manifest["hypergate"]) if arm == HG else manifest["config"]
    require(identity["trajectory_id"] == digest({k: identity[k] for k in identity_fields[:-1]})
            and identity["config_hash"] == digest(config_for_hash)
            and identity["source_hash"] == digest(manifest["local_sources"])
            and metrics.HASH.fullmatch(identity["init_hash"]), "Identity digest differs")
    validate_protocol(manifest, arm)
    raw_rows = metrics.read_csv(csv_path)
    require(len(raw_rows) == receipt["row_count"], "Incorrect Validation row count")
    by_key = {}
    for raw in raw_rows:
        epoch = int(raw["epoch"])
        name = raw["readout"]
        tag = f"E{epoch:02d}/{name}"
        key = epoch, name
        require(name in readouts and epoch in EPOCHS and key not in by_key, f"{tag}: duplicate or unknown readout")
        require(all(raw[k] == str(v) for k, v in identity.items()), f"{tag}: CSV identity differs")
        observed_order = raw["row_order_hash"]
        require(metrics.HASH.fullmatch(observed_order) and (orders is None or orders[epoch] == observed_order),
                f"{tag}: natural training row order differs")
        require(metrics.HASH.fullmatch(raw["model_hash"])
                and all(int(raw[k]) == UPDATES for k in ("updates", "backward_calls", "ema_updates"))
                and int(raw["optimizer_steps"]) == epoch * UPDATES and int(raw["exposure_rows"]) == EXPOSURE,
                f"{tag}: training budget or model hash differs")
        require(all(math.isfinite(float(raw[k])) and float(raw[k]) > 0 for k in COST_FIELDS),
                f"{tag}: invalid epoch cost")
        if historical:
            require(int(raw["covered_rows"]) == 0, f"{tag}: unexpected augmented rows in historical trajectory")
        objective = json.loads(raw["train_objective"])
        require("loss" in objective and all(math.isfinite(value) for value in objective.values()),
                f"{tag}: invalid training objective")
        try:
            values = metrics.metric_values(raw)
        except ValueError as error:
            raise ValueError(f"{tag}: {error}") from error
        diagnostics = {} if historical else {col: json.loads(raw[col]) for col in ("gd0", "routing")}
        by_key[key] = dict(raw, **values, **diagnostics, epoch=epoch, seed=seed, train_objective=objective)
    grouped = {name: [by_key[epoch, name] for epoch in EPOCHS] for name in readouts}
    for name, rows in grouped.items():
        selected = metrics.peak(rows, "macro_auc")
        require(receipt["selected"][name] == {k: selected[k] for k in ("epoch", "model_hash", "macro_auc")}
                and all(int(row["best_epoch"]) == selected["epoch"]
                        and int(row["selected"]) == int(row is selected) for row in rows),
                f"{name}: full-precision peak selection differs")
    for epoch in EPOCHS:
        saved = read_json(path / f"epoch_{epoch:03d}.json")
        require(len(saved["rows"]) == len(readouts)
                and {row["readout"] for row in saved["rows"]} == set(readouts),
                f"E{epoch:02d}: epoch JSON readout set differs")
        for row in saved["rows"]:
            name = row["readout"]
            exported = by_key[epoch, name]
            raw_online = by_key[epoch, ONLINE]
            fields = (*identity_fields, "epoch", "model_hash", "row_order_hash", "updates", "optimizer_steps",
                      "exposure_rows", "backward_calls", "ema_updates", *METRICS, *COUNTS, *COST_FIELDS)
            new_fields = () if historical else ("best_epoch", "selected", *NEW_COUNTERS, *RESOURCE_FIELDS)
            require(all(str(row[field]) == str(exported[field]) for field in (*fields, *new_fields))
                    and row["train_objective"] == exported["train_objective"]
                    and all(row[k] == raw_online[k] for k in ("row_order_hash", "train_objective")),
                    f"E{epoch:02d}/{name}: epoch JSON differs from CSV")
            if not historical:
                validate_new_epoch(arm, epoch, row, exported, saved["resources"])
    online = grouped[ONLINE]
    require(sum(float(row["train_seconds"]) for row in online) == receipt["training_seconds"]
            and sum(float(row["validation_seconds"]) for row in online) == receipt["validation_seconds"]
            and math.isfinite(receipt["wall_seconds"]) and receipt["wall_seconds"] > 0,
            "Total cost differs from epoch records")
    if not historical:
        for key in ("enhanced_rows", "enhanced_forwards", "updates", "natural_forwards", "backward_calls", "ema_updates"):
            require(sum(int(row[key]) for row in online) == receipt[key], f"Completion count differs at {key}")
    return manifest, receipt, {name: grouped[name] for name in READOUTS}


def validate_new_epoch(arm, epoch, row, exported, resources):
    tag = f"E{epoch:02d}/{row['readout']}"
    require(all(row[k] == exported[k] for k in ("gd0", "routing"))
            and all(row[k] == resources[k] and 0 < resources[k] for k in RESOURCE_FIELDS)
            and resources["peak_cuda_reserved_bytes"] >= resources["cuda_reserved_bytes"]
            and resources["peak_cuda_reserved_bytes"] >= resources["peak_cuda_allocated_bytes"],
            f"{tag}: diagnostics or resources differ from epoch receipt")
    require(row["natural_forwards"] == UPDATES and row["batch_size"] == PROTOCOL["batch_size"]
            and row["last_batch_size"] == 116 and row["lr"] == PROTOCOL["lr"],
            f"{tag}: natural-forward budget differs")
    gd0, routes = row["gd0"], row["routing"]
    if arm == GD0:
        require(routes is None and row["enhanced_rows"] == gd0["enhanced_rows"] == TRAIN_COUNTS[0]
                and row["enhanced_forwards"] + gd0["empty_d0_batches"] == UPDATES
                and all(metrics.HASH.fullmatch(gd0["first_view"][key]) for key in ("row_ids_hash", "noise_hash")),
                f"{tag}: G-D0 enhanced exposures or row-keyed trace differ")
        for name in ("clean", "view"):
            require(metrics.near(gd0[f"{name}_bce_mean"], gd0[f"{name}_bce_sum"] / (2 * row["enhanced_rows"])),
                    f"{tag}: G-D0 {name} BCE aggregation differs")
        require(metrics.near(gd0["view_to_clean_bce_ratio"], gd0["view_bce_sum"] / gd0["clean_bce_sum"]),
                f"{tag}: G-D0 BCE ratio differs")
        return
    require(gd0 is None and row["enhanced_rows"] == row["enhanced_forwards"] == 0
            and set(routes["cells"]) == set(CELLS), f"{tag}: missing route diagnostics")
    require(len(routes["auxiliary_task_pooled_auc"]) == 2
            and all(0 <= value <= 1 for value in (routes["auxiliary_domain_accuracy"], *routes["auxiliary_task_pooled_auc"]))
            and (routes["adjacent_mean_absolute_change"] is None) == (epoch == 1),
            f"{tag}: auxiliary or adjacent-epoch diagnostics differ")
    for i, cell in enumerate(CELLS):
        summary = routes["cells"][cell]
        require(summary["rows"] == VAL_COUNTS[i // 2]
                and len(summary["probability_mean"]) == len(summary["probability_sd"]) == 6
                and math.isclose(sum(summary["probability_mean"]), 1., rel_tol=0, abs_tol=1e-6)
                and 0 <= summary["entropy_mean"] <= math.log(6) + 1e-6
                and (summary["adjacent_mean_absolute_change"] is None) == (epoch == 1),
                f"{tag}: incomplete route diagnostics for {cell}")


def historical_run(arm, seed, orders=None):
    experiment, commit, _ = ARCHIVES[arm]
    relative = Path(experiment) / "runs" / arm / f"s{seed}" / "attempt1"
    path = HISTORICAL_ROOT / relative
    git_paths = [str(Path("research_report") / relative / name) for name in REFERENCE_FILES]
    canonical = git_blob_hashes(commit, git_paths)
    files = {}
    for name, git_path in zip(REFERENCE_FILES, git_paths, strict=True):
        files[name] = sha_file(path / name)
        require(files[name] == canonical[git_path], f"Historical archive differs from {commit}: {path / name}")
    _, receipt, rows = validate_trajectory(path, arm, seed, orders, historical=True)
    record = {key: receipt[key] for key in IDENTITY} | {
        "directory": str(path), "commit": commit, "files_sha256": files, "readouts": list(READOUTS),
        "selected": {name: receipt["selected"][name] for name in READOUTS},
        "row_order_hashes": [row["row_order_hash"] for row in rows[ONLINE]],
    }
    return record, rows, receipt


def preflight():
    """Audit both complete histories and independently regenerate all 250 row orders."""
    verify_local_sources()
    orders = order_hashes(load_inputs())
    hist, groups, costs = {}, {}, {}
    for arm, (_, _, published) in ARCHIVES.items():
        hist[arm] = {}
        for seed in SEEDS:
            record, rows, costs[arm, seed] = historical_run(arm, seed, orders[seed])
            hist[arm][str(seed)] = record
            for name, trajectory in rows.items():
                groups[arm, name, seed] = trajectory
        for name, value in published.items():
            observed = mean(r["selected"][name]["macro_auc"] for r in hist[arm].values())
            require(math.isclose(observed, value, rel_tol=0, abs_tol=1e-15),
                    f"Historical five-seed peak Macro AUC differs: {arm}/{name}")
    document = {"stage": "1.1", "data": input_metadata(), "seeds": list(SEEDS),
                "split": "validation", "test_access_count": 0, "references": hist}
    return document, groups, costs


def verify_reference_receipt(receipt_path, seed):
    """Authenticate the preflight receipt and both same-seed archive records before training."""
    path = Path(receipt_path)
    require(path.is_absolute(), "Expected an absolute historical preflight receipt path")
    document = read_json(path)
    require(document["stage"] == "1.1" and document["seeds"] == list(SEEDS)
            and document["split"] == "validation" and document["test_access_count"] == 0
            and document["data"] == input_metadata() and set(document["references"]) == set(ARCHIVES),
            f"Historical preflight receipt differs: {path}")
    orders = {}
    for arm, references in document["references"].items():
        require(set(references) == {str(value) for value in SEEDS}, f"Incomplete five-seed archive: {arm}")
        record, _, _ = historical_run(arm, seed)
        require(record == references[str(seed)], f"Historical preflight receipt differs: {arm}/s{seed}")
        orders[arm] = dict(zip(EPOCHS, record["row_order_hashes"], strict=True))
    require(orders[WD] == orders[HG], f"Historical same-seed row orders differ: s{seed}")
    return dict(reference_hash=digest(document), order_hashes=orders[WD],
                wd_init_hash=document["references"][WD][str(seed)]["init_hash"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT / "reference_manifest.json")
    args = parser.parse_args()
    document, _, _ = preflight()
    write_json(args.output, document)
    print(f"Verified {len(ARCHIVES) * len(SEEDS)} historical trajectories at {args.output}", flush=True)


if __name__ == "__main__":
    main()
