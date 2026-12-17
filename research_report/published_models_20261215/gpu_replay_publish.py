"""Decide MGOE 2026 reuse and assemble an offline EXP088 CUDA publication."""

import argparse
import csv
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import tables


HISTORY = "ab874036811669f5aac74d7270394a726f735d23"
RAW = Path("research_report/published_models_20261215/raw")
FREEZE = "CONFIGURATION_FROZEN.json"
MGOE_GROUP = Path(*tables.ORIGINAL_2026_KEY[:2])
MGOE_APPROVED_SELECTION = MGOE_GROUP / "seed_2022_attempts/run_m0sgyxtu/SELECTION_FROZEN.json"
MGOE_APPROVED_SELECTION_SHA256 = "ed5d468e7edd3ec503e24ec67130c2237fd75279c21cb6b2ccac6597c8b3db0b"
REPLAY_GROUPS = {
    ("MGOE", "movielens"), ("MGOE", "kuairand"), ("MMFI", "movielens"),
    ("MPT-Rec", "movielens"), ("MPT-Rec", "kuairand"),
    ("STEM", "movielens"), ("STEM", "kuairand"),
}
MODELS = tables.selected_models(tables.EXTRA_ROUTING)
KEYS = {(model, dataset, seed) for model in MODELS for dataset in tables.DATASETS for seed in tables.SEEDS}
REPLACEMENTS = {key for key in KEYS if key[:2] in REPLAY_GROUPS} - {tables.ORIGINAL_2026_KEY}
RETAINED = KEYS - REPLACEMENTS - {tables.ORIGINAL_2026_KEY}


def archive_history(directory, paths):
    with TemporaryFile() as buffer:
        subprocess.run(["git", "--no-replace-objects", "-C", str(tables.HERE.parents[1]),
                        "archive", HISTORY, "--", *map(str, paths)], stdout=buffer, check=True)
        buffer.seek(0)
        with tarfile.open(fileobj=buffer) as archive:
            archive.extractall(directory, filter="data")


def data_identity(dataset):
    identity = tables.read_json(tables.POPULATION_PATH)["datasets"][dataset]
    return {field: identity[field] for field in tables.IDENTITY_FIELDS}


def result_path(raw, key):
    model, dataset, seed = key
    return raw / model / dataset / f"seed_{seed}.json"


def attempt_path(path, result):
    suffix = Path(result["attempt"])
    storage = f"{path.stem}_attempts"
    tables.require(suffix.parent.name == storage and suffix.name.startswith("run_"),
                   f"{path}: wrong attempt directory")
    return path.parent / storage / suffix.name


def check_replay_backend(path, result):
    hardware = result["backend"]
    command = result["command"]
    device_option = command.index("--device") if "--device" in command else len(command)
    tables.require(hardware["device"] == "cuda:0" and hardware["precision"] == "float32"
                   and command[device_option + 1:device_option + 2] == ["cuda:0"],
                   f"{path}: expected explicit cuda:0 and float32")
    events = attempt_path(path, result) / "events.jsonl"
    with events.open() as stream:
        start = json.loads(stream.readline())
    tables.require(start["event"] == "start" and start["seed"] == result["seed"]
                   and start["hardware"] == hardware and start["command"] == command,
                   f"{events}: start does not match the CUDA completion")


def decide(replay_raw, historical_raw):
    model, dataset, seed = tables.ORIGINAL_2026_KEY
    identity = data_identity(dataset)
    new_path = replay_raw / MGOE_GROUP / FREEZE
    new, new_sha = tables.read_matrix(new_path, model, dataset, identity)
    new_2022 = result_path(replay_raw, (model, dataset, tables.SEEDS[0]))
    check_replay_backend(new_2022, tables.read_json(new_2022))
    tables.read_seed(new_2022, model, dataset, tables.SEEDS[0], new, new_sha,
                     {}, replay_raw, test_only=True, require_cuda=True)

    old_path = historical_raw / MGOE_GROUP / FREEZE
    decision = dict(
        model=model, dataset=dataset, seed=seed, historical_commit=HISTORY, action="RERUN",
        new_configuration_sha256=new_sha, new_selected_lr=new["selected_lr"],
        historical_configuration_sha256=None, historical_selected_lr=None, matrix_entry_equal=None,
    )
    try:
        if old_path.is_file():
            decision["historical_configuration_sha256"] = tables.sha(old_path)
        old, _ = tables.read_original_2026(old_path, identity)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = str(exc).replace(str(historical_raw), RAW.as_posix())
        decision["reason"] = f"historical receipt verification failed: {reason}"
        return decision
    decision.update(historical_selected_lr=old["selected_lr"],
                    matrix_entry_equal=tables.original_2026_equivalent(new, old))
    if new["selected_lr"] != 0.005 or old["selected_lr"] != 0.005:
        decision["reason"] = "the CUDA Validation LR winner must equal the historical LR 0.005"
    elif not decision["matrix_entry_equal"]:
        decision["reason"] = "the 2026 matrix entries differ"
    else:
        decision.update(action="REUSE", reason="the 2026 matrix entry and the Validation LR winner match")
    return decision


def require_historical_matrix(historical_raw, costs_path):
    with costs_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    devices = {(row["model"], row["dataset"], int(row["seed"])): row["device"] for row in rows}
    tables.require(len(rows) == len(KEYS) == len(devices) and devices.keys() == KEYS,
                   f"{costs_path}: expected 70 distinct historical keys")
    for key, device in devices.items():
        path = result_path(historical_raw, key)
        if key != tables.ORIGINAL_2026_KEY:
            tables.require(tables.read_json(path)["backend"]["device"] == device,
                           f"{path}: disagrees with historical cost backend")
        tables.require(device == "cpu" if key in REPLACEMENTS else tables.cuda_device(device),
                       f"{path}: historical device does not match the approved replacement matrix")


def copy_receipt(source, target):
    tables.require(source.is_file() and not source.is_symlink(), f"{source}: expected a receipt file")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    file_sha = tables.sha(source)
    tables.require(tables.sha(target) == file_sha, f"{target}: copied receipt differs")
    return file_sha


def copy_seed(source_raw, target_raw, key, *, replay):
    source = result_path(source_raw, key)
    result = tables.read_json(source)
    official_attempt = attempt_path(source, result)
    storage = official_attempt.parent
    tables.require(list(storage.glob("run_*/TEST_AUTHORIZED.json"))
                   == [official_attempt / "TEST_AUTHORIZED.json"],
                   f"{storage}: expected one official Test authorization")
    if replay:
        check_replay_backend(source, result)
    attempts = sorted(storage.glob("run_*")) if replay else [official_attempt]
    files = [source]
    for attempt in attempts:
        tables.require(attempt.is_dir() and not attempt.is_symlink(),
                       f"{attempt}: expected a receipt directory")
        files.extend(attempt / name for name in tables.ATTEMPT_RECEIPTS if (attempt / name).is_file())
    return {relative.as_posix(): copy_receipt(source_raw / relative, target_raw / relative)
            for relative in (path.relative_to(source_raw) for path in files)}


def write_raw_metrics(raw):
    rows = []
    for key in sorted(KEYS):
        source = result_path(raw, key)
        result = tables.read_json(source)
        fit = result["fit"]
        identity = dict(model=key[0], dataset=key[1], seed=key[2], device=result["backend"]["device"],
                        initial_lr=fit["lr"], selected_epoch=fit["best_epoch"], last_epoch=fit["last_epoch"],
                        stop_reason=fit["stop_reason"], source=source.relative_to(raw).as_posix())
        for split, metrics in (("validation", fit["validation"]), ("test", result["test"]["metrics"])):
            for scope in tables.REGIONS:
                count, positive = metrics.get(f"{scope}_count"), metrics.get(f"{scope}_positive")
                rows.append(dict(**identity, split=split, scope=scope, auc=metrics[f"{scope}_auc"],
                                 logloss=metrics[f"{scope}_logloss"], count=count, positive=positive,
                                 negative=count - positive if count is not None else None))
    tables.write_csv(raw / "seed_metrics.csv", rows)


def write_record(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def assemble(replay_raw, staging, endpoints):
    official = [tables.HERE / name for name in ("raw", "tables", "final")]
    tables.require(not staging.exists() and not staging.is_relative_to(replay_raw)
                   and not any(staging.is_relative_to(path) for path in official),
                   f"{staging}: expected a fresh staging directory outside the input and official results")
    with TemporaryDirectory(prefix=".gpu-replay-", dir=staging.parent) as temporary:
        work = Path(temporary)
        previous_costs = RAW.parent / "tables/seed_cost.csv"
        archive_history(work, [*(RAW / model for model in MODELS), RAW / "configs",
                               RAW / "resources/exp068", RAW / "resources/exp068_costs.csv",
                               RAW / "resources/exp068_costs_receipt.txt", previous_costs])
        historical_raw = work / RAW
        require_historical_matrix(historical_raw, work / previous_costs)
        decision = decide(replay_raw, historical_raw)
        reuse = decision["action"] == "REUSE"
        special = tables.ORIGINAL_2026_KEY
        if reuse:
            current = result_path(replay_raw, special)
            tables.require(not current.exists()
                           and not any(current.parent.glob("seed_2026_attempts/run_*/TEST_AUTHORIZED.json")),
                           f"{current}: unexpected replay completion or Test authorization for reused 2026")

        staged = work / "publication"
        raw = staged / "raw"
        shutil.copytree(historical_raw / "configs", raw / "configs")
        shutil.copytree(historical_raw / "resources", raw / "resources")
        freezes = {}
        for model, dataset in sorted({key[:2] for key in KEYS}):
            relative = Path(model, dataset, FREEZE)
            if (model, dataset) in REPLAY_GROUPS:
                if relative.parent == MGOE_GROUP:
                    approved = historical_raw / MGOE_APPROVED_SELECTION
                    tables.require(tables.sha(approved) == MGOE_APPROVED_SELECTION_SHA256,
                                   f"{approved}: approved historical selection byte identity mismatch")
                    old = tables.read_json(approved)["matrix_entry"]
                else:
                    old = tables.read_json(historical_raw / relative)
                new, _ = tables.read_matrix(replay_raw / relative, model, dataset, data_identity(dataset))
                fields = ("routing", "protocol", "config", "source_sha256", "data_identity", "graph_source_receipt")
                tables.require(all(tables.digest(new[field]) == tables.digest(old[field]) for field in fields),
                               f"{relative}: frozen replay inputs differ from the approved historical inputs")
                source_raw = replay_raw
            else:
                source_raw = historical_raw
            freezes[relative.as_posix()] = copy_receipt(source_raw / relative, raw / relative)
        if reuse:
            relative = MGOE_GROUP / tables.ORIGINAL_2026_CONFIGURATION
            freezes[relative.as_posix()] = copy_receipt(historical_raw / MGOE_GROUP / FREEZE, raw / relative)

        receipts = {}
        for key in sorted(KEYS):
            replay = key in REPLACEMENTS or (key == special and not reuse)
            source_raw = replay_raw if replay else historical_raw
            digests = copy_seed(source_raw, raw, key, replay=replay)
            previous = result_path(historical_raw, key)
            previous_sha = tables.sha(previous) if previous.is_file() else None
            official_path = result_path(raw, key).relative_to(raw).as_posix()
            tables.require(not replay or digests[official_path] != previous_sha,
                           f"{official_path}: expected a new CUDA completion")
            receipts[official_path] = dict(origin="cuda_replay" if replay else HISTORY,
                                           historical_result_sha256=previous_sha, files=digests)

        options = dict(include_extra=tables.EXTRA_ROUTING, require_cuda=True)
        tables.build_tables(raw, endpoints, staged / "tables", **options)
        tables.build_final(raw, endpoints, staged / "final", **options)
        write_raw_metrics(raw)
        write_record(raw / "resources/gpu_replay_mgoe_kuairand_2026_decision.json", decision)
        write_record(raw / "resources/gpu_replay_publication.json", dict(
            historical_commit=HISTORY, exp068_commit=tables.EXP068_COMMIT, exp068_blob=tables.EXP068_BLOB,
            cpu_replacements=len(REPLACEMENTS), retained_cuda=len(RETAINED), total_cuda=len(KEYS),
            mgoe_kuairand_2026=decision["action"], freezes=freezes, official_receipts=receipts,
        ))
        tables.require(not staging.exists(), f"{staging}: staging directory already exists")
        staged.rename(staging)
    print(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    decision = subcommands.add_parser("decide")
    publication = subcommands.add_parser("assemble")
    for command in (decision, publication):
        command.add_argument("--replay-raw", required=True, type=Path)
    publication.add_argument("--staging-dir", required=True, type=Path)
    publication.add_argument("--exp068-endpoints", required=True, type=Path)
    args = parser.parse_args()
    try:
        replay_raw = args.replay_raw.resolve()
        if args.action == "decide":
            with TemporaryDirectory(prefix="exp088-history-") as temporary:
                work = Path(temporary)
                archive_history(work, [RAW / MGOE_GROUP])
                print(json.dumps(decide(replay_raw, work / RAW), indent=2))
        else:
            assemble(replay_raw, args.staging_dir.resolve(), args.exp068_endpoints.resolve())
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
