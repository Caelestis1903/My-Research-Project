"""The single command surface for the approved CCT study."""

import argparse
import math
import os
from pathlib import Path
import platform
import sys
import subprocess
from time import perf_counter

from experiments.conditional_history_shared_update_20261122.protocol import read, sha, write

from .protocol import (ARTIFACTS, FORMAL_SEEDS, M3OE, PLAN, PYTHON, REPORT, ROOT, STUDY, RunSpec,
                       audit_sources, digest, execution_id, execution_source, load_plan, resolve_config)


def _argv_parser():
    parser = argparse.ArgumentParser(prog=f"python -m experiments.{STUDY}.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--plan", type=Path, default=PLAN)
    audit.add_argument("--output", type=Path, default=ARTIFACTS)

    check = sub.add_parser("check")
    check.add_argument("--unit-only", action="store_true")
    check.add_argument("--throughput-only", action="store_true")
    check.add_argument("--method", choices=("C00", "C05", "M03", "G00", "C03", "B01", "B02"))
    check.add_argument("--dataset", choices=("movielens", "kuairand"))
    check.add_argument("--seed", type=int, choices=FORMAL_SEEDS, default=2022)
    check.add_argument("--train-epochs", type=int, choices=(1,))
    check.add_argument("--validation-only", action="store_true")
    check.add_argument("--plan", type=Path, default=PLAN)
    check.add_argument("--artifacts", type=Path, default=ARTIFACTS)

    roster = sub.add_parser("roster")
    roster.add_argument("--plan", type=Path, default=PLAN)
    roster.add_argument("--mode", choices=("dev", "formal"), required=True)
    roster.add_argument("--output", type=Path, required=True)

    run = sub.add_parser("run")
    run.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    run.add_argument("--roster", type=Path)
    run.add_argument("--supervised", action="store_true")
    run.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)

    hpo = sub.add_parser("select-hparams")
    hpo.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    hpo.add_argument("--plan", type=Path, default=PLAN)

    analysis = sub.add_parser("analyze")
    analysis.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    analysis.add_argument("--split", choices=("validation",), required=True)
    analysis.add_argument("--output", type=Path, default=REPORT)
    analysis.add_argument("--plan", type=Path, default=PLAN)
    analysis.add_argument("--freeze", action="store_true")

    test = sub.add_parser("evaluate-test")
    for flag in ("roster", "freeze", "authorization"):
        test.add_argument(f"--{flag}", type=Path, required=True)
    test.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    test.add_argument("--output", type=Path, default=REPORT)
    return parser


def _audit(plan, artifacts):
    import torch

    from experiments.conditional_information_momentum_20261102_v3 import protocol as v3
    from experiments.three_directions_20261128.scheduler import gpu_sample, host_memory

    from .data import load_train_validation, prepare_train_validation_cache
    from .runner import make_model, model_manifest
    from .projection import FixedSignProjector, ProjectionSchema

    artifacts.mkdir(parents=True, exist_ok=True)
    raw = audit_sources(plan, artifacts)
    runtime = dict(python=platform.python_version(), executable=sys.executable, torch=str(torch.__version__),
                   cuda=torch.version.cuda, has_cuda=torch.cuda.is_available(), host=host_memory(),
                   requirements_sha256=sha(ROOT / "requirements-phase0-3.lock"))
    if (Path(sys.executable).resolve() != Path(PYTHON).resolve() or runtime["python"] != "3.13.5"
            or runtime["torch"] != "2.9.0+cu126" or runtime["cuda"] != "12.6" or not runtime["has_cuda"]):
        raise ValueError(f"Unreviewed runtime {runtime}")
    raw["runtime"] = dict(runtime, gpu=gpu_sample())
    write(artifacts / "SOURCE_AUDIT.json", raw)
    audit = prepare_train_validation_cache(plan, artifacts)
    protocol, matrix, _, _ = load_plan(plan)
    core = {arm["id"]: arm for arm in matrix["core"]}
    manifests, projections = {}, {}
    include_baseline = (artifacts / "BASELINE_CONFIG_FREEZE.json").exists()
    device = torch.device("cpu")
    for dataset in protocol["datasets"]:
        bundle = load_train_validation(dataset, artifacts / "DATA_AUDIT.json", plan=plan)
        schema = ProjectionSchema.from_features(bundle.features)
        projections[dataset] = {"schema_hash": schema.schema_hash, "training_seed_projection": {}}
        audit["datasets"][dataset]["schema_hash"] = schema.schema_hash
        for seed in FORMAL_SEEDS:
            projector = FixedSignProjector(schema, dataset, seed, 64, 0)
            projections[dataset]["training_seed_projection"][str(seed)] = projector.state_dict()
        models = [core["C00"]]
        if include_baseline:
            from .baselines import baseline_config

            models.extend((core["B01"], core["B02"]))
            models.extend(row for row in matrix["conditional"] if row["id"] == "X00")
        manifests[dataset] = {}
        for arm in models:
            backbone = arm["backbone"]
            baseline = baseline_config(arm["id"] if arm["id"] != "X00" else "MMoE", dataset) if backbone != M3OE else None
            config = resolve_config(protocol, arm, dataset, baseline=baseline)
            model_hashes = {}
            for seed in FORMAL_SEEDS:
                v3.setup(seed, device)
                model = make_model(bundle, dict(config, seed=seed), device)
                parameter_manifest = model_manifest(model, bundle)
                model_hashes[str(seed)] = v3.state_digest(model.state_dict())
                del model
            manifests[dataset][backbone] = dict(parameters=parameter_manifest,
                                                manifest_hash=digest(parameter_manifest),
                                                initial_model_hashes=model_hashes)
    write(artifacts / "DATA_AUDIT.json", audit)
    write(artifacts / "PARAMETER_MANIFEST.json", dict(study_id=STUDY, datasets=manifests, test_accesses=0))
    write(artifacts / "RNG_MANIFEST.json", dict(
        study_id=STUDY, python_numpy_torch_seed="training_seed", loader_cpu_seed="seed+11000",
        projection=projections, pair=protocol["cct"]["pairs"], gaussian=protocol["gaussian"],
        isolated_streams=["CCT-SHUFFLE-v1", "CCT-BALANCED-BANK-v1", "CCT-REPLAY-v1", "CCT-DIAG-v1"],
        restore_order="construct,load_all_states,restore_rng,next_operation", test_accesses=0))
    return dict(status="AUDIT_COMPLETE", datasets=list(audit["datasets"]), test_accesses=0)


def _checks(args):
    from .runner import complete_run
    from .supervisor import stop_status, supervise

    artifacts = args.artifacts
    evidence = artifacts / "CHECK_RESULTS.json"
    source = (execution_source(artifacts, args.plan)["source_hash"]
              if (artifacts / "SOURCE_AUDIT.json").exists() else None)
    result = read(evidence) if evidence.exists() else {}
    if "source_hash" not in result or result["source_hash"] != source:
        result = dict(study_id=STUDY, source_hash=source, unit_passed=False, validation_only={}, test_accesses=0)
    if args.unit_only:
        if args.dataset or args.train_epochs or args.validation_only or args.throughput_only or args.method:
            raise ValueError("Unit checks use the synthetic fixtures only")
        cmd = [PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               str(ROOT / "experiments" / STUDY / "tests")]
        run = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        result.update(unit_passed=run.returncode == 0, unit_command=cmd, unit_output=run.stdout)
        write(evidence, result)
        return result
    if args.throughput_only:
        if not (args.dataset and args.method and args.validation_only) or args.train_epochs is not None:
            raise ValueError("Throughput check requires --dataset, --method and --validation-only")
        if not result["unit_passed"]:
            raise ValueError("Run current unit checks before a reviewed throughput check")
        return _check_throughput(args)
    if not (args.dataset and args.train_epochs == 1 and args.validation_only) or args.method:
        raise ValueError("Smoke requires --dataset, --train-epochs 1 and --validation-only")
    if not result["unit_passed"]:
        raise ValueError("Run current unit checks before the reviewed one-epoch smoke")
    if stopped := stop_status(artifacts):
        return stopped
    protocol, matrix, _, _ = load_plan(args.plan)
    data = read(artifacts / "DATA_AUDIT.json")["datasets"][args.dataset]
    manifest = read(artifacts / "PARAMETER_MANIFEST.json")["datasets"][args.dataset][M3OE]
    jobs = []
    for arm in matrix["core"]:
        if arm["id"] not in ("C00", "C02", "C05"):
            continue
        values = {} if arm["id"] == "C00" else dict(alpha_pair=.05)
        if arm["id"] == "C05":
            values["lambda_cct"] = .2
        config = resolve_config(protocol, arm, args.dataset, values, epochs=1)
        spec = RunSpec.make(arm, "check", args.dataset, args.seed, config, source, data, manifest["manifest_hash"])
        jobs.append(dict(spec=spec.record(), directory=spec.directory))
    outcome = supervise(artifacts, jobs, args.plan, recheck=True)
    records, traces = [], {}
    for job in jobs:
        completed = complete_run(artifacts, job)
        if completed is None:
            records.append(dict(method_id=job["spec"]["method_id"], status="PENDING_OR_FAILED"))
            continue
        epoch = completed["curve"][0]
        planned = protocol["datasets"][args.dataset]
        steps = planned["steps_per_epoch"]
        method = job["spec"]["method_id"]
        train_rows, val_rows = planned["train_rows"], planned["validation_rows"]
        if (epoch["rows"] != train_rows or epoch["global_step"] != steps or epoch["resources"]["steps"] != steps
                or any(cost["rows"] != val_rows for cost in epoch["validation_cost"].values())
                or any(not math.isfinite(epoch[key]) for key in ("loss", "real_loss"))):
            raise ValueError("Review smoke lacks the complete natural Train and Validation epoch")
        logs = (artifacts / job["directory"] / epoch["step_log"]).read_text().splitlines()
        import json

        trace = [json.loads(line) for line in logs]
        if len(trace) != steps or trace[-1]["rows"] != train_rows - (steps - 1) * 40960:
            raise ValueError("Review smoke step log differs from the natural tail batch")
        traces[method] = trace
        l2 = completed["selected_prestep_l2"]
        if method == "C00" and (completed.get("clean_parity") or {}).get("status") != "PASS":
            raise ValueError("C00 smoke requires the independently replayed pinned Clean reference")
        if method == "C05":
            clocks = {}
            for tick in trace:
                for cell, event in tick["diagnostics"]["history_events"].items():
                    old = clocks.get(cell, 0)
                    if (event["old_clock"], event["new_clock"]) != (old, old + 1):
                        raise ValueError("CCT smoke history advances outside the valid event clock")
                    clocks[cell] = old + 1
            if set(clocks) != set(map(str, range(6))) or min(clocks.values()) < 2:
                raise ValueError("CCT smoke needs at least two valid events per history clock")
            coefficient = max((cell["rms_a"] for tick in trace for cell in tick["diagnostics"]["cells"].values()),
                              default=0.0)
            if coefficient <= 0 or not l2 or not any(
                row["diagnostics"].get("on_matches_actual")
                and row["diagnostics"].get("marginal_update_norm", 0.0) > 0.0 for row in l2
            ):
                raise ValueError("CCT smoke requires detectable transport and selected ON replay identity")
        records.append(dict(method_id=method, status="PASS", steps=steps, train_rows=train_rows,
                            validation_rows=val_rows, natural_tail=trace[-1]["rows"],
                            selected=completed["selected"], compact=completed["compact"], l2=l2,
                            clean_parity=completed.get("clean_parity")))
    recovery, same_pairs = None, False
    if len(traces) == len(jobs):
        def pair_keys(trace):
            return [(tick["row_id_hash"], {cell: entry["pair_hash"] for cell, entry in
                                          tick["diagnostics"]["cells"].items()}) for tick in trace]

        same_pairs = pair_keys(traces["C02"]) == pair_keys(traces["C05"])
        if not same_pairs:
            raise ValueError("Strict PAIR and CCT executed different batch or ordered pair IDs")
        cct = next(job for job in jobs if job["spec"]["method_id"] == "C05")
        recovery = _check_trained_recovery(args, cct, supervise)
    result["validation_only"][args.dataset] = dict(
        status="PASS" if same_pairs and recovery and recovery["status"] == "PASS" else "PAUSED",
        runner=outcome, methods=records, same_ordered_pairs=same_pairs,
        trained_recovery=recovery, seed=args.seed, test_accesses=0)
    write(evidence, result)
    return result


def _check_trained_recovery(args, cct, supervise):
    runs = {}
    for phase in ("reference", "checkpoint", "resume"):
        branch = "reference" if phase == "reference" else "restart"
        directory = f"recovery_checks/{cct['directory']}/{branch}"
        job = dict(cct, directory=directory, recovery_smoke=phase)
        outcome = supervise(args.artifacts, [job], args.plan, recheck=True)
        receipt = outcome.get("results", {}).get(cct["spec"]["run_id"], {})
        expected = "RECOVERY_CHECKPOINT" if phase == "checkpoint" else "RECOVERY_CHECK_COMPLETE"
        if receipt.get("status") != expected:
            return dict(status="PAUSED", phase=phase, outcome=outcome)
        runs[phase] = receipt
    reference, checkpoint, resumed = (runs[key] for key in ("reference", "checkpoint", "resume"))
    if (resumed["exited_writer"] != checkpoint["writer"] or resumed["writer"] == checkpoint["writer"]
            or resumed["checkpoint"] != checkpoint["checkpoint"]
            or any(resumed[key] != reference[key] for key in ("trace", "state_hash", "selectors", "log_count"))):
        raise ValueError("Step 5–12 trained named RAM replay differs from the uninterrupted reference")
    return dict(status="PASS", step5_writer=checkpoint["writer"], resumed_writer=resumed["writer"],
                checkpoint=checkpoint["checkpoint"], step12_state_hash=resumed["state_hash"],
                trace_hash=digest(resumed["trace"]), test_accesses=0)


def _check_throughput(args):
    from .supervisor import supervise

    protocol, matrix, _, _ = load_plan(args.plan)
    arm = next(row for row in matrix["core"] if row["id"] == args.method)
    backbone = arm["backbone"]
    external = backbone != M3OE
    baseline = None
    if external:
        from .baselines import baseline_config

        baseline = baseline_config(args.method, args.dataset)
    settings = dict(alpha_pair=.05, lambda_cct=.2) if args.method in ("C05", "M03", "G00") else {}
    config = resolve_config(protocol, arm, args.dataset, settings, epochs=1, baseline=baseline)
    source = execution_source(args.artifacts, args.plan, scope="external" if external else "cct")
    data = read(args.artifacts / "DATA_AUDIT.json")["datasets"][args.dataset]
    manifest = read(args.artifacts / "PARAMETER_MANIFEST.json")["datasets"][args.dataset][backbone]
    spec = RunSpec.make(arm, "check", args.dataset, args.seed, config, source["source_hash"], data,
                        manifest["manifest_hash"])
    job = dict(spec=spec.record(), directory=f"throughput/{spec.directory}", throughput_batches=3)
    return supervise(args.artifacts, [job], args.plan, recheck=True)


def main(argv=None):
    parser = _argv_parser()
    args = parser.parse_args(argv)
    command = args.command
    started = perf_counter()
    if command == "audit":
        result = _audit(args.plan, args.output)
    elif command == "check":
        result = _checks(args)
        if args.unit_only and not result["unit_passed"]:
            print(result["unit_output"], end="")
            return 1
    elif command == "roster":
        from .selection import roster

        payload = roster(args.plan, args.mode, args.output)
        result = dict(status="ROSTER_WRITTEN", jobs=len(payload["jobs"]), pending=len(payload["pending"]))
    elif command == "run":
        from .selection import physical_job, read_roster
        from .supervisor import supervise, worker_child

        if args._worker:
            return worker_child(args.artifacts.resolve(), args._worker)
        if not args.roster or not args.supervised:
            parser.error("run requires a frozen --roster and foreground --supervised")
        payload = read_roster(args.roster)
        index = read(args.artifacts / "RUN_INDEX.json")
        for job in payload["jobs"]:
            physical = job["physical_spec"]
            if index[execution_id(job)] != dict(directory=job["directory"], spec=physical):
                raise ValueError("Roster entry differs from its registered execution owner")
            if "numeric_owner" in job and index[physical["run_id"]] != job["numeric_owner"]:
                raise ValueError("Roster evidence differs from its registered numerical donor")
        result = supervise(args.artifacts, [physical_job(job) for job in payload["jobs"]], payload["plan"])
    elif command == "select-hparams":
        from .selection import select_hparams

        select_hparams(args.artifacts, args.plan)
        result = dict(status="DEVELOPMENT_SELECTION_UPDATED")
    elif command == "analyze":
        from .reporting import analyze

        result = analyze(args.artifacts, args.output, args.plan, freeze=args.freeze)
    elif command == "evaluate-test":
        from .reporting import evaluate_test

        result = evaluate_test(args.artifacts, args.roster, args.freeze, args.authorization, args.output)
    print(dict(command=command, seconds=round(perf_counter() - started, 3),
               status=result.get("status", "CHECK_RESULTS_WRITTEN")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
