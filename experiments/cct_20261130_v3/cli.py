"""The single command surface for the CCT study."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from experiments.conditional_history_shared_update_20261122.protocol import read, write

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
    check.add_argument("--dataset", choices=("movielens", "kuairand"))
    check.add_argument("--seed", type=int, choices=FORMAL_SEEDS, default=2022)
    check.add_argument("--train-epochs", type=int, choices=(1,))
    check.add_argument("--validation-only", action="store_true")
    check.add_argument("--plan", type=Path, default=PLAN)
    check.add_argument("--artifacts", type=Path, default=ARTIFACTS)

    roster = sub.add_parser("roster")
    roster.add_argument("--plan", type=Path, default=PLAN)
    roster.add_argument("--mode", choices=("dev", "formal"), required=True)
    roster.add_argument("--through-stage", type=int, choices=range(2, 7), default=6)
    roster.add_argument("--output", type=Path, required=True)

    run = sub.add_parser("run")
    run.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    run.add_argument("--plan", type=Path, default=PLAN)
    run.add_argument("--roster", type=Path)
    run.add_argument("--supervised", action="store_true")
    run.add_argument("--advance", action="store_true")
    run.add_argument("--through-stage", type=int, choices=range(2, 7), default=2)
    run.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)

    hpo = sub.add_parser("select-hparams")
    hpo.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    hpo.add_argument("--plan", type=Path, default=PLAN)
    hpo.add_argument("--through-stage", type=int, choices=range(2, 7), default=6)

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
    from .projection import FixedSignProjector, ProjectionSchema
    from .runner import make_model, model_manifest

    artifacts.mkdir(parents=True, exist_ok=True)
    raw = audit_sources(plan, artifacts)
    runtime = dict(python=platform.python_version(), executable=sys.executable, torch=str(torch.__version__),
                   cuda=torch.version.cuda, has_cuda=torch.cuda.is_available(), host=host_memory())
    raw["runtime"] = dict(runtime, gpu=gpu_sample() if runtime["has_cuda"] else None)
    write(artifacts / "SOURCE_AUDIT.json", raw)
    audit = prepare_train_validation_cache(plan, artifacts)
    protocol, matrix, _, _ = load_plan(plan)
    core = {arm["id"]: arm for arm in matrix["core"]}
    manifests, projections = {}, {}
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
        try:
            from .baselines import baseline_config
            models.extend((core["B01"], core["B02"]))
            models.extend(row for row in matrix["conditional"] if row["id"] == "X00")
        except Exception:
            baseline_config = None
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
        isolated_streams=["CCT-SHUFFLE-v1", "CCT-REPLAY-v1"],
        restore_order="construct,load_all_states,restore_rng,next_operation", test_accesses=0))
    return dict(status="AUDIT_COMPLETE", datasets=list(audit["datasets"]), test_accesses=0)


def _checks(args):
    from .runner import complete_run
    from .supervisor import stop_status, supervise

    artifacts = args.artifacts
    evidence = artifacts / "CHECK_RESULTS.json"
    source = execution_source(artifacts, args.plan)["source_hash"]
    result = read(evidence) if evidence.exists() else {}
    if "source_hash" not in result or result["source_hash"] != source:
        result = dict(study_id=STUDY, source_hash=source, unit_passed=False, validation_only={}, test_accesses=0)
    if args.unit_only:
        if args.dataset or args.train_epochs or args.validation_only:
            raise ValueError("Unit checks use the synthetic fixtures only")
        cmd = [PYTHON, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               str(ROOT / "experiments" / STUDY / "tests")]
        run = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        result.update(unit_passed=run.returncode == 0, unit_command=cmd, unit_output=run.stdout)
        write(evidence, result)
        return result
    if not (args.dataset and args.train_epochs == 1 and args.validation_only):
        raise ValueError("Smoke requires --dataset, --train-epochs 1 and --validation-only")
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
    outcome = supervise(artifacts, jobs, args.plan)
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
            raise ValueError("Smoke lacks the complete natural Train and Validation epoch")
        logs = (artifacts / job["directory"] / epoch["step_log"]).read_text().splitlines()
        trace = [json.loads(line) for line in logs]
        if len(trace) != steps or trace[-1]["rows"] != train_rows - (steps - 1) * 40960:
            raise ValueError("Smoke step log differs from the natural tail batch")
        traces[method] = trace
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
            if coefficient <= 0:
                raise ValueError("CCT smoke requires detectable transport coefficients")
        records.append(dict(method_id=method, status="PASS", steps=steps, train_rows=train_rows,
                            validation_rows=val_rows, natural_tail=trace[-1]["rows"],
                            selected=completed["selected"], compact=completed["compact"]))
    same_pairs = False
    if len(traces) == len(jobs):
        def pair_keys(trace):
            return [(tick["row_id_hash"], {cell: entry["pair_hash"] for cell, entry in
                                          tick["diagnostics"]["cells"].items()}) for tick in trace]

        same_pairs = pair_keys(traces["C02"]) == pair_keys(traces["C05"])
        if not same_pairs:
            raise ValueError("Strict PAIR and CCT executed different batch or ordered pair IDs")
    result["validation_only"][args.dataset] = dict(
        status="PASS" if same_pairs else "PAUSED",
        runner=outcome, methods=records, same_ordered_pairs=same_pairs,
        seed=args.seed, test_accesses=0)
    write(evidence, result)
    return result


def _required_stage_groups(plan, stage):
    protocol, matrix, _, _ = load_plan(plan)
    required = set()
    for arm in matrix["core"]:
        if arm["stage"] == stage:
            required.update((dataset, arm["id"], arm["role"])
                            for dataset in arm.get("datasets", protocol["datasets"]))
    if stage == 3:
        for arm in matrix["competitive"]:
            if arm["stage"] == stage:
                required.update((dataset, arm["method_id"], arm["role"])
                                for dataset in arm.get("datasets", protocol["datasets"]))
    return required


def _incomplete_jobs(artifacts, jobs, complete_run, physical_job):
    return [physical_job(job) for job in jobs if complete_run(artifacts, physical_job(job)) is None]


def _run_advance(args):
    from .runner import complete_run
    from .selection import (hpo_readiness, physical_job, roster, select_hparams, selection_identity)
    from .state import lock
    from .supervisor import supervise

    artifacts = args.artifacts.resolve()
    plan = args.plan.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)

    def run_incomplete(jobs, phase, stage):
        todo = _incomplete_jobs(artifacts, jobs, complete_run, physical_job)
        if not todo:
            return None
        outcome = supervise(artifacts, todo, plan)
        if outcome.get("status") != "COMPLETE_VALIDATION":
            return dict(outcome, phase=phase, stage=stage)
        missing = [job["required_spec"]["slot_id"] for job in todo
                   if complete_run(artifacts, job) is None]
        if missing:
            return dict(status="INCOMPLETE_REPORTED", phase=phase, stage=stage,
                        missing_slots=missing, supervisor=outcome)
        return outcome

    with lock(artifacts / "ADVANCE.lock", nonblocking=True):
        completed = []
        for stage in range(2, args.through_stage + 1):
            selection_stage = 2 if stage == 2 else (5 if stage >= 5 else 3)
            while True:
                readiness = hpo_readiness(artifacts, plan, selection_stage)
                if readiness["ready"]:
                    break
                select_hparams(artifacts, plan, through_stage=selection_stage)
                readiness = hpo_readiness(artifacts, plan, selection_stage)
                if readiness["ready"]:
                    break
                dev_payload = roster(plan, "dev", artifacts / "DEV_ROSTER.json",
                                     through_stage=selection_stage)
                dev_jobs = [job for job in dev_payload["jobs"]
                            if job["spec"]["stage"] <= selection_stage]
                outcome = run_incomplete(dev_jobs, "development", stage)
                if outcome is not None and outcome.get("status") != "COMPLETE_VALIDATION":
                    return outcome
                if outcome is None:
                    return dict(status="WAITING_SELECTION" if any(
                        "refinement" in item for item in readiness["missing"]
                    ) else "NO_PROGRESS", phase="development", stage=stage,
                                missing=readiness["missing"], roster=str(artifacts / "DEV_ROSTER.json"))
                select_hparams(artifacts, plan, through_stage=selection_stage)

            formal_payload = roster(plan, "formal", artifacts / "FORMAL_ROSTER.json",
                                    through_stage=stage)
            stage_jobs = [job for job in formal_payload["jobs"] if job["spec"]["stage"] == stage]
            required = _required_stage_groups(plan, stage)
            groups = {}
            for job in stage_jobs:
                spec = job["spec"]
                groups.setdefault((spec["dataset"], spec["method_id"], spec["role"]), []).append(spec)
            missing_groups = []
            for key in sorted(required):
                rows = groups.get(key, [])
                if (len(rows) != len(FORMAL_SEEDS)
                        or {row["seed"] for row in rows} != set(FORMAL_SEEDS)
                        or len({digest(row["config"]) for row in rows}) != 1):
                    missing_groups.append(dict(dataset=key[0], method_id=key[1], role=key[2]))
            if missing_groups:
                return dict(status="INCOMPLETE_ROSTER", stage=stage, missing_groups=missing_groups,
                            roster=str(artifacts / "FORMAL_ROSTER.json"))

            stage_pending = [item for item in formal_payload["pending"] if item.get("stage") == stage]
            blocking = [item for item in stage_pending
                        if item.get("status") not in ("WAITING_GATE", "NOT_TRIGGERED")]
            if blocking:
                return dict(status=blocking[0]["status"], stage=stage, pending=blocking,
                            roster=str(artifacts / "FORMAL_ROSTER.json"))
            if not stage_jobs:
                gate_wait = [item for item in stage_pending
                             if item.get("status") in ("WAITING_GATE", "NOT_TRIGGERED")]
                if gate_wait:
                    return dict(status="WAITING_GATE", stage=stage, pending=gate_wait,
                                roster=str(artifacts / "FORMAL_ROSTER.json"))
                return dict(status="EMPTY_STAGE", stage=stage,
                            roster=str(artifacts / "FORMAL_ROSTER.json"))

            outcome = run_incomplete(stage_jobs, "formal", stage)
            if outcome is not None and outcome.get("status") != "COMPLETE_VALIDATION":
                return outcome
            missing_slots = [job["spec"]["slot_id"] for job in stage_jobs
                             if complete_run(artifacts, physical_job(job)) is None]
            if missing_slots:
                return dict(status="INCOMPLETE_REPORTED", phase="formal", stage=stage,
                            missing_slots=missing_slots, roster=str(artifacts / "FORMAL_ROSTER.json"))
            completed.append(dict(stage=stage, status="COMPLETE_VALIDATION",
                                  logical_jobs=len(stage_jobs), required_groups=len(required)))
        return dict(status="COMPLETE_VALIDATION", through_stage=args.through_stage,
                    completed_stages=completed,
                    selection_hash=selection_identity(*load_plan(plan)[:2]))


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

        payload = roster(args.plan, args.mode, args.output, through_stage=args.through_stage)
        result = dict(status="ROSTER_WRITTEN", jobs=len(payload["jobs"]), pending=len(payload["pending"]))
    elif command == "run":
        from .selection import physical_job, read_roster, selection_identity
        from .supervisor import supervise, worker_child

        if args._worker:
            return worker_child(args.artifacts.resolve(), args._worker)
        if not args.supervised:
            parser.error("run requires foreground --supervised")
        if args.advance:
            if args.roster:
                parser.error("run --advance builds its own frozen rosters; omit --roster")
            result = _run_advance(args)
            print(json.dumps(dict(command=command, seconds=round(perf_counter() - started, 3), **result),
                             sort_keys=True, ensure_ascii=False))
            if result.get("status") == "COMPLETE_VALIDATION":
                return 0
            if result.get("status") in ("WAITING_GATE", "WAITING_SELECTION", "WAITING_DEPENDENCY",
                                         "WAITING_CONFIG", "PAUSED", "USER_STOPPED") and not result.get("failed"):
                return 2
            return 1
        if not args.roster:
            parser.error("manual run requires a frozen --roster; use --advance to supervise stages")
        if args.through_stage != 2:
            parser.error("--through-stage is available only with --advance")
        payload = read_roster(args.roster)
        plan = args.plan.resolve()
        if (Path(payload["plan"]).resolve() != plan
                or payload.get("source_hash") != execution_source(args.artifacts, plan)["source_hash"]):
            raise ValueError("Roster is stale for the current plan or training source")
        sources = {}
        for job in payload["jobs"]:
            scope = "cct" if job["spec"]["config"]["backbone"] == M3OE else "external"
            if scope not in sources:
                sources[scope] = execution_source(args.artifacts, plan, scope=scope)["source_hash"]
            if job["spec"]["source_hash"] != sources[scope]:
                raise ValueError("Roster contains a trajectory from a stale runtime source")
        index = read(args.artifacts / "RUN_INDEX.json")
        for job in payload["jobs"]:
            physical = job["physical_spec"]
            if index[execution_id(job)] != dict(directory=job["directory"], spec=physical):
                raise ValueError("Roster entry differs from its registered execution owner")
        result = supervise(args.artifacts, [physical_job(job) for job in payload["jobs"]], payload["plan"])
    elif command == "select-hparams":
        from .selection import select_hparams

        select_hparams(args.artifacts, args.plan, through_stage=args.through_stage)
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
