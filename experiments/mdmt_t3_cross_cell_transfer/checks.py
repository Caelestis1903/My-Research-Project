"""Small Train-only implementation fixtures, including exact zero-change steps."""
import argparse
import copy
import itertools
import json
import random
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from . import provenance as prov
from .provenance import V, p
from . import train as training
from .train import initialize, update_step
from .selector import Selector


def rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state().clone(),
                cuda=torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def exact(a, b, field):
    if isinstance(a, torch.Tensor):
        p.require(torch.equal(a, b), f"Parity differs: {field}")
    elif isinstance(a, np.ndarray):
        p.require(np.array_equal(a, b), f"Parity differs: {field}")
    elif isinstance(a, dict):
        p.require(a.keys() == b.keys(), f"Parity keys differ: {field}")
        for key in a:
            exact(a[key], b[key], f"{field}.{key}")
    elif isinstance(a, (list, tuple)):
        p.require(len(a) == len(b), f"Parity length differs: {field}")
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            exact(x, y, f"{field}.{index}")
    else:
        p.require(a == b, f"Parity differs: {field}")


def snapshot(model, optimizer, shadows, terms, device):
    return dict(losses=(terms.supervised.detach().clone(),
                        terms.consistency.detach().clone() if terms.consistency is not None else None,
                        terms.total.detach().clone()),
                gradients={name: param.grad.detach().clone() if param.grad is not None else None
                           for name, param in model.named_parameters()},
                optimizer=copy.deepcopy(optimizer.state_dict()),
                online=V.baseline.state_digest(model.state_dict()),
                fast=V.baseline.state_digest(shadows.fast.model.state_dict()),
                teacher=V.baseline.state_digest(shadows.teacher.model.state_dict()),
                modes={name: layer.training for name, layer in model.named_modules()},
                rng=rng_state(device))


def step_fixture(profile, device):
    _, config, bundle, model, optimizer, shadows, _ = initialize(profile, 2022, device)
    domain_rows = [np.flatnonzero(bundle.train_x[:, -1] == d)[:96] for d in range(3)]
    p.require(all(len(rows) == 96 for rows in domain_rows), "Fixture Train support differs")

    def batch(count, start=0):
        indices = np.concatenate([rows[start:start + count] for rows in domain_rows])
        x = torch.as_tensor(bundle.train_x[indices], device=device)
        y = torch.as_tensor(bundle.train_y[indices], device=device)
        return x, y, V.membership(x[:, -1])

    # One native clean step gives a nonzero Adam state. This is a fixture update on
    # 12 rows, not an experimental trajectory. All branches start from this state.
    x, y, masks = batch(4)
    model.train()
    update_step(model, optimizer, shadows, config, x, y, masks, 3, 2 * config["steps_per_epoch"] + 1, None)
    initial = copy.deepcopy(model.state_dict())
    initial_opt = copy.deepcopy(optimizer.state_dict())
    initial_fast = copy.deepcopy(shadows.fast.model.state_dict())
    initial_teacher = copy.deepcopy(shadows.teacher.model.state_dict())
    initial_rng = rng_state(device)

    def execution(epoch, count, selector, offset=1, start=0, expect_eligible=False):
        model.load_state_dict(initial)
        optimizer.load_state_dict(copy.deepcopy(initial_opt))
        shadows.fast.model.load_state_dict(initial_fast)
        shadows.teacher.model.load_state_dict(initial_teacher)
        model.train()
        restore_rng(initial_rng, device)
        x, y, masks = batch(count, start)
        step = (epoch - 1) * config["steps_per_epoch"] + offset
        terms, _ = update_step(model, optimizer, shadows, config, x, y, masks, epoch, step, selector)
        result = snapshot(model, optimizer, shadows, terms, device)
        if selector is not None:
            diagnostics = selector.end_epoch()
            p.require(all(row["actual_nonvat_rows"] == 0 for row in diagnostics["domains"]),
                      "Recovery fixture selected an alternative")
            if expect_eligible:
                p.require(set(diagnostics["variants"]) == set(prov.VARIANTS)
                          and all(v["eligible_steps"] == 1 for v in diagnostics["variants"].values()),
                          f"Force fixture did not score every eligible variant: {diagnostics['decisions']}")
        return result

    results = []
    # Native path, including early probability BCE where appropriate.
    for epoch in (1, 2, 3):
        clean = execution(epoch, 4, None)
        for variant in ("A0.5", "B0.5"):
            exact(clean, execution(epoch, 4, Selector(config, "HIST", variant)), f"{profile}/E{epoch}/{variant}")
        results.append(dict(epoch=epoch, check="clean", passed=True))
    for epoch in (4, 9):
        native = execution(epoch, 32, None, offset=9, start=64)
        primed = Selector(config, "HIST", "A0.5", force_vat=True)
        execution(epoch, 32, primed, offset=1, start=0)
        execution(epoch, 32, primed, offset=5, start=32)
        fallback = execution(epoch, 4, None)
        unscheduled = execution(epoch, 12, None, offset=2)
        for arm in prov.ARMS:
            for variant in ("A0.5", "B0.5"):
                forced = copy.deepcopy(primed)
                forced.arm = arm
                forced.variant = variant
                exact(native, execution(epoch, 32, forced, offset=9, start=64, expect_eligible=True),
                      f"{profile}/{epoch}/{arm}/{variant}/force")
                exact(fallback, execution(epoch, 4, Selector(config, arm, variant)),
                      f"{profile}/{epoch}/{arm}/{variant}/natural_fallback")
                exact(unscheduled, execution(epoch, 12, Selector(config, arm, variant), offset=2),
                      f"{profile}/{epoch}/{arm}/{variant}/unscheduled")
                results.append(dict(epoch=epoch, arm=arm, variant=variant, check="force/fallback/unscheduled",
                                    passed=True))
    return results


def parity(device, profiles=prov.PROFILES):
    if device.type == "cuda":
        prov.require_lease()
    else:
        p.require(device.type == "cpu" and not torch.cuda.is_initialized(), "CPU fixture must not initialize CUDA")
    output = {}
    for profile in profiles:
        output[profile] = step_fixture(profile, device)
    return dict(passed=True, device=str(device), profiles=output, saved_weights=0, test_access_count=0)


def rejected(call, reason):
    try:
        call()
    except (RuntimeError, ValueError) as exc:
        p.require(reason in str(exc), f"Incorrect rejection: {exc}")
    else:
        raise RuntimeError(f"Fixture unexpectedly admitted: {reason}")


def admission_checks():
    """Exercise real CLI admission and locks against isolated CPU-only receipts."""
    results = []
    with tempfile.TemporaryDirectory(dir=prov.TRACK / "tmp") as tmp:
        track = Path(tmp)
        state, output = track / "state", track / "output"
        state.mkdir()
        output.mkdir()
        source = "synthetic-package-hash"
        parity = dict(study_id=prov.STUDY, track_id=prov.TRACK_ID, stage="2A", source_hash=source,
                      parity_passed=True, action_gate_variant="B0.5", kr_runtime_feasible=True,
                      formal_launch_authorized=True, permitted_profiles=["ML_A00"], profiles={
                          profile: dict(complete=True, parity_passed=True, variants={
                              variant: dict(action_gate=variant == "B0.5" or variant == "B0.25")
                              for variant in prov.VARIANTS}) for profile in prov.PROFILES})
        roster = dict(study_id=prov.STUDY, track_id=prov.TRACK_ID, gate_passed=True, variant="B0.5",
                      source_hash=source, permitted_profiles=["ML_A00"],
                      keys=list(itertools.product(prov.PROFILES, prov.ARMS, prov.SEEDS)))

        def write_receipts(gate, registration):
            path = output / "parity_check.json"
            p.write_json(path, gate)
            p.write_json(state / "FORMAL_ROSTER.json", dict(registration, parity_sha256=prov.sha(path)))

        formal = ["train", "--profile", "ML_A00", "--mode", "formal", "--arm", "HIST", "--variant", "B0.5",
                  "--seed", "2022", "--output", str(output)]
        screening = ["train", "--profile", "ML_A00", "--mode", "force-vat", "--seed", "2022",
                     "--output", str(output)]

        def launch(argv):
            with mock.patch.object(sys, "argv", argv):
                return training.main()

        with (mock.patch.object(prov, "TRACK", track), mock.patch.object(prov, "source_hash", return_value=source),
              mock.patch.object(prov, "assert_runtime_environment"),
              mock.patch.object(prov, "stop_requested", return_value=None) as stop,
              mock.patch.object(prov, "require_lease", side_effect=AssertionError("Unexpected GPU lease")),
              mock.patch.object(prov, "device_for_lease", side_effect=AssertionError("Unexpected CUDA entry"))):
            write_receipts(parity, roster)
            prov.require_formal_roster("ML_A00", "HIST", 2022, "B0.5")
            for field, value in (("parity_passed", False), ("kr_runtime_feasible", False),
                                 ("formal_launch_authorized", False), ("stage", "2B"),
                                 ("source_hash", "different"), ("study_id", "different"),
                                 ("track_id", "different"), ("permitted_profiles", list(prov.PROFILES)),
                                 ("action_gate_variant", "A0.5")):
                write_receipts(dict(parity, **{field: value}), roster)
                rejected(lambda: launch(formal), "Screening receipt lacks positive")
                results.append(f"rejected_{field}")
            for reason in ("incomplete", "bad_boolean", "priority", "fails_one_profile"):
                gate = copy.deepcopy(parity)
                kr = gate["profiles"]["KR_R5"]
                if reason == "incomplete":
                    kr["complete"] = False
                elif reason == "bad_boolean":
                    kr["variants"]["B0.5"]["action_gate"] = 1
                elif reason == "priority":
                    for row in gate["profiles"].values():
                        row["variants"]["A0.5"]["action_gate"] = True
                else:
                    kr["variants"]["B0.5"]["action_gate"] = False
                write_receipts(gate, roster)
                rejected(lambda: launch(formal), "per-profile" if reason in ("incomplete", "bad_boolean") else "first eligible")
                results.append(f"rejected_{reason}")
            write_receipts(parity, roster)
            rejected(lambda: prov.require_formal_roster("KR_R5", "HIST", 2022, "B0.5"), "not admitted")
            stage2b_path = state / "STAGE2B_ADMISSION.json"
            stage2b = dict(stage="2B", study_id=prov.STUDY, track_id=prov.TRACK_ID,
                           formal_launch_authorized=True, permitted_profiles=["KR_R5"],
                           source_hash=source, variant="B0.5", parity_sha256=prov.sha(output / "parity_check.json"),
                           roster_sha256=prov.sha(state / "FORMAL_ROSTER.json"))
            for field, value in (("stage", "2A"), ("study_id", "other"), ("track_id", "other"),
                                 ("formal_launch_authorized", False), ("permitted_profiles", list(prov.PROFILES)),
                                 ("source_hash", "other"), ("variant", "A0.5"),
                                 ("parity_sha256", "other"), ("roster_sha256", "other")):
                p.write_json(stage2b_path, dict(stage2b, **{field: value}))
                rejected(lambda: prov.require_formal_roster("KR_R5", "HIST", 2022, "B0.5"), "not admitted")
                results.append(f"rejected_stage2b_{field}")
            p.write_json(stage2b_path, stage2b)
            prov.require_formal_roster("KR_R5", "HIST", 2022, "B0.5")
            results.append("admitted_bound_stage2b")
            stage2b_path.unlink()
            (output / "parity_check.json").write_text("{}")
            rejected(lambda: launch(formal), "not admitted")
            results.extend(("rejected_KR_stage2a", "rejected_SHA_mismatch"))
            write_receipts(parity, roster)
            trajectory = output / "ML_A00" / "HIST" / "s2022"
            with training.trajectory_lock(trajectory):
                rejected(lambda: launch(formal), "already active")
            with training.trajectory_lock(trajectory):
                (trajectory / "attempt_complete").mkdir()
                (trajectory / "attempt_complete" / "validation_frozen.json").touch()
            rejected(lambda: launch(formal), "already complete")
            results.extend(("duplicate_rejected", "lock_reacquired", "completed_rejected"))
            force = output / "ML_A00" / "FORCE_VAT" / "s2022"
            with training.trajectory_lock(force):
                for index in range(12):
                    (force / f"attempt_{index}").mkdir()
            rejected(lambda: launch(screening), "budget exhausted")
            stop.return_value = "fixture-stop"
            rejected(lambda: launch(screening), "Stop requested")
            results.extend(("screening_budget_rejected", "stop_rejected"))
    for profile, minimum in (("ML_A00", 4096), ("KR_R5", 2560), ("EVAL", 4096)):
        for estimate in (minimum, minimum + 1, 9216):
            prov.require_lease_estimate(dict(profile=profile, est_mib=estimate))
        for estimate in (minimum - 1, 9217, float("nan"), float("inf"), True, str(minimum)):
            rejected(lambda: prov.require_lease_estimate(dict(profile=profile, est_mib=estimate)),
                     "outside approved profile range")
        results.append(f"estimate_{profile}")
    return results


def finite_step_checks():
    """Inject invalid real loss, gradients and update states after panel selection."""
    device = torch.device("cpu")
    _, config, bundle, model, optimizer, shadows, _ = initialize("ML_A00", 2022, device)
    rows = np.concatenate([np.flatnonzero(bundle.train_x[:, -1] == d)[:32] for d in range(3)])
    x, y = torch.as_tensor(bundle.train_x[rows]), torch.as_tensor(bundle.train_y[rows])
    masks = V.membership(x[:, -1])
    selector = Selector(config, "HIST", "A0.5", force_vat=True)
    step = 3 * config["steps_per_epoch"] + 1
    update_step(model, optimizer, shadows, config, x, y, masks, 4, step, selector)
    p.require(all(q == 1 for q in selector.histories["A0.5"].q), "No committed initial history")

    def history_snapshot(selector):
        return copy.deepcopy(dict(histories={name: vars(history) for name, history in selector.histories.items()},
                                  previous=selector.previous, last_scheduled_step=selector.last_scheduled_step))

    original = dict(model=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
                    fast=copy.deepcopy(shadows.fast.model.state_dict()),
                    teacher=copy.deepcopy(shadows.teacher.model.state_dict()), rng=rng_state(device))
    original_terms = training.terms_for_step
    original_step = optimizer.step
    original_update = shadows.update

    def inject_loss(*args):
        terms, extra = original_terms(*args)
        return terms._replace(total=terms.total * float("nan")), extra

    def inject_adam(field):
        original_step()
        with torch.no_grad():
            param = next(iter(model.parameters()))
            target = param if field == "parameter" else optimizer.state[param]["exp_avg_sq"]
            target.view(-1)[0] = float("inf")

    def inject_ema():
        original_update()
        with torch.no_grad():
            next(shadows.teacher.model.parameters()).view(-1)[0] = float("nan")

    results = []
    for field in ("loss", "gradient", "parameter", "Adam", "EMA"):
        model.load_state_dict(original["model"])
        optimizer.load_state_dict(copy.deepcopy(original["optimizer"]))
        shadows.fast.model.load_state_dict(original["fast"])
        shadows.teacher.model.load_state_dict(original["teacher"])
        restore_rng(original["rng"], device)
        selected = copy.deepcopy(selector)
        before = history_snapshot(selected)
        if field == "loss":
            patch = mock.patch.object(training, "terms_for_step", side_effect=inject_loss)
        elif field == "gradient":
            patch = next(model.parameters()).register_hook(lambda grad: grad * float("nan"))
        elif field in ("parameter", "Adam"):
            patch = mock.patch.object(optimizer, "step", side_effect=lambda: inject_adam(field))
        else:
            patch = mock.patch.object(shadows, "update", side_effect=inject_ema)
        with patch, mock.patch.object(selected, "commit", wraps=selected.commit) as commit:
            rejected(lambda: update_step(model, optimizer, shadows, config, x, y, masks, 4, step + 4, selected),
                     "Nonfinite real step")
            p.require(not commit.called and selected.pending is not None, f"Invalid {field} committed history")
            exact(before, history_snapshot(selected), f"Failed {field} history")
        results.append(field)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--profile", choices=prov.PROFILES)
    args = parser.parse_args()
    prov.assert_runtime_environment()
    prov.verify_sources()
    if args.device == "cuda":
        device, _ = prov.device_for_lease(args.profile)
    else:
        device = torch.device("cpu")
    from .check_selector import run as selector_checks
    from .check_ops import run as ops_checks
    results = dict(parity=parity(device, profiles=(args.profile,) if args.profile else prov.PROFILES),
                   selector=selector_checks(device))
    if device.type == "cpu":
        results["ops"] = ops_checks()
        results["admission"] = admission_checks()
        results["finite_step"] = finite_step_checks()
    print(json.dumps(results, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
