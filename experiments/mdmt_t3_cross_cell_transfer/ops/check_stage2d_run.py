"""CPU-only launcher checks; no operational admission, lease or training writes."""
import contextlib
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from . import stage2d_run as run


def argv(arm="SELF", seed=2023):
    return ["--profile", "KR_R5", "--mode", "formal", "--arm", arm,
            "--variant", "A0.5", "--seed", str(seed),
            "--output", str(run.prov.TRACK / "output")]


def admission_fixture():
    order = [["KR_R5", "SELF", seed] for seed in range(2023, 2027)]
    order += [["KR_R5", arm, seed] for arm in ("CURRENT",)
              for seed in range(2022, 2027)]
    return dict(stage="2D", study_id="mdmt_4track_20261221", track_id="T3",
                permitted_profiles=["KR_R5"], variant="A0.5", round_id="r005_946d18",
                source_hash=run.SOURCE_HASH, roster_sha256=run.ROSTER_SHA,
                parity_sha256=run.PARITY_SHA, stage2a_summary_sha256=run.SUMMARY_SHA,
                stage2b_summary_sha256=run.STAGE2B_SUMMARY_SHA,
                stage2c_summary_sha256=run.STAGE2C_SUMMARY_SHA, order=order,
                launcher_sha256=run.prov.sha(Path(run.__file__).resolve()),
                broker_est_mib=1536, start_cutoff_utc="2026-12-22T16:26:51Z",
                formal_launch_authorized=True)


@contextlib.contextmanager
def mock_admission(admission, digest_override=None):
    data = json.dumps(admission).encode()
    digest = hashlib.sha256(data).hexdigest()
    path = Mock(spec=Path)
    path.is_file.return_value = True
    path.read_bytes.return_value = data
    original_sha = run.prov.sha

    def fixture_sha(candidate):
        if candidate is path:
            return digest if digest_override is None else digest_override
        return original_sha(candidate)

    with patch.object(run, "ADMISSION_PATH", path), patch.object(run.prov, "sha", fixture_sha):
        yield digest


class LauncherChecks(unittest.TestCase):
    def test_pending_scope(self):
        order = admission_fixture()["order"]
        self.assertEqual(len(order), 9)
        accepted = rejected = 0
        self.assertEqual([list(key) for key in run.PENDING_KEYS], order)
        for arm in run.prov.ARMS:
            for seed in run.prov.SEEDS:
                with self.subTest(arm=arm, seed=seed):
                    if ["KR_R5", arm, seed] in order:
                        args = run.parse_args(argv(arm, seed))
                        self.assertEqual((args.arm, args.seed), (arm, seed))
                        accepted += 1
                    else:
                        with self.assertRaisesRegex(RuntimeError, "pending KR_R5 formal"):
                            run.parse_args(argv(arm, seed))
                        rejected += 1
        self.assertEqual((accepted, rejected), (9, 16))

    def test_wrong_scope(self):
        for flag, value in (("--profile", "ML_A00"), ("--mode", "force-vat"),
                            ("--arm", "FORCE_VAT"), ("--variant", "B0.5"),
                            ("--seed", "2021"), ("--seed", "2027")):
            with self.subTest(flag=flag, value=value):
                arguments = argv()
                arguments[arguments.index(flag) + 1] = value
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    run.parse_args(arguments)
        arguments = argv()
        arguments[0] = "--prof"
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run.parse_args(arguments)
        arguments = argv()
        arguments[-1] = str(run.prov.TRACK)
        with self.assertRaisesRegex(RuntimeError, "pending KR_R5 formal"):
            run.parse_args(arguments)

    def test_exact_estimate(self):
        lease = dict(profile="KR_R5", track="T3", est_mib=1536)
        run.require_stage2d_estimate(lease)
        run.require_stage2d_estimate(dict(lease, est_mib=1536.0))
        with self.assertRaisesRegex(RuntimeError, "outside approved profile range"):
            run.prov.require_lease_estimate(lease)
        for estimate in (1535, 1537, 2560, 4096, 9216, float("nan"), float("inf"),
                         True, "1536", None):
            with self.subTest(estimate=estimate), self.assertRaises(RuntimeError):
                run.require_stage2d_estimate(dict(lease, est_mib=estimate))
        for identity in (dict(track="T2"), dict(profile="ML_A00"), dict(profile="EVAL")):
            with self.subTest(identity=identity), self.assertRaises(RuntimeError):
                run.require_stage2d_estimate(dict(lease, **identity))

    def test_cutoff_is_strict(self):
        self.assertEqual(run.START_CUTOFF_UTC, "2026-12-22T16:26:51Z")
        run.require_start_before_cutoff(run.START_CUTOFF - timedelta(microseconds=1))
        for instant in (run.START_CUTOFF, run.START_CUTOFF + timedelta(seconds=1)):
            with self.assertRaisesRegex(RuntimeError, "cutoff reached"):
                run.require_start_before_cutoff(instant)

    def test_missing_gate(self):
        # A path below this regular Python file cannot exist as an admission file.
        absent = Path(__file__).resolve() / "STAGE2D_ADMISSION.json"
        with patch.object(run, "ADMISSION_PATH", absent):
            with self.assertRaisesRegex(RuntimeError, "Missing supervisor Stage 2D admission"):
                run.require_authority(run.parse_args(argv()))

    def test_valid_admission_fixture_and_live_pins(self):
        admission = admission_fixture()
        with mock_admission(admission) as digest:
            for _, arm, seed in admission["order"]:
                with self.subTest(arm=arm, seed=seed):
                    self.assertEqual(run.require_authority(run.parse_args(argv(arm, seed))),
                                     dict(admission, admission_sha256=digest))

    def test_admission_binding_mutations(self):
        admission = admission_fixture()
        wrong_orders = [admission["order"][::-1], admission["order"][:-1],
                        admission["order"] + [["KR_R5", "HIST", 2022]],
                        [["KR_R5", "SELF", 2023.0], *admission["order"][1:]]]
        mutations = [(key, "wrong") for key in admission if key != "order"]
        mutations += [("broker_est_mib", 1536.0), ("formal_launch_authorized", 1)]
        mutations += [("order", order) for order in wrong_orders]
        for key, value in mutations:
            with self.subTest(key=key), mock_admission(dict(admission, **{key: value})):
                with self.assertRaisesRegex(RuntimeError, "admission binding differs"):
                    run.require_authority(run.parse_args(argv()))
        with mock_admission(admission, digest_override="changed"):
            with self.assertRaisesRegex(RuntimeError, "admission changed during verification"):
                run.require_authority(run.parse_args(argv()))

    def test_actual_stage2b_summary_digest(self):
        summary_path = run.prov.TRACK / "output/stage2b_summary.json"
        original_sha = run.prov.sha

        def changed_summary_sha(path):
            return "changed" if path == summary_path else original_sha(path)

        with patch.object(run.prov, "sha", changed_summary_sha), mock_admission(admission_fixture()):
            with self.assertRaisesRegex(RuntimeError, "Stage 2B summary pin differs"):
                run.require_authority(run.parse_args(argv()))

    def test_actual_stage2c_summary_digest(self):
        original_read = Path.read_bytes
        summary_path = run.prov.TRACK / "output/stage2c_summary.json"

        def changed_summary(path):
            content = original_read(path)
            return content + b" " if path == summary_path else content

        with mock_admission(admission_fixture()), patch.object(Path, "read_bytes", changed_summary):
            with self.assertRaisesRegex(RuntimeError, "Stage 2C summary pin differs"):
                run.require_authority(run.parse_args(argv()))

    def test_no_lease_rejected_and_policy_restored(self):
        original = run.prov.require_lease_estimate
        # Bypass only the prior authority/time checks in memory to reach the real
        # lease check. Its missing-lease path must fail before any native attempt.
        with patch.object(run, "require_authority"), patch.object(run, "require_start_before_cutoff"), \
                patch.object(sys, "argv", ["stage2d_run", *argv()]), \
                patch.dict(os.environ, {"MDMT_GPU_LEASE_ID": ""}):
            with self.assertRaisesRegex(RuntimeError, "requires a T3 broker lease"):
                run.main()
        self.assertIs(run.prov.require_lease_estimate, original)

    def test_cutoff_after_lease_and_at_native_admission(self):
        original = run.prov.require_lease_estimate
        lease = dict(profile="KR_R5", track="T3", est_mib=1536, lease_id="fixture")
        before = run.START_CUTOFF - timedelta(seconds=1)

        def fixture_lease(profile):
            self.assertEqual(profile, "KR_R5")
            run.prov.require_lease_estimate(lease)
            return lease

        def fixture_native_main():
            fixture_lease("KR_R5")

        package = sys.modules[run.__package__.rsplit(".", 1)[0]]
        for times, native_calls in (([before, run.START_CUTOFF], 0),
                                    ([before, before, run.START_CUTOFF], 1)):
            with self.subTest(native_calls=native_calls), mock_admission(admission_fixture()), \
                    patch.object(run, "datetime") as clock, \
                    patch.object(package, "train", create=True) as train, \
                    patch.object(run.prov, "require_lease", side_effect=fixture_lease), \
                    patch.object(sys, "argv", ["stage2d_run", *argv()]), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                clock.now.side_effect = times
                train.main.side_effect = fixture_native_main
                with self.assertRaisesRegex(RuntimeError, "cutoff reached"):
                    run.main()
                self.assertEqual(train.main.call_count, native_calls)
                self.assertEqual(stdout.getvalue(), "")
            self.assertIs(run.prov.require_lease_estimate, original)

    def test_validated_event_at_native_admission_once(self):
        original = run.prov.require_lease_estimate
        lease = dict(profile="KR_R5", track="T3", est_mib=1536, lease_id="fixture")
        before = run.START_CUTOFF - timedelta(seconds=1)

        def fixture_lease(profile):
            self.assertEqual(profile, "KR_R5")
            run.prov.require_lease_estimate(lease)
            return lease

        def fixture_native_main():
            fixture_lease("KR_R5")
            fixture_lease("KR_R5")
            return 0

        admission = admission_fixture()
        package = sys.modules[run.__package__.rsplit(".", 1)[0]]
        with mock_admission(admission) as digest, patch.object(run, "datetime") as clock, \
                patch.object(package, "train", create=True) as train, \
                patch.object(run.prov, "require_lease", side_effect=fixture_lease), \
                patch.object(sys, "argv", ["stage2d_run", *argv()]), \
                contextlib.redirect_stdout(io.StringIO()) as stdout:
            clock.now.side_effect = [before, before, before]
            train.main.side_effect = fixture_native_main
            self.assertEqual(run.main(), 0)
            self.assertEqual(clock.now.call_count, 3)
            self.assertEqual(len(stdout.getvalue().splitlines()), 1)
            self.assertEqual(json.loads(stdout.getvalue()), dict(
                admission, admission_sha256=digest, event="stage2d_launch_authority_validated",
                admitted_at_utc=before.isoformat(), pid=os.getpid(), lease_id="fixture",
                profile="KR_R5", mode="formal", arm="SELF", seed=2023,
                output=str(run.prov.TRACK / "output")))
        self.assertIs(run.prov.require_lease_estimate, original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
