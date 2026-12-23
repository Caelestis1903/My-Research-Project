"""CPU-only launcher checks; no operational admission, lease or training writes."""
import contextlib
from datetime import timedelta
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from . import stage2b_run as run


def argv(arm="HIST", seed=2022):
    return ["--profile", "KR_R5", "--mode", "formal", "--arm", arm,
            "--variant", "A0.5", "--seed", str(seed),
            "--output", str(run.prov.TRACK / "output")]


class LauncherChecks(unittest.TestCase):
    def test_registered_scope(self):
        for arm in run.prov.ARMS:
            for seed in run.prov.SEEDS:
                with self.subTest(arm=arm, seed=seed):
                    args = run.parse_args(argv(arm, seed))
                    self.assertEqual((args.arm, args.seed), (arm, seed))

    def test_wrong_scope(self):
        for flag, value in (("--profile", "ML_A00"), ("--mode", "force-vat"),
                            ("--arm", "FORCE_VAT"), ("--variant", "B0.5"),
                            ("--seed", "2021")):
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
        with self.assertRaisesRegex(RuntimeError, "registered KR_R5 formal"):
            run.parse_args(arguments)

    def test_exact_estimate(self):
        lease = dict(profile="KR_R5", track="T3", est_mib=1536)
        run.require_stage2b_estimate(lease)
        run.require_stage2b_estimate(dict(lease, est_mib=1536.0))
        with self.assertRaisesRegex(RuntimeError, "outside approved profile range"):
            run.prov.require_lease_estimate(lease)
        for estimate in (1535, 1537, 2560, 4096, 9216, float("nan"), float("inf"),
                         True, "1536", None):
            with self.subTest(estimate=estimate), self.assertRaises(RuntimeError):
                run.require_stage2b_estimate(dict(lease, est_mib=estimate))
        for identity in (dict(track="T2"), dict(profile="ML_A00"), dict(profile="EVAL")):
            with self.subTest(identity=identity), self.assertRaises(RuntimeError):
                run.require_stage2b_estimate(dict(lease, **identity))

    def test_cutoff_is_strict(self):
        run.require_start_before_cutoff(run.START_CUTOFF - timedelta(microseconds=1))
        for instant in (run.START_CUTOFF, run.START_CUTOFF + timedelta(seconds=1)):
            with self.assertRaisesRegex(RuntimeError, "cutoff reached"):
                run.require_start_before_cutoff(instant)

    def test_missing_gate(self):
        # A path below this regular Python file cannot exist as an admission file.
        absent = Path(__file__).resolve() / "STAGE2B_ADMISSION.json"
        with patch.object(run, "ADMISSION_PATH", absent):
            with self.assertRaisesRegex(RuntimeError, "Missing supervisor Stage 2B admission"):
                run.require_authority(run.parse_args(argv()))

    def test_no_lease_rejected_and_policy_restored(self):
        original = run.prov.require_lease_estimate
        # Bypass only the prior authority/time checks in memory to reach the real
        # lease check. Its missing-lease path must fail before any native attempt.
        with patch.object(run, "require_authority"), patch.object(run, "require_start_before_cutoff"), \
                patch.object(sys, "argv", ["stage2b_run", *argv()]), \
                patch.dict(os.environ, {"MDMT_GPU_LEASE_ID": ""}):
            with self.assertRaisesRegex(RuntimeError, "requires a T3 broker lease"):
                run.main()
        self.assertIs(run.prov.require_lease_estimate, original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
