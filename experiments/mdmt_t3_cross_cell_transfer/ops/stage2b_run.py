"""Stage 2B operational launcher for the calibrated KR_R5 formal reservation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

from .. import provenance as prov


ROUND_ID = "r003_2bb6bf"
ESTIMATE_MIB = 1536
START_CUTOFF_UTC = "2026-12-21T22:18:38Z"
START_CUTOFF = datetime.fromisoformat(START_CUTOFF_UTC)
SOURCE_HASH = "5493d4bda42602d5d38b87e21ee24983d569b27c1b65d2938e0da75c224ceb53"
ROSTER_SHA = "6c7acab44b950012b89aa1673fc95b9e30c128ebd64f11015678253f8dd5b3dd"
PARITY_SHA = "6b1e26fbc8db9a0884614d072f10112b917d711068d21672a42c63590ef09afd"
SUMMARY_SHA = "8f46ddfc2c75c4273acae087e915dd3a863a845d75cfefaf37fb2ff1f7f44621"
ADMISSION_PATH = prov.TRACK / "state/STAGE2B_ADMISSION.json"


def require_scope(args):
    prov.require(args.profile == "KR_R5" and args.mode == "formal"
                 and args.variant == "A0.5" and args.arm in prov.ARMS
                 and type(args.seed) is int and args.seed in prov.SEEDS
                 and args.output.resolve() == prov.TRACK / "output",
                 "Stage 2B launcher requires a registered KR_R5 formal A0.5 trajectory")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--profile", choices=("KR_R5",), required=True)
    parser.add_argument("--mode", choices=("formal",), required=True)
    parser.add_argument("--arm", choices=prov.ARMS, required=True)
    parser.add_argument("--variant", choices=("A0.5",), default="A0.5")
    parser.add_argument("--seed", choices=prov.SEEDS, type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_scope(args)
    return args


def require_authority(args):
    """CPU-only check of the native roster and supervisor's additional bindings."""
    require_scope(args)
    prov.require(ADMISSION_PATH.is_file(), "Missing supervisor Stage 2B admission")
    admission_bytes = ADMISSION_PATH.read_bytes()
    admission = json.loads(admission_bytes)
    launcher_sha = prov.sha(Path(__file__).resolve())
    expected = dict(stage="2B", study_id=prov.STUDY, track_id="T3",
                    permitted_profiles=["KR_R5"], variant="A0.5", round_id=ROUND_ID,
                    source_hash=SOURCE_HASH, roster_sha256=ROSTER_SHA,
                    parity_sha256=PARITY_SHA, stage2a_summary_sha256=SUMMARY_SHA,
                    launcher_sha256=launcher_sha, broker_est_mib=ESTIMATE_MIB,
                    start_cutoff_utc=START_CUTOFF_UTC)
    prov.require(all(admission.get(key) == value for key, value in expected.items())
                 and admission.get("formal_launch_authorized") is True
                 and type(admission.get("broker_est_mib")) is int,
                 "Supervisor Stage 2B admission binding differs")
    prov.require(prov.source_hash() == SOURCE_HASH
                 and prov.sha(prov.TRACK / "state/FORMAL_ROSTER.json") == ROSTER_SHA
                 and prov.sha(prov.TRACK / "output/parity_check.json") == PARITY_SHA
                 and prov.sha(prov.TRACK / "output/stage2a_summary.json") == SUMMARY_SHA,
                 "Stage 2B locked source or Stage 2A authority differs")
    prov.require_formal_roster(args.profile, args.arm, args.seed, args.variant)
    admission_sha = hashlib.sha256(admission_bytes).hexdigest()
    prov.require(prov.sha(ADMISSION_PATH) == admission_sha,
                 "Stage 2B admission changed during verification")
    return dict(expected, formal_launch_authorized=True, admission_sha256=admission_sha)


def require_start_before_cutoff(now):
    prov.require(now < START_CUTOFF, "Stage 2B launch cutoff reached")


def require_stage2b_estimate(lease):
    estimate = lease.get("est_mib")
    prov.require(lease.get("profile") == "KR_R5" and lease.get("track") == "T3"
                 and type(estimate) in (int, float) and estimate == ESTIMATE_MIB
                 and math.isfinite(estimate),
                 "Stage 2B requires a T3 KR_R5 broker estimate of exactly 1536 MiB")


def main():
    args = parse_args()
    prov.assert_runtime_environment()
    require_start_before_cutoff(datetime.now(timezone.utc))
    authority = require_authority(args)
    original_estimate_policy = prov.require_lease_estimate
    native_admission_pending = False

    def bound_estimate_policy(lease):
        nonlocal native_admission_pending
        require_stage2b_estimate(lease)
        prov.require(prov.sha(ADMISSION_PATH) == authority["admission_sha256"],
                     "Stage 2B admission changed before lease verification")
        if native_admission_pending:
            # train.run_attempt's first lease check is under the trajectory lock.
            # Enforce the deadline at that admission, once per invocation.
            admitted_at = datetime.now(timezone.utc)
            require_start_before_cutoff(admitted_at)
            print(json.dumps(dict(event="stage2b_launch_authority_validated", **authority,
                                  admitted_at_utc=admitted_at.isoformat(), pid=os.getpid(),
                                  lease_id=lease["lease_id"], profile=args.profile, mode=args.mode,
                                  arm=args.arm, seed=args.seed, output=str(args.output.resolve())),
                             sort_keys=True), flush=True)
            native_admission_pending = False

    try:
        prov.require_lease_estimate = bound_estimate_policy
        # The native lease check may wait for the broker's child registration.
        # Recheck the time after it returns, before passing control to train.main.
        prov.require_lease(args.profile)
        from .. import train

        require_start_before_cutoff(datetime.now(timezone.utc))
        native_admission_pending = True
        # train.main parses the very same argv with the native flags and defaults.
        return train.main()
    finally:
        prov.require_lease_estimate = original_estimate_policy


if __name__ == "__main__":
    raise SystemExit(main())
