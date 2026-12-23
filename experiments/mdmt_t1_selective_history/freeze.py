"""Create the immutable Stage 3 Validation manifest after the registered matrix completes."""
from __future__ import annotations

import argparse
import hashlib
import stat
import subprocess
from pathlib import Path

from . import aggregate as a

FREEZE = a.PRIVATE / "FREEZE.json"
FILE_SHA = a.PRIVATE / "FREEZE.sha256"
RELEASE = a.CONTROL / "TEST_RELEASES/TEST_RELEASE_T1.json"
RESULTS = a.PRIVATE / "RESULTS.csv"
HISTORICAL_TEST_ARMS = {"ML_A00": ("A0_BASE", "A2_BASE", "A2_LAM_UP", "A5_BASE", "A5_LAM_UP"),
                        "KR_R5": ("A0_BASE", "A2_BASE", "A5_BASE")}


def _verify_full(summary, roster):
    a.require(summary["status"] == "COMPLETE" and summary["counts"]["formal_complete"] == roster["formal_budget"]
              and summary["counts"]["screen_complete"] == 4 and not summary["remaining_roster"]
              and summary["branch"]["status"] == "READY" and summary["branch"]["core_completed"] == 30,
              "Freeze requires complete screens, dual-dataset core and the entire authorized branch")
    if roster["formal_budget"] > 30:
        registered = roster["branch"]
        a.require(registered is not None and {k:v for k,v in registered.items() if k != "roster_sha256"} ==
                  {k:v for k,v in summary["branch"].items() if k != "roster_sha256"}, "Formal branch differs from registered decision")
    expected = {(profile, arm, seed) for profile in a.PROFILES for arm in (*a.CORE, *summary["branch"]["arms"])
                for seed in a.SEEDS}
    actual = {(entry["profile"], entry["arm"], entry["seed"]) for entry in roster["entries"].values()
              if not entry.get("superseded_by") and entry["phase"] == "formal"}
    a.require(expected == actual and len(actual) == roster["formal_budget"], "Frozen formal key matrix differs")


def _commands(python, roster_path, entry, receipt):
    """Registered training provenance and the separate authorized evaluator."""
    key = entry.get("promoted_from", entry["key"])
    a.require(receipt["key"] == key, "Frozen reproduction key differs from original training receipt")
    profile = entry["profile"]
    estimate = {"ML_A00": "4096", "KR_R5": "2560"}[profile]
    broker = [str(python), str(a.CONTROL / "gpu_broker.py"), "run", "--track", a.TRACK, "--profile"]
    reproduction = [*broker, profile, "--est-mib", estimate, "--", str(python), "-m",
                    "experiments.mdmt_t1_selective_history.train", "--roster", str(roster_path), "--key", key]
    evaluation = [*broker, "EVAL", "--est-mib", "4096", "--", str(python), str(a.HERE / "eval_test.py"),
                  "--freeze", str(FREEZE), "--release", str(RELEASE), "--output", str(RESULTS)]
    return dict(reproduction_command=reproduction, evaluation_command=evaluation)


def build_freeze(roster_path, budget, *, recovering_sidecar=False):
    from . import provenance as p, selection

    p.assert_running(training=not recovering_sidecar)
    roster_path = a.private_path(roster_path)
    roster = selection.load_roster(roster_path)
    summary = a.build_summary(roster_path, budget)
    _verify_full(summary, roster)
    sources = p.verify_sources()
    a.require(p.canonical_hash(sources) == roster["source_hash"], "Implementation source changed")
    runtime = p.verify_environment()
    # Independent replay uses exact receipts, not derived means or serialized weights.
    trajectories, historical = {}, {}
    for profile, view in summary["profiles"].items():
        rank = {row["arm"]: i + 1 for i, row in enumerate(view["candidate_ranking"])}
        for arm, group in view["arms"].items():
            for trajectory in group:
                if trajectory["origin"] == "EXP094_REUSED_VALIDATION":
                    key = f"EXP094/{profile}/{arm}/s{trajectory['seed']}"
                    historical[key] = dict(profile=profile, arm=arm, seed=trajectory["seed"],
                                config=trajectory["config"], config_hash=trajectory["config_hash"],
                                data_hash=trajectory["data_hash"], init_hash=trajectory["init_hash"],
                                row_order_digest=trajectory["row_order_digest"],
                                row_order_hashes=[row["row_order_hash"] for row in trajectory["curve"]],
                                freeze_hash=trajectory["freeze_hash"], source_hash=trajectory["source_hash"],
                                validation_receipt_sha256=trajectory["validation_receipt_sha256"],
                                selected=trajectory["selected"], origin=trajectory["origin"], saved_weights=0,
                                test_access_count=0, reuse_for_test=arm in HISTORICAL_TEST_ARMS[profile])
                    continue
                entry = trajectory["entry"]
                key = entry["key"]
                receipt = trajectory["receipt"]
                prefix = [{"epoch": row["epoch"], "row_order_hash": receipt["row_order_hashes"][row["epoch"]-1],
                           "action_prefix_digest": receipt["action_prefix_digests"][row["epoch"]-1],
                           "source_prefix_digest": row["train"]["diagnostics"].get("source_prefix_digest"),
                           "model_hashes": {role: evaluation["model_hash"] for role, evaluation in row["evaluations"].items()},
                           "evaluation_kernel": row["evaluation_kernel"]} for row in trajectory["curve"]]
                trajectories[key] = dict(entry=entry, receipt=receipt, selected=trajectory["selected"], epoch_prefix=prefix,
                             validation_receipt_sha256=trajectory["receipt_sha256"], data_hash=receipt["data_hash"],
                             source_hash=receipt["source_hash"], config=entry["config"], seed=entry["seed"],
                             profile=profile, arm=arm, candidate_rank=rank.get(arm), origin=trajectory["origin"],
                             **_commands(p.PYTHON, roster_path, entry, receipt), saved_weights=0, test_access_count=0)
    a.require(len(trajectories) == budget, "Unexpected number of frozen formal trajectories")
    reuse_keys = sorted(key for key, value in historical.items() if value["reuse_for_test"])
    # Full logical identities permit a supervisor to bind the same fixed set of endpoints.
    freeze = dict(study_id=a.STUDY, track_id=a.TRACK, protocol_version=a.PROTOCOL, main_sha=a.MAIN,
                  design_sha256=a.DESIGN_SHA, split="validation", endpoint_rule="earliest_strict_fast_macro_auc_max",
                  selection_rule={"seeds": list(a.SEEDS), "epochs": 50, "readout": "ema_fast", "configuration_ties":
                    ["highest_mean_macro_auc", "lowest_same_epoch_mean_macro_logloss", "registered_order"],
                    "candidate_order": ["P(.25)", "P(1)", "B-bce", "B-rank"], "control_order": ["A2", "A5", "G", "D", "L", "T", "GB"]},
                  roster_path=str(roster_path), roster_sha256=summary["roster_sha256"], roster=roster,
                  source_hash=roster["source_hash"], sources=sources, implementation_head=subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], cwd=a.WORKTREE, text=True).strip(),
                  runtime=runtime, pinned_runtime=a.read_json(a.PRECHECK)["runtime"],
                  data={profile: view["population"] for profile, view in summary["profiles"].items()},
                  source_pins=summary["source_pins"], budget=summary["counts"], screening={profile: dict(
                      selected_h=row["selected_h"], receipts=[dict(entry=item["entry"], selected=item["selected"],
                      validation_receipt_sha256=item["receipt_sha256"]) for item in row["completed"]]) for profile,row in summary["screens"].items()},
                  branch=summary["branch"], rankings={profile: {"candidates": view["candidate_ranking"],
                      "controls": view["control_ranking"], "fallback_gate": view["fallback_gate"]} for profile, view in summary["profiles"].items()},
                  attempt_ledger=summary["attempt_ledger"], untriggered_arms=sorted(set(("B", "GB", "L", "T")) - set(summary["branch"]["arms"])),
                  trajectories=trajectories, historical_references=historical,
                  evaluation_keys=sorted(trajectories), historical_reuse_keys=reuse_keys,
                  saved_weights=0, test_access_count=0)
    freeze["freeze_hash"] = a.digest(freeze)
    a.require(a.sha_file(roster_path) == freeze["roster_sha256"], "Roster changed before freeze")
    p.assert_running(training=not recovering_sidecar)
    return freeze


def _read_manifest(path):
    path = Path(path)
    a.require(path == FREEZE and path.resolve() == FREEZE and stat.S_ISREG(path.lstat().st_mode),
              "Freeze must be the fixed T1 manifest")
    document = a.read_json(path)
    payload = path.read_bytes()
    a.require(payload == a.canonical(document), "Freeze bytes are not canonical")
    a.require(document["study_id"] == a.STUDY and document["track_id"] == a.TRACK and document["protocol_version"] == a.PROTOCOL
              and document["main_sha"] == a.MAIN and document["design_sha256"] == a.DESIGN_SHA
              and document["split"] == "validation" and document["saved_weights"] == document["test_access_count"] == 0,
              "Freeze identity differs")
    a.require(document["freeze_hash"] == a.digest({k:v for k,v in document.items() if k != "freeze_hash"}), "Freeze digest differs")
    a.require(len(document["evaluation_keys"]) == len(document["trajectories"]) == document["budget"]["formal_complete"]
              == document["budget"]["formal_budget"] and sorted(document["trajectories"]) == document["evaluation_keys"]
              and sorted(key for key, row in document["historical_references"].items() if row["reuse_for_test"])
                  == document["historical_reuse_keys"]
              and document["branch"]["core_completed"] == 30 and document["branch"]["status"] == "READY",
              "Freeze does not contain the complete authorized key set")
    expected = {(profile, arm, seed) for profile in a.PROFILES
                for arm in (*a.CORE, *document["branch"]["arms"]) for seed in a.SEEDS}
    actual = {(row["profile"], row["arm"], row["seed"]) for row in document["trajectories"].values()}
    a.require(expected == actual and len(expected) == len(document["trajectories"]), "Freeze matrix identity differs")
    for key, row in document["trajectories"].items():
        a.require(row["entry"]["key"] == key and row["entry"] == document["roster"]["entries"][key]
                  and row["selected"]["selected_model_hash"] == row["receipt"]["selected_model_hash"]
                  and row["selected"]["selected_epoch"] == row["receipt"]["selected_epoch"]
                  and row["selected"]["metrics"] == row["receipt"]["metrics"]
                  and [epoch["epoch"] for epoch in row["epoch_prefix"]] == list(range(1, 51)), f"Invalid frozen prefix: {key}")
    return document, payload


def _sidecar_payload(payload):
    return (hashlib.sha256(payload).hexdigest() + "\n").encode()


def verify_freeze(path):
    """Validate the immutable freeze and file-sidecar binding without opening Test."""
    document, payload = _read_manifest(path)
    a.require(FILE_SHA.resolve() == FILE_SHA and stat.S_ISREG(FILE_SHA.lstat().st_mode)
              and FILE_SHA.read_bytes() == _sidecar_payload(payload), "Freeze file digest differs")
    return document


def _recover_sidecar(roster_path, budget):
    """Under the roster lock, recover only a missing sidecar for an exact verified freeze."""
    from . import provenance as p

    a.require(not FILE_SHA.exists() and not FILE_SHA.is_symlink(), "Freeze sidecar already exists")
    document, payload = _read_manifest(FREEZE)
    a.require(str(a.private_path(roster_path)) == document["roster_path"]
              and budget == document["budget"]["formal_budget"], "Recovery roster or budget differs from freeze")
    reconstructed = build_freeze(roster_path, budget, recovering_sidecar=True)
    a.require(a.canonical(reconstructed) == payload, "Existing freeze differs from independently verified reconstruction")
    p.assert_running(training=False)
    a.require(_read_manifest(FREEZE)[1] == payload, "Freeze changed during sidecar verification")
    a.exclusive_write(FILE_SHA, _sidecar_payload(payload))
    return verify_freeze(FREEZE)


def main(argv=None):
    from . import provenance as p, selection

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, default=a.PRIVATE / "output/roster.json")
    parser.add_argument("--budget", required=True, type=int, choices=(30, 40, 50))
    parser.add_argument("--recover-sidecar", action="store_true",
                        help="Verify an interrupted immutable freeze and exclusively publish its missing SHA sidecar")
    args = parser.parse_args(argv)
    with selection.roster_lock(args.roster):
        if args.recover_sidecar:
            _recover_sidecar(args.roster, args.budget)
        else:
            a.require(not any(path.exists() or path.is_symlink() for path in (FREEZE, FILE_SHA)), "Freeze already exists")
            document = build_freeze(args.roster, args.budget)
            p.assert_running()
            payload = a.canonical(document)
            a.exclusive_write(FREEZE, payload)
            a.exclusive_write(FILE_SHA, _sidecar_payload(payload))
    print(FREEZE)


if __name__ == "__main__":
    main()
