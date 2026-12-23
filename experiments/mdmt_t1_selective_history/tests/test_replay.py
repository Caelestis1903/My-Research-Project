"""Synthetic authorization and atomic one-shot gates; no real release or data access."""
import base64
import copy
import hashlib
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from experiments.mdmt_t1_selective_history import aggregate as a, eval_test as e, freeze as f


@pytest.fixture
def contract():
    # This string and mock signature are deliberately non-cryptographic test doubles.
    key = "-----BEGIN PUBLIC KEY-----\nMOCK ONLY\n-----END PUBLIC KEY-----\n"
    common = dict(issuer=e.ISSUER, study_id=a.STUDY, track_id=a.TRACK, protocol_version=a.PROTOCOL,
                  executor=e.EXECUTOR, contract_id="mock-contract", algorithm="Ed25519")
    trust = dict(**common, schema=e.TRUST_SCHEMA, public_key_pem=key,
                 public_key_sha256=hashlib.sha256(key.encode()).hexdigest())
    frozen = dict(freeze_hash="mock-body", evaluation_keys=["formal/a", "formal/b"], historical_reuse_keys=["EXP094/c"])
    payload = dict(**common, schema=e.RELEASE_SCHEMA, freeze_hash=frozen["freeze_hash"], freeze_file_sha256="mock-file",
                   evaluation_keys=frozen["evaluation_keys"].copy(), historical_reuse_keys=frozen["historical_reuse_keys"].copy(),
                   release_id="mock-nonce")
    release = dict(payload=payload, signature=base64.b64encode(b"x"*64).decode())
    return trust, release, frozen


def test_valid_mock_and_wrong_signature(contract):
    trust, release, frozen = contract
    assert e.validate_permission(trust, release, frozen, "mock-file", signature_verifier=lambda *args: True) == release["payload"]
    with pytest.raises(PermissionError, match="signature"):
        e.validate_permission(trust, release, frozen, "mock-file", signature_verifier=lambda *args: False)


@pytest.mark.parametrize("field,value", [("executor", "Antigravity Gemini"), ("issuer", "unknown"),
                         ("contract_id", "other"), ("freeze_hash", "wrong"), ("freeze_file_sha256", "wrong"),
                         ("evaluation_keys", ["formal/a"]), ("historical_reuse_keys", []),
                         ("evaluation_keys", ["formal/a", "formal/a", "formal/b"])])
def test_invalid_metadata_denies_before_signature(contract, field, value):
    trust, release, frozen = contract
    release["payload"][field] = value
    with pytest.raises(PermissionError):
        e.validate_permission(trust, release, frozen, "mock-file", signature_verifier=lambda *args: pytest.fail("metadata gate bypass"))


def test_no_trust_or_release_access_on_bad_path(monkeypatch, tmp_path):
    # Patch synthetic path constants so this check never inspects a real supervisor release.
    monkeypatch.setattr(f, "FREEZE", tmp_path / "freeze.json")
    monkeypatch.setattr(f, "RELEASE", tmp_path / "release.json")
    monkeypatch.setattr(e, "TRUST", tmp_path / "trust.json")
    with pytest.raises(PermissionError):
        e.authorize(f.FREEZE, f.RELEASE)


def test_exclusive_reservation_and_claim(monkeypatch, tmp_path):
    for name in ("RESERVATION", "CLAIM", "COMPLETED", "FAILURE"):
        monkeypatch.setattr(e, name, tmp_path / f"{name}.json")
    monkeypatch.setattr(f, "RESULTS", tmp_path / "results.csv")
    auth = e.Authorization("mock", "mock-file", "mock-release", "mock-trust", "mock-nonce", ("a", "b"), ())
    e.require_unused(f.RESULTS)
    e.reserve(auth)
    with pytest.raises(PermissionError, match="already"):
        e.reserve(auth)
    with pytest.raises(PermissionError, match="incomplete"):
        e.commit_claim(auth, ["a"])
    with pytest.raises(PermissionError, match="reservation differs"):
        e.commit_claim(replace(auth, release_id="altered"), ["a", "b"])
    claim = e.commit_claim(auth, ["a", "b"])
    assert a.read_json(e.CLAIM) == claim
    with pytest.raises(PermissionError, match="already"):
        e.commit_claim(auth, ["a", "b"])
    with pytest.raises(PermissionError, match="already"):
        e.require_unused(f.RESULTS)


def test_atomic_write_never_replaces(tmp_path):
    path = tmp_path / "artifact.json"
    a.exclusive_write(path, b"original")
    with pytest.raises(FileExistsError):
        a.exclusive_write(path, b"replacement")
    assert path.read_bytes() == b"original"


def test_frozen_prefix_checks_first_mismatch():
    prefix, rows = [], []
    receipt = dict(row_order_hashes=[], action_prefix_digests=[])
    for epoch in range(1, 51):
        order, digest = f"order-{epoch}", f"actions-{epoch}"
        receipt["row_order_hashes"].append(order)
        receipt["action_prefix_digests"].append(digest)
        prefix.append(dict(epoch=epoch, row_order_hash=order, action_prefix_digest=digest, source_prefix_digest=None,
                           model_hashes={"ema_fast": f"state-{epoch}"}, evaluation_kernel="mock"))
        rows.append(dict(epoch=epoch, train=dict(row_order_hash=order, diagnostics=dict(action_prefix_digest=digest)),
                         evaluations={"ema_fast": {"model_hash": f"state-{epoch}"}}, evaluation_kernel="mock"))
    e.verify_epoch_prefix(prefix, rows, receipt, "mock-key")
    rows[6]["evaluations"]["ema_fast"]["model_hash"] = "wrong"
    with pytest.raises(PermissionError, match="mock-key E7"):
        e.verify_epoch_prefix(prefix, rows, receipt, "mock-key")
    with pytest.raises(PermissionError, match="incomplete"):
        e.verify_epoch_prefix(prefix[:3], rows, receipt, "mock-key")


def test_loader_and_historical_table_guard_before_access(monkeypatch):
    def deny(*args):
        raise PermissionError("mock gate denies data access")

    monkeypatch.setattr(e, "_require_claim", deny)
    with pytest.raises(PermissionError, match="mock gate"):
        e._load_verified_test("mock", None, None)
    with pytest.raises(PermissionError, match="mock gate"):
        e._historical_results(None, None, None)


def test_shared_test_source_verification_is_read_only(tmp_path):
    sources = SimpleNamespace(ROOT=tmp_path, _MAIN_GA31="main", _PUBLISHED_GA31="published",
                              _SHARED_GA31_BLOBS={"views.py": "blob-a", "protocol.py": "blob-b"},
                              _verified_contents=Mock(), ensure_shared_sources=Mock(side_effect=AssertionError))
    e._verify_shared_test_sources(sources)
    assert sources._verified_contents.call_args_list == [
        call(tmp_path / root / filename, expected)
        for filename, expected in sources._SHARED_GA31_BLOBS.items() for root in ("main", "published")]
    sources.ensure_shared_sources.assert_not_called()
    for error in (FileNotFoundError("missing mock dependency"), ValueError("mismatched mock dependency")):
        sources._verified_contents.reset_mock(side_effect=True)
        sources._verified_contents.side_effect = error
        with pytest.raises(type(error), match="mock dependency"):
            e._verify_shared_test_sources(sources)
        sources._verified_contents.assert_called_once_with(tmp_path / "main/views.py", "blob-a")
        sources.ensure_shared_sources.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("profile,estimate", [("ML_A00", "4096"), ("KR_R5", "2560")])
@pytest.mark.parametrize("promoted", [True, False])
def test_frozen_commands_use_original_registered_key(tmp_path, profile, estimate, promoted):
    entry = dict(key=f"formal/{profile}/P/h0.25/bce/s2022/attempt_3", profile=profile)
    source_key = f"screen/{profile}/P/h0.25/bce/s2022/attempt_3" if promoted else entry["key"]
    if promoted:
        entry["promoted_from"] = source_key
    python = tmp_path / "python"
    roster_path = tmp_path / "roster.json"
    commands = f._commands(python, roster_path, entry, {"key": source_key})
    broker_prefix = [str(python), str(a.CONTROL / "gpu_broker.py"), "run", "--track", "T1", "--profile"]
    assert commands["reproduction_command"] == [*broker_prefix, profile, "--est-mib", estimate, "--",
        str(python), "-m", "experiments.mdmt_t1_selective_history.train", "--roster", str(roster_path), "--key", source_key]
    assert commands["evaluation_command"] == [*broker_prefix, "EVAL", "--est-mib", "4096", "--", str(python),
        str(a.HERE / "eval_test.py"), "--freeze", str(f.FREEZE), "--release", str(f.RELEASE), "--output", str(f.RESULTS)]
    with pytest.raises(ValueError, match="original training receipt"):
        f._commands(python, roster_path, entry, {"key": "wrong-key"})


@pytest.fixture
def interrupted_manifest(monkeypatch, tmp_path):
    from experiments.mdmt_t1_selective_history import provenance as p

    monkeypatch.setattr(a, "PRIVATE", tmp_path)
    monkeypatch.setattr(f, "FREEZE", tmp_path / "manifest.json")
    monkeypatch.setattr(f, "FILE_SHA", tmp_path / "manifest.sha256")
    monkeypatch.setattr(p, "assert_running", Mock())
    roster_path = tmp_path / "roster.json"
    entries, trajectories = {}, {}
    for profile in a.PROFILES:
        for arm in a.CORE:
            for seed in a.SEEDS:
                key = f"{profile}/{arm}/{seed}"
                entries[key] = dict(key=key)
                endpoint = dict(selected_model_hash="mock-state", selected_epoch=1, metrics={})
                trajectories[key] = dict(entry=entries[key], profile=profile, arm=arm, seed=seed,
                    selected=endpoint, receipt=endpoint.copy(), epoch_prefix=[dict(epoch=i) for i in range(1, 51)])
    document = dict(study_id=a.STUDY, track_id=a.TRACK, protocol_version=a.PROTOCOL, main_sha=a.MAIN,
                    design_sha256=a.DESIGN_SHA, split="validation", saved_weights=0, test_access_count=0,
                    trajectories=trajectories, evaluation_keys=sorted(trajectories), historical_references={},
                    historical_reuse_keys=[], budget=dict(formal_complete=30, formal_budget=30),
                    branch=dict(core_completed=30, status="READY", arms=[]), roster=dict(entries=entries),
                    roster_path=str(roster_path))
    document["freeze_hash"] = a.digest(document)
    a.exclusive_write(f.FREEZE, a.canonical(document))
    rebuild = Mock(return_value=copy.deepcopy(document))
    monkeypatch.setattr(f, "build_freeze", rebuild)
    return document, roster_path, rebuild


def test_interrupted_sidecar_requires_explicit_exact_recovery(interrupted_manifest, monkeypatch):
    from experiments.mdmt_t1_selective_history import selection

    document, roster_path, rebuild = interrupted_manifest
    original = f.FREEZE.read_bytes()
    inode = f.FREEZE.stat().st_ino
    locked = []

    @contextmanager
    def roster_lock(path):
        locked.append(path)
        yield

    monkeypatch.setattr(selection, "roster_lock", roster_lock)
    with pytest.raises(FileNotFoundError):
        f.verify_freeze(f.FREEZE)
    assert not f.FILE_SHA.exists()
    argv = ["--roster", str(roster_path), "--budget", "30"]
    with pytest.raises(ValueError, match="Freeze already exists"):
        f.main(argv)
    assert not f.FILE_SHA.exists()
    rebuild.assert_not_called()
    f.main([*argv, "--recover-sidecar"])
    assert locked == [roster_path, roster_path]
    rebuild.assert_called_once_with(roster_path, 30, recovering_sidecar=True)
    assert f.FILE_SHA.read_bytes() == (hashlib.sha256(original).hexdigest() + "\n").encode()
    assert f.FREEZE.read_bytes() == original and f.FREEZE.stat().st_ino == inode
    assert f.verify_freeze(f.FREEZE) == document
    with pytest.raises(ValueError, match="sidecar already exists"):
        f._recover_sidecar(roster_path, 30)


def test_sidecar_recovery_refuses_any_inconsistency(interrupted_manifest):
    document, roster_path, rebuild = interrupted_manifest
    original = f.FREEZE.read_bytes()
    with pytest.raises(ValueError, match="budget differs"):
        f._recover_sidecar(roster_path, 40)
    rebuild.assert_not_called()
    rebuild.return_value["extra"] = "changed receipt reconstruction"
    rebuild.return_value.pop("freeze_hash")
    rebuild.return_value["freeze_hash"] = a.digest(rebuild.return_value)
    with pytest.raises(ValueError, match="verified reconstruction"):
        f._recover_sidecar(roster_path, 30)
    assert not f.FILE_SHA.exists() and f.FREEZE.read_bytes() == original
    a.exclusive_write(f.FILE_SHA, b"incorrect digest\n")
    with pytest.raises(ValueError, match="sidecar already exists"):
        f._recover_sidecar(roster_path, 30)
    with pytest.raises(ValueError, match="file digest differs"):
        f.verify_freeze(f.FREEZE)
    assert f.FILE_SHA.read_bytes() == b"incorrect digest\n"
    assert f.FREEZE.read_bytes() == original


def test_sidecar_recovery_rejects_changed_body(interrupted_manifest):
    document, roster_path, rebuild = interrupted_manifest
    document["roster_path"] = str(roster_path.with_name("other.json"))
    changed = a.canonical(document)
    f.FREEZE.write_bytes(changed)
    with pytest.raises(ValueError, match="Freeze digest differs"):
        f._recover_sidecar(roster_path, 30)
    rebuild.assert_not_called()
    assert not f.FILE_SHA.exists() and f.FREEZE.read_bytes() == changed
