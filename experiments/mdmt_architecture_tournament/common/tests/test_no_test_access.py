import json

import pytest

from common import atomic_io, data_whitelist
from common.config import DATA_MANIFEST, INPUT_FILES, OFFICIAL


def test_loader_opens_only_literal_allowlist(monkeypatch):
    opened = []
    original = data_whitelist.file_sha256

    def traced(path):
        opened.append(path)
        return original(path)

    monkeypatch.setattr(data_whitelist, "file_sha256", traced)
    with pytest.raises(ValueError, match="pinned"):
        data_whitelist.load_dataset(DATA_MANIFEST.parent / "unregistered.json", "movielens", OFFICIAL)
    assert opened == []
    bundle = data_whitelist.load_dataset(DATA_MANIFEST, "movielens", OFFICIAL)
    inputs = DATA_MANIFEST.parent / "train_validation_inputs" / "movielens"
    assert opened == [DATA_MANIFEST, *(inputs / file for file in INPUT_FILES)]
    assert bundle.test_access_count == 0


def test_atomic_worker_write_boundary(monkeypatch, tmp_path):
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", tmp_path / "suite")
    allowed = tmp_path / "suite" / "scheme_2" / "runs" / "attempt1"
    allowed.mkdir(parents=True)
    with pytest.raises(ValueError, match="outside"):
        atomic_io.write_json(tmp_path / "run_manifest.json", {})
    with pytest.raises(ValueError, match="outside"):
        atomic_io.write_json(allowed / "weights.pth", {})
    link = allowed / "linked"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="declared root"):
        atomic_io.write_json(link / "run_manifest.json", {})

    dest = allowed / "run_manifest.json"
    atomic_io.write_json(dest, {"epochs": 50})
    with pytest.raises(ValueError):
        atomic_io.write_json(dest, {"value": float("nan")})
    assert json.loads(dest.read_text()) == {"epochs": 50}
    assert set(allowed.iterdir()) == {dest, link}
