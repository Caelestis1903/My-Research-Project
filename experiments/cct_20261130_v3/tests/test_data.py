import json

import numpy as np
import pytest

from experiments.cct_20261130_v3 import data


def test_training_cache_allowlist_and_identity(tmp_path, monkeypatch):
    dataset = "movielens"
    root, plan, out = (tmp_path / name for name in ("cache", "plan", "out"))
    cache = root / dataset
    cache.mkdir(parents=True)
    plan.mkdir()
    raw = tmp_path / "raw.csv"
    raw.write_text("raw byte identity only\n")
    monkeypatch.setattr(data, "CORROBORATION", tmp_path / "none")
    x = np.zeros((6, len(data.source.MOVIELENS_COLUMNS)), dtype=np.float32)
    x[:, -1] = np.repeat((0, 1, 2), 2)
    y = np.repeat(np.array([[0., 0.], [1., 1.]], dtype=np.float32), 3, axis=0)
    features = data.source.FeatureSchema(dataset, data.source.MOVIELENS_COLUMNS, ("age",),
                                         data.source.MOVIELENS_SPARSE_COLUMNS,
                                         dict.fromkeys(data.source.MOVIELENS_SPARSE_COLUMNS, 3))
    (cache / "features.json").write_text(json.dumps(features.as_dict()))
    pinned = dict(raw_sha256=data.file_hash(raw), array_hashes={}, split_row_id_hashes={},
                  split_row_fingerprints={}, encoder_hash="", scaler_hash="")
    for index, (split, prefix) in enumerate((("train", "train"), ("validation", "val"))):
        ids = np.arange(6 * index, 6 * (index + 1), dtype=np.int64)
        for field, value in zip(data.FIELDS, (x, y, ids)):
            np.save(cache / f"{split}_{field}.npy", value)
        pinned["array_hashes"].update({f"{prefix}_x": data.source.array_hash(x),
                                       f"{prefix}_y": data.source.array_hash(y)})
        pinned["split_row_id_hashes"][split] = data.source.row_ids_hash(ids)
        pinned["split_row_fingerprints"][split] = data.source.split_row_fingerprint(x, y, ids)
    (plan / "source_manifest.json").write_text(json.dumps(dict(expected_train_validation_identities={dataset: pinned})))
    (plan / "protocol.json").write_text(json.dumps(dict(datasets={dataset: dict(
        train_rows=6, validation_rows=6, train_domain_counts=[2, 2, 2], raw_csv=str(raw))})))
    original = data.np.load
    paths = []

    def collect(filename, **kwargs):
        paths.append(filename.name)
        assert kwargs == dict(mmap_mode="r", allow_pickle=False)
        return original(filename, **kwargs)

    monkeypatch.setattr(data.np, "load", collect)
    report = data.prepare_train_validation_cache(plan, out, cache_root=root)
    audit = out / "DATA_AUDIT.json"
    bundle = data.load_train_validation(dataset, audit, plan=plan)
    assert set(paths) == set(data.CACHE_FILES) - {"features.json"}
    assert report["datasets"][dataset]["test_loaded"] is False
    assert bundle.data_hash == report["datasets"][dataset]["data_hash"]
    assert isinstance(bundle.train_x, np.memmap) and not bundle.train_x.flags.writeable
    bad = x.copy()
    bad[0, 0] = 1.
    np.save(cache / "train_x.npy", bad)
    with pytest.raises(ValueError, match="array_hashes"):
        data.load_train_validation(dataset, audit, plan=plan)
