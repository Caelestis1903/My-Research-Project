import numpy as np
import pytest

from common.config import DATA_MANIFEST, HOLDOUT, OFFICIAL
from common.data_whitelist import _verify_arrays, array_hash, load_dataset


@pytest.mark.parametrize("dataset,protocol,rows,eval_rows", [
    ("kuairand", HOLDOUT, 1905825, 100307),
    ("kuairand", OFFICIAL, 2006132, 250767),
    ("movielens", OFFICIAL, 800167, 100021),
])
def test_frozen_sets(dataset, protocol, rows, eval_rows):
    data = load_dataset(DATA_MANIFEST, dataset, protocol)
    fit_ids = data.fit.row_ids[data.fit.indices]
    eval_ids = data.evaluation.row_ids[data.evaluation.indices]
    assert (len(fit_ids), len(eval_ids)) == (rows, eval_rows)
    assert np.all(eval_ids[1:] > eval_ids[:-1])
    assert not np.intersect1d(fit_ids, eval_ids).size
    assert data.fit.x.mode == "r" and data.evaluation.y.mode == "r"
    assert not data.fit.indices.flags.writeable
    assert data.test_access_count == 0
    if protocol == HOLDOUT:
        assert data.fit.row_id_hash == "3adcbe4d0acf60d6c121193ab49f4dc98b0a9f0042e337869cb33bc134a90f3a"
        assert data.evaluation.row_id_hash == "f07fcc71b7c683b820a5f7ddc28793fd334fff6df24d31a41f8f52de13d1720c"
        assert len(np.union1d(fit_ids, eval_ids)) == len(data.fit.row_ids)
    if dataset == "movielens":
        assert np.array_equal(data.valid_cells, [[True, False], [True, True], [True, True]])
        assert data.dataset_spec["age_mean"] == 0.5295035138125266
        assert data.dataset_spec["age_std"] == 0.2138662715335237
        assert "d0t1" not in data.evaluation.supports
    else:
        assert data.valid_cells.all()


@pytest.mark.parametrize("row,message", [
    ([np.nan, 0], "Nonfinite features"),
    ([0, 3], "Invalid domain IDs"),
    ([2, 0], "Invalid categorical IDs"),
    ([0.25, 0], "Invalid categorical IDs"),
])
def test_invalid_feature_boundary(row, message):
    x = np.array([row], dtype=np.float32)
    y = np.array([[0, 1]], dtype=np.float32)
    ids = np.array([2], dtype=np.int64)
    manifest = {
        "features": {"columns": ["id", "domain"], "domain_column": "domain",
                     "vocab_sizes": {"id": 2, "domain": 3}},
        "split_rows": {"train": 1},
        "array_hashes": {"train_x": array_hash(x), "train_y": array_hash(y)},
        "split_row_id_hashes": {"train": array_hash(ids)},
        "split_row_fingerprints": {"train": array_hash(x, y, ids)},
    }
    with pytest.raises(ValueError, match=message):
        _verify_arrays(x, y, ids, manifest, "train")
