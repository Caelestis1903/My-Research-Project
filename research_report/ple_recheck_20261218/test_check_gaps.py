from decimal import Decimal
import json

import pytest

from check_gaps import PAPER, METRICS, SEEDS, gap_rows, summarize


def test_summarize():
    values = [Decimal(value) for value in ("0.49", "0.495", "0.50", "0.505", "0.51")]
    result = summarize(values, Decimal("0.5"))
    assert result["mean"] == Decimal("0.5")
    assert result["sample_sd"] == Decimal("0.0000625").sqrt()
    assert result["delta"] == result["relative_pct"] == 0
    assert result["seed_relative_pct_min"] == -2
    assert result["seed_relative_pct_max"] == 2
    assert result["within_abs_1_5_pct"]


def test_inclusive_boundary():
    paper = Decimal("0.7518")
    for value, expected, percent in (("0.740523", True, -1.5), ("0.763077", True, 1.5),
                                     ("0.7405229999999", False, None), ("0.7630770000001", False, None)):
        result = summarize([Decimal(value)] * 5, paper)
        assert result["within_abs_1_5_pct"] is expected
        if percent is not None:
            assert result["relative_pct"] == Decimal(str(percent))


def test_frozen_scopes(tmp_path):
    old, new = tmp_path / "historical", tmp_path / "recheck"
    for dataset, papers in PAPER.items():
        for root, candidate in ((old, 1), (new, "R2")):
            directory = root / dataset
            directory.mkdir(parents=True)
            frozen = dict(model="PLE", dataset=dataset, seeds=SEEDS)
            choice = dict(index=1) if root == old else dict(id="R2")
            if root == old:
                frozen["winner"] = 1
            else:
                frozen.update(paper_lr_winner="R2", unified_winner="C1" if dataset == "movielens" else "R2")
            scores = {}
            for metric, paper in zip(METRICS, papers, strict=True):
                misses = (root == new) == (dataset == "movielens")
                value = float(paper) + (0.02 if misses else 0)
                scores.update({f"d{d}t{t}_{metric}": value for d in range(3) for t in range(2)})
                scores[f"macro_{metric}"] = value
            selection = dict(epoch=3, validation=scores, state_sha256=["synthetic"] * 3)
            config = {"lr": 0.01}
            choice.update(config=config, seeds=[dict(seed=s, selection=selection) for s in SEEDS])
            frozen["candidates"] = [choice]
            (directory / "CONFIGURATION_FROZEN.json").write_text(json.dumps(frozen))
            for seed in SEEDS:
                endpoint = dict(model="PLE", dataset=dataset, role="test", seed=seed,
                                candidate=candidate, config=config, selection=selection, metrics=scores)
                path = directory / f"seed_{seed}.json"
                path.write_text(json.dumps(endpoint))
    rows = gap_rows(old, new)
    assert len(rows) == 12
    assert all(row["all_four_status"] == ("PASS" if row["scope"] == "unified" else "FAIL") for row in rows)
    assert all(row["candidate"] == ("C1" if row["dataset"] == "movielens" else "R2")
               for row in rows if row["scope"] == "unified")
    endpoint["selection"]["epoch"] = 4
    path.write_text(json.dumps(endpoint))
    with pytest.raises(ValueError, match="differs from the frozen selection"):
        gap_rows(old, new)
