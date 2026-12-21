"""Audit and summarize already frozen scalar results for the budget analysis."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SEEDS = (2022, 2023, 2024, 2025, 2026)
T95 = 2.7764451051977987
METRICS = ("macro_auc", "macro_logloss")


def table(name):
    return pd.read_csv(ROOT / (name + ".csv"), float_precision="round_trip", low_memory=False)


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, lineterminator="\n")


def state_id(value):
    if not value.startswith(("[", "{")):
        return value
    blob = json.dumps(json.loads(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def test_pairs():
    data = table("paired_seed")
    expected = table("paired_summary")
    keys = ["source", "scope", "role", "dataset", "model", "config", "readout", "split",
            "stage", "comparison", "reference_source", "reference_model", "reference_config",
            "reference_readout", "reference_stage", "measure", "region", "metric"]
    assert (data.value - data.reference_value == data.delta).all()
    data["win"] = np.where(data.metric == "auc", data.delta > 0, data.delta < 0)
    data["tie"] = data.delta == 0
    grouped = data.groupby(keys, dropna=False).agg(
        avg=("delta", "mean"), sd=("delta", "std"), w=("win", "sum"), tie=("tie", "sum"),
        members=("seed", lambda s: tuple(sorted(s)))).reset_index()
    groups = grouped[grouped.members == SEEDS]
    paired = groups.merge(expected, on=keys, validate="1:1")
    assert len(paired) == len(groups) == len(expected) and (paired.n == 5).all()
    width = T95 * paired.sd / math.sqrt(5)
    for a, b in [(paired.avg, paired.mean_delta), (paired.sd, paired.sample_sd),
                 (paired.avg - width, paired.t95_low), (paired.avg + width, paired.t95_high)]:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)
    assert (paired.w == paired.wins).all() and (paired.tie == paired.ties).all()
    assert (paired.losses == 5 - paired.w - paired.tie).all()
    print("Verified five-seed paired summaries", len(paired))


def compare(a, b):
    d = a - b
    width = T95 * d.std(ddof=1) / math.sqrt(5)
    return dict(mean_delta=d.mean(), sd=d.std(ddof=1), ci95_low=d.mean() - width,
                ci95_high=d.mean() + width, positive=int((d > 0).sum()),
                ties=int((d == 0).sum()), negative=int((d < 0).sum()))


def audit():
    valid, test, path = map(table, ("validation_selected", "test_selected", "extension_path"))
    final = path.loc[path.accepted_final].set_index("key", verify_integrity=True)
    assert len(final) == 24 and (final.selected_epoch < final.last_epoch).all()
    assert path.prefix_verified.all() and (path.status == "complete").all()
    v = valid[valid.key.isin(final.index) & valid.stage.isin(["historical", "prefix", "extended"])]
    v = v.set_index(["key", "stage"], verify_integrity=True)
    assert len(v) == 3 * len(final)
    t = test[(test.source == "EXP088") & (test.role == "primary")]
    t = t.set_index(["key", "stage"], verify_integrity=True)
    rows = []
    for key, run in final.sort_index().iterrows():
        visits = path[path.key == key].sort_values("cap")
        region = "domain2_macro" if run.role == "domain" else "macro"
        last = v.loc[(key, "extended"), :]
        assert last.selected_epoch == run.selected_epoch and last.last_epoch == run.last_epoch
        row = dict(key=key, dataset=run.dataset, model=run.model, role=run.role, seed=run.seed,
                   metric_region=region, original_best=run.original_selected_epoch,
                   original_cap=run.original_cap, extension_caps=" -> ".join(map(str, visits.cap)),
                   final_cap=run.cap, best=run.selected_epoch, last=run.last_epoch,
                   returned=int(run.returned_epoch) if pd.notna(run.returned_epoch) else None,
                   stop_reason=run.stop_reason, source=last.endpoint_source,
                   residual_boundary=bool(run.selected_epoch == run.last_epoch))
        for metric in ("auc", "logloss"):
            name = region + "_" + metric
            initial = v.at[(key, "historical"), name]
            prefix = v.at[(key, "prefix"), name]
            assert math.isfinite(initial) and math.isclose(prefix, initial, abs_tol=1e-14, rel_tol=0)
            row.update({f"validation_old_{metric}": initial, f"validation_prefix_{metric}": prefix,
                        f"validation_new_{metric}": last[name],
                        f"validation_delta_{metric}": last[name] - prefix})
            if run.role == "primary":
                a, b = (t.at[(key, st), name] for st in ("historical", "extended"))
                row.update({f"test_old_{metric}": a, f"test_new_{metric}": b, f"test_delta_{metric}": b - a})
            else:
                assert key not in t.index.get_level_values("key")
        rows.append(row)
    selected = pd.DataFrame(rows)
    selected["returned"] = selected.returned.astype("Int64")
    save(selected, "final_24")
    base = valid[(valid.source == "EXP088") & (valid.role == "primary")]
    base = base.set_index(["key", "stage"], verify_integrity=True)
    joined = []
    for key in sorted(set(t.index.get_level_values("key"))):
        history, prefix, updated = (base.loc[(key, s), :] for s in ("historical", "prefix", "extended"))
        assert history.selected_epoch == prefix.selected_epoch
        assert state_id(history.state_hash) == state_id(prefix.state_hash)
        assert updated.selected_epoch < updated.last_epoch
        row = dict(dataset=history.dataset, model=history.model, seed=history.seed, key=key,
                   triggered=key in final.index, old_cap=history.current_cap, new_cap=updated.current_cap,
                   old_best=history.selected_epoch, old_last=history.last_epoch,
                   new_best=updated.selected_epoch, new_last=updated.last_epoch,
                   test_source=t.at[(key, "extended"), "endpoint_source"])
        for s, val, label in [("historical", history, "old"), ("extended", updated, "new")]:
            ev = t.loc[(key, s), :]
            assert val.selected_epoch == ev.selected_epoch
            assert state_id(val.state_hash) == state_id(ev.state_hash)
            row[label + "_state_id"] = state_id(ev.state_hash)
            for name in METRICS:
                row[f"validation_{label}_{name}"] = val[name]
                row[f"test_{label}_{name}"] = ev[name]
        for split in ("validation", "test"):
            for name in METRICS:
                row[f"{split}_delta_{name}"] = row[f"{split}_new_{name}"] - row[f"{split}_old_{name}"]
                if not row["triggered"]:
                    assert row[f"{split}_delta_{name}"] == 0
        joined.append(row)
    assert len(joined) == 70 and sum(r["triggered"] for r in joined) == 13
    save(joined, "formal_70")
    print("Verified Validation and Test epochs and canonical route identities", len(joined), "x 2 stages")
    return pd.DataFrame(joined)


def ranks(joined):
    rankings, flips = [], []
    for dataset, panel in joined.groupby("dataset"):
        for split in ("validation", "test"):
            metrics = {}
            for stage in ("old", "new"):
                a = panel.pivot(index="seed", columns="model", values=f"{split}_{stage}_macro_auc")
                l = panel.pivot(index="seed", columns="model", values=f"{split}_{stage}_macro_logloss")
                assert tuple(a.index) == SEEDS and a.shape == (5, 7) and not a.isna().values.any()
                order = a.mean().rank(ascending=False, method="min").astype(int)
                metrics[stage] = a, l, order
            old_a, old_l, old_r = metrics["old"]
            new_a, new_l, new_r = metrics["new"]
            for model in new_r.sort_values().index:
                row = dict(dataset=dataset, split=split, model=model, old_rank=old_r[model],
                           new_rank=new_r[model])
                for name, h, e in [("auc", old_a, new_a), ("logloss", old_l, new_l)]:
                    row[f"old_{name}"] = h[model].mean()
                    row[f"new_{name}"] = e[model].mean()
                    row[f"delta_{name}"] = (e[model] - h[model]).mean()
                rankings.append(row)
                for other in new_r.index:
                    if new_r[model] < new_r[other] and old_r[model] > old_r[other]:
                        for stage, (a, l, _) in metrics.items():
                            for name, df in [("auc", a), ("logloss", l)]:
                                flips.append(dict(dataset=dataset, split=split, stage=stage, metric=name,
                                                  model=model, reference=other,
                                                  **compare(df[model], df[other])))
    save(rankings, "formal_ranks")
    save(flips, "rank_changes")


if __name__ == "__main__":
    test_pairs()
    ranks(audit())
