"""Small, directly readable Fast EMA extracts of the frozen paired tables."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
SEEDS = list(range(2022, 2027))
CELLS = [f"d{d}t{t}" for d in range(3) for t in range(2)]


def read(name):
    data = pd.read_csv(TABLES / name, float_precision="round_trip")
    return data.loc[(data.readout == "ema_fast") & data.endpoint_rule.eq("selected")].copy()


def compact(kind):
    factors = kind == "factorial"
    seeds = read(kind + "_seed.csv")
    summary = read(kind + "_summary.csv")
    ids = ["profile", "split", "readout"]
    if factors:
        ids += ["effect"]
        terms = {"direction": (seeds.A6 - seeds.A2 + (seeds.A5 - seeds.A3)) / 2,
                 "target": (seeds.A3 - seeds.A2 + (seeds.A5 - seeds.A6)) / 2,
                 "interaction": seeds.A5 - seeds.A3 - seeds.A6 + seeds.A2}
        assert set(seeds.effect) == set(terms)
        for key, calculated in terms.items():
            mask = seeds.effect.eq(key)
            np.testing.assert_allclose(seeds.delta[mask], calculated[mask], rtol=0, atol=1e-15)
    else:
        ids += ["comparison_kind", "arm_variant", "reference_arm_variant", "reference_readout"]
        np.testing.assert_allclose(seeds.delta, seeds.candidate - seeds.reference, rtol=0, atol=1e-15)
    results = []
    for metric in ("auc", "logloss"):
        item = "macro_" + metric
        rows = seeds[seeds.metric.eq(item)]
        stats = summary[summary.metric.eq(item)].set_index(ids, verify_integrity=True)
        assert (stats.n == 5).all()
        fields = ["mean", "sd", "ci95_low", "ci95_high", "wins", "ties", "losses"]
        if not factors:
            fields[:0] = ["candidate_mean", "reference_mean"]
        out = stats[fields].rename(columns={"mean": "mean_delta", "sd": "paired_sd"}).copy()
        out["metric"] = item
        for col in (["delta"] if factors else ["delta", "candidate", "reference"]):
            values = rows.pivot(index=ids, columns="seed", values=col)
            assert list(values.columns) == SEEDS
            values = values.reindex(out.index)
            assert not values.isna().any().any()
            avg, sd = values.mean(axis=1), values.std(axis=1)
            if col == "delta":
                np.testing.assert_allclose(out.mean_delta, avg, rtol=0, atol=1e-15)
                np.testing.assert_allclose(out.paired_sd, sd, rtol=0, atol=1e-15)
                width = sd * 2.7764451051977987 / np.sqrt(5)
                np.testing.assert_allclose(out.ci95_low, avg - width, rtol=0, atol=1e-15)
                np.testing.assert_allclose(out.ci95_high, avg + width, rtol=0, atol=1e-15)
                wins = (values > 0 if metric == "auc" else values < 0).sum(axis=1)
                assert (out.wins == wins).all()
            else:
                np.testing.assert_allclose(out[col + "_mean"], avg, rtol=0, atol=1e-15)
                out[col + "_sd"] = sd
            out = out.join(values.add_prefix(col + "_"))
        for cell in CELLS:
            values = summary.loc[summary.metric.eq(cell + "_" + metric)].set_index(ids)
            out[cell + "_delta"] = values["mean"]
        assert out.notna().all().all()
        np.testing.assert_allclose(out[[c + "_delta" for c in CELLS]].mean(axis=1), out.mean_delta,
                                   rtol=0, atol=1e-15)
        results.append(out.reset_index())
    final = pd.concat(results)
    final = final[ids + ["metric"] + [k for k in final if k not in ids + ["metric"]]]
    final.sort_values(ids + ["metric"]).to_csv(HERE / ("fast_" + kind + ".csv"),
                                                index=False, lineterminator="\n")
    print(kind, len(final))


if __name__ == "__main__":
    compact("paired")
    compact("factorial")
