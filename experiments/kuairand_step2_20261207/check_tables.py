"""Mechanical checks of the Step 2 table/route interface using temporary scalar receipts."""

import tempfile
from decimal import Decimal
from pathlib import Path

import build_tables as t


def make_receipts(root, arm, regularizer, value, refs):
    # Use frozen seed/epoch identities; every Validation metric below is a fixture value.
    baseline = t.A2 if arm in (t.HG, t.BAL_HG) else t.A1
    for seed in t.SEEDS:
        directory = root / arm / f"s{seed}" / "attempt1"
        directory.mkdir(parents=True)
        template = refs[baseline, t.FAST, seed]
        identity = {k: template[0][k] for k in ("data_hash", "init_hash", "source_hash", "config_hash")}
        identity.update(arm=arm, seed=seed, split="validation", dataset="kuairand", test_access_count=0,
                        trajectory_id=f"{arm}_{seed}")
        config = dict(regularizer=regularizer, dombal=arm in (t.BAL_PERTURB, t.BAL_TRUST, t.BAL_HG))
        t.previous.write_json(directory / "run_manifest.json", dict(**identity, config=config))
        rows = []
        for row in template:
            epoch = row["epoch"]
            for readout in (t.ONLINE, t.FAST):
                # Two exact maxima per readout, with independently chosen peak epochs.
                peaks = (10, 12) if readout == t.ONLINE else (11, 19)
                auc = value if epoch in peaks else value - Decimal(".05")
                metrics = {k: auc if k.endswith("_auc") else Decimal(".4") for k in t.METRICS}
                rows.append(dict(row, **identity) | metrics | dict(
                    epoch=epoch, readout=readout, best_epoch=peaks[0], selected=int(epoch == peaks[0]),
                    train_seconds=1., validation_seconds=.25, wall_seconds=2., training_seconds=50.,
                ))
        path = directory / "validation_epochs.csv"
        t.previous.write_csv(path, rows)
        t.previous.write_json(directory / "_SUCCESS.json", dict(
            **identity, complete=True, epochs=50, row_count=100, csv_sha256=t.previous.sha256(path),
            training_seconds=50., validation_seconds=12.5, wall_seconds=105., exposure_rows=100306600,
            optimizer_steps=98000,
        ))


def main():
    d = Decimal
    assert t.choose_regularizer(d(0), d(0)) == "trust"
    assert t.choose_regularizer(d("-.003"), d("-.001")) == "perturb"
    assert t.perturb_trigger(dict(delta_mean=d(".0015"), ci95_lo=d(".0001")))
    assert not t.perturb_trigger(dict(delta_mean=d(".0015"), ci95_lo=d(0)))
    assert not t.perturb_trigger(dict(delta_mean=d(".0014999999999999"), ci95_lo=d(".001")))
    assert not t.balance_trigger(dict(delta_mean=d(".0009999999999999")))

    # Compare a hand-calculated non-degenerate interval with the one reported by pair().
    selected = {}
    for i, seed in enumerate(t.SEEDS):
        for arm, value in ((t.WD, d(".62")), (t.TRUST, d(".62") + (i-2) * d(".001"))):
            selected[arm, t.FAST, seed] = dict(epoch=10, **dict.fromkeys(t.METRICS, value))
    _, stats = t.pair(selected, t.TRUST, t.WD)
    assert stats["delta_mean"] == 0 and stats["wins"] == "2/5"
    assert abs(float(stats["ci95_hi"]) - 0.0019632431614726105) < 1e-12
    assert stats["ci95_lo"] == -stats["ci95_hi"]

    for seed in t.SEEDS:
        for arm, readout, value in ((t.A2, t.ONLINE, ".618"), (t.A2, t.FAST, ".62"),
                                    (t.WD, t.FAST, ".618"), (t.HG, t.FAST, ".621")):
            selected[arm, readout, seed] = dict(epoch=10, **dict.fromkeys(t.METRICS, d(value)))
    b = t.route_result(selected, [t.WD], d(0), False)[0]
    a = t.route_result(selected, [t.HG], d(".003"), True)[0]
    assert not b["mean_meets_target"] and not b["ci95_meets_target"]
    assert a["mean_meets_target"] and a["ci95_meets_target"] and a["vs_a2_fast"]["delta_mean"] == d(".001")

    refs, _ = t.references(t.previous.REPORT)
    with tempfile.TemporaryDirectory() as temp:
        runs, output = Path(temp) / "runs", Path(temp) / "tables"
        def build(stage):
            t.build(stage, runs, t.previous.REPORT, output)
            subdir = output if stage == "final" else output / stage
            return t.previous.read_json(subdir / "routing.json")

        for arm, reg, value in zip(t.BASE, ("none", "trust", "perturb", "trust"),
                                   (".62", ".621", ".6225", ".6211"), strict=True):
            make_receipts(runs, arm, reg, d(value), refs)
        gate = build("preoptional")
        assert gate["run_dombal_perturb"] and gate["perturb_minus_trust"]["delta_mean"] == .0015
        make_receipts(runs, t.BAL_PERTURB, "perturb", d(".6235"), refs)
        route = build("stage21")
        assert route["regularizer"] == "perturb" and route["stage22_arms"] == [t.HG, t.BAL_HG]
        assert route["dombal_comparison"]["reference_arm"] == t.PERTURB
        assert route["dombal_comparison"]["delta_mean"] == .001
        digest = t.previous.sha256(output / "stage21/selected_summary.csv")
        for arm in route["stage22_arms"]:
            make_receipts(runs, arm, "perturb", d(".65"), refs)
        final = build("final")
        assert digest == t.previous.sha256(output / "stage21/selected_summary.csv")
        assert [row["arm"] for row in final["route_a"]] == [t.HG, t.BAL_HG]
        costs = t.previous.read_csv(output / "trajectory_costs.csv")
        assert len(costs) == 45 and len({(c["arm"], c["seed"]) for c in costs}) == 45
        assert len(t.previous.read_csv(output / "validation_epochs.csv")) == 4250
        assert len(t.previous.read_csv(output / "paired_seed.csv")) == 5 * (15 + 4 + 4)
        selected = t.previous.read_csv(output / "selected_seed.csv")
        assert len(selected) == 85
        for row in selected:
            if row["arm"].startswith("S2_"):
                assert int(row["epoch"]) == (10 if row["readout"] == t.ONLINE else 11)
                assert float(row["full_wall_seconds"]) == 105.0

        # Perturb wins below its supplement gate; only matched Trust supplies the balance contrast.
        second = Path(temp) / "fallback"
        for arm, reg, value in zip(t.BASE, ("none", "trust", "perturb", "trust"),
                                   (".62", ".615", ".616", ".616"), strict=True):
            make_receipts(second, arm, reg, d(value), refs)
        t.build("stage21", second, t.previous.REPORT, output)
        fallback = t.previous.read_json(output / "stage21/routing.json")
        assert fallback["both_under_wd"] and not fallback["run_dombal_perturb"]
        assert fallback["regularizer"] == "perturb" and fallback["run_hg_dombal"]
        assert fallback["dombal_comparison"]["reference_arm"] == t.TRUST
        assert [r["arm"] for r in fallback["route_b"]] == [t.WD]
    print("PASS: Validation tables, paired t interval, exact boundaries, both routing paths and stage retention")


if __name__ == "__main__":
    main()
