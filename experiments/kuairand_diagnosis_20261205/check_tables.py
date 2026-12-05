"""Small end-to-end check of table logic using synthetic Validation scalars."""

from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from . import build_tables as t

DIGEST = "a" * 64


def synthetic_row(arm, readout, seed, epoch):
    updates = 1960 if arm in (t.A1, t.A2) else 49
    gain = (seed - 2023) / 1024 if arm == t.A2 and readout == "ema_equiv" else 0
    aucs = [.625 + gain] * 6 if epoch in (1, 10) else [.5 + gain] * 6
    if 2 <= epoch <= 7:
        aucs[epoch - 2] = .875 + gain
    losses = [.5 - gain] * 6
    row = {"arm": arm, "readout": readout, "seed": seed, "epoch": epoch, "split": "validation",
           "dataset": "kuairand", "test_access_count": 0, "model_hash": DIGEST, "init_hash": DIGEST,
           "row_order_hash": DIGEST, "data_hash": t.CURRENT_DATA_HASH, "source_hash": DIGEST,
           "config_hash": DIGEST, "trajectory_id": DIGEST, "updates": updates,
           "optimizer_steps": updates * epoch, "exposure_rows": t.EXPOSURE, "covered_rows": t.COVERED[arm],
           "train_objective": '{"loss": 1.0}', "training_seconds": 50, "train_seconds": 1,
           "validation_seconds": 0.5, "wall_seconds": 1.5, "worst_cell_auc": min(aucs)}
    for i, cell in enumerate(t.CELLS):
        row.update({f"{cell}_n": t.COUNTS[i // 2], f"{cell}_positives": t.POSITIVES[i]})
    for metric, values in (("auc", aucs), ("logloss", losses)):
        row.update({f"{cell}_{metric}": value for cell, value in zip(t.CELLS, values)})
        domains = [mean(values[2*i:2*i+2]) for i in range(3)]
        row.update({f"{domain}_{metric}": value for domain, value in zip(t.DOMAINS, domains)})
        row.update({f"{task}_{metric}": mean(values[i::2]) for i, task in enumerate(t.TASKS)})
        row[f"macro_{metric}"] = mean(values)
        row[f"sample_weighted_cell_{metric}"] = sum(n * v for n, v in zip(t.COUNTS, domains)) / sum(t.COUNTS)
    row.update(task0_pooled_auc=.875, task1_pooled_auc=.625, pooled_task_mean_auc=.75,
               task0_pooled_logloss=.5, task1_pooled_logloss=.5, pooled_logloss=.5)
    return row


def job_rows(arm, seed):
    return [synthetic_row(arm, readout, seed, epoch)
            for readout in t.ARMS[arm] for epoch in t.EPOCHS]


def check():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        references, runs, output = (root / name for name in ("references", "runs", "output"))
        references.mkdir()
        archives = {
            "reference_validation_epochs.csv": [row for arm in t.REFERENCE_ARMS for seed in t.SEEDS
                                               for row in job_rows(arm, seed)],
            "hypergate_online_anchor.csv": [synthetic_row(t.A2, t.ONLINE, seed, epoch)
                                            for seed in t.SEEDS for epoch in t.EPOCHS],
        }
        for name, rows in archives.items():
            t.write_csv(references / name, rows)
        t.write_json(references / "reuse_manifest.json", {
            "outputs": {name: t.sha256(references / name) for name in archives},
            "same_coverage_gd02": True,
            "costs": [{"arm": arm, "seed": seed, "training_seconds": 50}
                      for arm in t.REFERENCE_ARMS for seed in t.SEEDS],
        })
        for arm in t.NEW_ARMS:
            for seed in t.SEEDS:
                run = runs / f"{arm}-{seed}"
                run.mkdir(parents=True)
                rows = job_rows(arm, seed)
                csv_path = run / "validation_epochs.csv"
                t.write_csv(csv_path, rows)
                receipt = {key: rows[0][key] for key in
                           ("arm", "seed", "dataset", "split", "data_hash", "source_hash", "config_hash",
                            "init_hash", "trajectory_id", "training_seconds", "test_access_count")}
                t.write_json(run / "_SUCCESS.json", {
                    **receipt, "complete": True, "epochs": 50, "row_count": len(rows),
                    "csv_sha256": t.sha256(csv_path), "device": "fixture", "device_name": "fixture",
                    "wall_seconds": 80, "validation_seconds": 25,
                    "optimizer_steps": rows[-1]["optimizer_steps"],
                    "exposure_rows": 50 * t.EXPOSURE, "covered_rows": 50 * t.COVERED[arm],
                    "selected": {row["readout"]: {key: row[key] for key in ("epoch", "model_hash", "macro_auc")}
                                 for row in rows if row["epoch"] == 1},
                })
        t.build(runs, references, output)
        main = t.read_csv(output / "selected_summary.csv")
        assert len(t.read_csv(output / "validation_epochs.csv")) == 4000
        assert len(main) == 16 and all(int(row["epoch_mean"]) == 1 for row in main)
        assert all(float(row[t.POOLED_AUC]) == .75 for row in main)
        assert len(t.read_csv(output / "trajectory_costs.csv")) == 35
        paired = {(row["comparison"], row["metric"]): row
                  for row in t.read_csv(output / "paired_summary.csv")}
        ema = paired["hypergate_ema_equiv_vs_online", "macro_auc"]
        assert ema["positive_seed_count"] == "3"
        assert float(ema["delta_mean"]) == 1 / 1024
        assert float(ema["delta_ci95_lo"]) < 0 < float(ema["delta_ci95_hi"])
        assert paired["hypergate_ema_equiv_vs_online", "macro_logloss"]["improved_seed_count"] == "3"
        assert ("b2_vs_attached_d02_fixed_ema", "d0t0_auc") in paired
        peaks = t.read_csv(output / "asynchrony_seed.csv")[0]
        assert float(peaks["unified_auc"]) == .625
        assert float(peaks["domain_oracle_auc"]) == .6875
        assert float(peaks["cell_oracle_auc"]) == .875
        assert peaks["domain0_macro_peak_epoch"] == "2" and peaks["d0t1_peak_epoch"] == "3"
        manifest = t.read_json(output / "run_manifest.json")
        assert len(manifest["runs"]) == 20 and manifest["test_access_count"] == 0


if __name__ == "__main__":
    check()
    print("Validation table smoke passed")
