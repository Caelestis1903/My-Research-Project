"""Exercise receipt validation, full readout selection and registered routing with scalar fixtures."""
import hashlib
import subprocess
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from experiments.kuairand_diagnosis_20261205.check_tables import synthetic_row

from . import build_tables as t
from . import worker

D = Decimal


def rejects(fn, *args):
    try:
        fn(*args)
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError(f"Expected rejection by {fn.__name__}")


def boundary_summary(arm, seeds):
    m3 = arm in (t.D1, t.D2, t.D3)
    return dict(arm=arm, seeds=list(seeds), d2_mean=D(".0025" if m3 else "-.0025"),
                d2_positive=len(seeds) if m3 else 0, d2_negative=0 if m3 else len(seeds),
                d1_mean=D("-.001"), e50_macro_auc=D(".690"))


def check_gates():
    rows = [boundary_summary(arm, t.A_SEEDS) for arm in t.ARMS]
    ruling = t.decision(rows, "1a", t.ARMS)
    assert ruling["eligible_arms"] == list(t.ARMS) and ruling["add_seeds"] == [2025, 2026]
    assert ruling["followup_triggers"]["adamw_frequency_aware_wd"]
    assert ruling["followup_triggers"]["combined_d2_d3_five_seeds"]
    rows[0]["e50_macro_auc"] -= D("1e-16")
    rows[1]["d1_mean"] -= D("1e-16")
    rows[2]["d2_positive"] = 2
    rows[3]["d2_mean"] = D(".003")
    rows[4]["d2_mean"] += D("1e-16")
    result = t.decision(rows, "1a", t.ARMS)
    assert result["status"] == "no_arm_qualifies" and all(result["reasons"].values())
    for row in rows:
        row["d2_mean"] = D(".00149999999999999")
    assert t.decision(rows, "1a", t.ARMS)["mode4"]
    rows[-1]["d2_mean"] = D("-.0015")
    assert not t.decision(rows, "1a", t.ARMS)["mode4"]
    rejects(t.decision, rows[:-1], "1a", t.ARMS)
    rows = [boundary_summary(a, t.SEEDS) for a in (t.D1, t.D4)]
    rows[0]["d2_positive"] = 4
    rows[1]["d2_negative"] = 3
    result = t.decision(rows, "1b", [t.D1, t.D4])
    assert result["confirmed_arms"] == [t.D1] and result["unconfirmed_arms"] == [t.D4]
    assert result["phase2_gate_met"]


def fixture_row(arm, seed, name, epoch):
    # Different tied maxima for each readout and a distinct E50.
    peaks = (3, 8) if name == t.ONLINE else (5, 10)
    row = synthetic_row(t.A1, name, seed, epoch)
    row.update(arm=arm, macro_auc=.7 if epoch in peaks else .6, trajectory_id=f"{arm}/{seed}")
    row["domain1_macro_auc"] = .71
    row["domain2_macro_auc"] = .68
    if arm in t.ARMS:
        row["domain2_macro_auc"] += .004 if arm == t.D2 or (arm == t.D1 and seed == 2026) else 0
    return row


def check_products(folder):
    groups = {(arm, seed): {name: [fixture_row(arm, seed, name, epoch) for epoch in t.EPOCHS]
                            for name in t.REF_READOUTS.get(arm, t.READOUTS)}
              for arm in (*t.ARMS, *t.REF_READOUTS) for seed in t.SEEDS}
    first = t.stage_products(folder, "1a", groups, t.ARMS, t.A_SEEDS)
    assert first["eligible_arms"] == [t.D2]
    second = t.stage_products(folder, "1b", groups, first["eligible_arms"], t.SEEDS)
    assert second["confirmed_arms"] == [t.D2]
    files = folder / "tables/stage1b"
    added = t.previous.read_csv(files / "additional_seed_pairs.csv")
    assert len(added) == 8 and {int(r["seed"]) for r in added} == set(t.B_SEEDS)
    peaks = [r for r in added if r["endpoint"] == "peak"]
    assert all(int(r["epoch"]) == (5 if r["readout"] == t.FAST else 3) for r in peaks)
    end = [r for r in added if r["endpoint"] == "e50"]
    assert all(int(r["epoch"]) == 50 and D(r["candidate_macro_auc"]) == D(".6") for r in end)
    for r in t.previous.read_csv(files / "paired_summary.csv"):
        assert float(r["sample_sd"]) == 0 and int(r["n"]) == 5
    rows = t.endpoint_rows(groups)
    rejects(t.pairs, [r for r in rows if r["arm"] != t.WD], [t.D2], t.SEEDS)
    rejects(t.pairs, rows + rows[:1], [t.D2], t.SEEDS)
    rejects(t.choose, groups[t.D2, 2022][t.FAST][:-1])
    t.stage_products(folder, "1b", groups, [], t.SEEDS)
    assert t.previous.read_csv(files / "paired.csv") == []


def released_sources(sources, commit):
    paths = [f"experiments/direction_a_phase1_20261208/{name}" for name in ("dispatch.py", "build_tables.py")]
    return sources | {key: hashlib.sha256(subprocess.check_output(
        ["git", "cat-file", "blob", f"{commit}:{key}"], cwd=t.REPO)).hexdigest() for key in paths}


def check_source_releases(reference_path):
    for arm, hg in ((t.D1, False), (t.D4, True)):
        current = worker.verify_sources(reference_path, hg)
        assert t.matches_source_closure(current, current, arm, 2022)
        assert t.matches_source_closure(current, current, arm, 2025)
        original, capped = [released_sources(current, commit) for commit in ("5ba645fcf", "6ceb49857")]
        for released in (original, capped):
            assert all(t.matches_source_closure(released, current, arm, seed) for seed in t.A_SEEDS)
            assert not any(t.matches_source_closure(released, current, arm, seed) for seed in t.B_SEEDS)
            changed = [key for key in current if current[key] != released[key]]
            assert len(changed) == 2
            for key in changed:
                assert not t.matches_source_closure(released | {key: current[key]}, current, arm, 2022)
            reference_key = str(reference_path.relative_to(t.REPO))
            assert not t.matches_source_closure(released | {reference_key: "0"*64}, current, arm, 2022)
        for key in changed:
            assert not t.matches_source_closure(original | {key: capped[key]}, current, arm, 2022)


def check_receipt(folder, reference_path, release=None):
    # Exercise the worker contract with synthetic metrics, state hashes and diagnostics.
    arm, seed = t.D1, 2022
    path = folder / "runs" / arm / f"s{seed}" / "attempt1"
    path.mkdir(parents=True)
    record = t.load_reference(reference_path, t.WD, seed)
    ref = dict(record, manifest_sha256=t.previous.sha256(reference_path))
    args = SimpleNamespace(arm=arm, model=worker.M3, data_root=worker.INPUT_ROOT, batch_size=1024,
                           eval_batch_size=40960, epochs=50, lr=.001, weight_decay=1e-5, dropout=.3, rho=.999)
    cfg = worker.configuration(args)
    sources = worker.verify_sources(reference_path, False)
    recorded_sources = released_sources(sources, release) if release else sources
    identity = dict(arm=arm, seed=seed, dataset="kuairand", split="validation", data_hash=ref["data_hash"],
                    source_hash=t.digest(recorded_sources), config_hash=t.digest(cfg), init_hash=ref["init_hash"],
                    test_access_count=0)
    identity["trajectory_id"] = t.digest(identity)
    manifest = dict(**identity, config=cfg, inputs=t.LOCK["data"], data_root=str(args.data_root),
                    attempt=str(path.resolve()), train_rows=t.previous.EXPOSURE, validation_rows=sum(t.previous.COUNTS),
                    train_domain_rows=t.LOCK["data"]["train_domain_counts"], validation_domain_rows=list(t.previous.COUNTS),
                    local_sources=recorded_sources, reference_arm=t.WD, reference_trajectory_id=ref["trajectory_id"],
                    reference_init_hash=ref["init_hash"], references_sha256=ref["manifest_sha256"], readouts=list(t.READOUTS))
    t.previous.write_json(path / t.FILES[0], manifest)
    embedding_groups = {}
    for name in ("d1_high_frequency", "d2_exclusive", "d2_low_frequency"):
        count = int(name == "d1_high_frequency")
        fields = [dict(index=i, field=f"feature_{i}", vocab_size=2, oov_by_domain=[0, 0, 0], count=count,
                       frobenius_l2=1. if count else None, rms_id_l2=1. if count else None,
                       mask_sha256=t.digest([i, count])) for i in range(33)]
        embedding_groups[name] = dict(fields=fields, count=count * len(fields),
                                      frobenius_l2=len(fields) ** .5 if count else None,
                                      rms_id_l2=1. if count else None,
                                      mask_sha256=t.digest([field["mask_sha256"] for field in fields]))
    diag = dict(domain_embedding=[dict(domain=d, l2=1.) for d in range(3)],
                star=dict(type="slot_weight", frobenius_l2_by_domain=[1.] * 3), embedding_groups=embedding_groups)
    rows = []
    wins = {}
    for epoch in t.EPOCHS:
        epoch_rows = []
        for name in t.READOUTS:
            row = synthetic_row(t.A1, name, seed, epoch)
            row.update(identity, row_order_hash=ref["row_order_hashes"][epoch-1],
                       reference_row_order_hash=ref["row_order_hashes"][epoch-1],
                       backward_calls=1960, ema_updates=1960, best_epoch=1, selected=int(epoch == 1))
            rows.append(row)
            epoch_rows.append(dict(row, train_objective={"loss": 1.}, diagnostics=diag))
            if epoch == 1:
                wins[name] = {k: row[k] for k in ("epoch", "model_hash", "macro_auc")}
        resource = dict(peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=2, rss_peak_bytes=3)
        t.previous.write_json(path / f"epoch_{epoch:03d}.json", dict(rows=epoch_rows, resources=resource))
    t.previous.write_csv(path / t.FILES[2], rows)
    receipt = dict(**identity, complete=True, epochs=50, optimizer_steps=98000, exposure_rows=100306600,
                   row_count=len(rows), csv_sha256=t.previous.sha256(path / t.FILES[2]), readouts=list(t.READOUTS),
                   selected=wins, training_seconds=50., validation_seconds=25., wall_seconds=76.)
    t.previous.write_json(path / t.FILES[1], receipt)
    t.validate_run(path, arm, seed, ref, sources)
    epoch_path = path / "epoch_001.json"
    saved = t.previous.read_json(epoch_path)
    first_group = saved["rows"][0]["diagnostics"]["embedding_groups"]["d1_high_frequency"]
    first_group["fields"] = [{} for _ in range(33)]
    t.previous.write_json(epoch_path, saved)
    rejects(t.validate_run, path, arm, seed, ref, sources)
    first_group["fields"] = embedding_groups["d1_high_frequency"]["fields"]
    t.previous.write_json(epoch_path, saved)
    rejects(t.validate_run, path, arm, seed, dict(ref, seed=2023), sources)
    rejects(t.validate_run, path, arm, seed, dict(ref, row_order_hashes=["0"*64] + ref["row_order_hashes"][1:]), sources)
    t.previous.write_json(path / t.FILES[1], dict(receipt, csv_sha256="0"*64))
    rejects(t.validate_run, path, arm, seed, ref, sources)
    assert t.one_attempt(folder / "runs", arm, seed) == path
    duplicate = path.with_name("attempt2")
    duplicate.mkdir()
    (duplicate / t.FILES[1]).touch()
    rejects(t.one_attempt, folder / "runs", arm, seed)


def check_table_source_pin(reference_path):
    path = Path(t.previous.__file__).resolve()
    key = str(path.relative_to(t.REPO))
    expected = "9f23a0576169186c9f9fd6392d82364daf2e5bfdf5c742b2be6ff37acb056c08"
    assert t.previous.sha256(path) == expected

    def mismatched_sha(source):
        return "0" * 64 if source == path else t.previous.sha256(source)

    for hypergate in (False, True):
        assert worker.verify_sources(reference_path, hypergate)[key] == expected
        with patch.object(worker.baseline, "sha_file", side_effect=mismatched_sha) as sha_file:
            rejects(worker.verify_sources, reference_path, hypergate)
            sha_file.assert_any_call(path)


def main():
    check_gates()
    released_reference = t.REPORT / "reference_manifest.json"
    check_source_releases(released_reference)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        check_products(folder)
        refs = t.build(folder, "references")
        check_table_source_pin(refs)
        check_receipt(folder, refs)
        for commit in ("5ba645fcf", "6ceb49857"):
            check_receipt(folder / commit, released_reference, release=commit)
        altered = t.previous.read_json(refs)
        altered["references"][t.WD]["2022"]["init_hash"] = "0"*64
        t.previous.write_json(refs, altered)
        rejects(t.load_reference, refs, t.WD, 2022)
    print("PASS: 15 frozen references, both model source pins, current and released receipts, embedding diagnostics, "
          "peak/E50, paired summaries and gates")


if __name__ == "__main__":
    main()
