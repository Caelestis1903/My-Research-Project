"""Stage 2.1 Validation trajectories, paired seed contrasts and routing receipts."""
import argparse
import csv
import io
import json
import math
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.kuairand_diagnosis_20261205 import build_tables as metrics
from experiments.scheme2_agnostic_noise_multiscale_20261209 import source, worker

REPORT = ROOT / "research_report" / VERSION.name
KR = Path("/home_new/xzf/kuairand_diagnosis_20261205")
GA = Path("/home/xzf/Code/phase0-3_gaussian_coverage/research_reports")
M3, HG0, HG1 = ARMS = ("S2_M3_WD_MS", "S2_HG_WD0_MS", "S2_HG_WD1E5_MS")
OLD_M3, OLD_HG = "S2_M3_WD", "A2_HG_SHADOW_EMA"
ONLINE, FAST, PARAM, MS, SENS = "online", "ema_fast", "ms_param", "ms_logit", "ms_logit_07"
SEEDS, EPOCHS, METRICS = metrics.SEEDS, metrics.EPOCHS, metrics.METRICS
ANCHORS = (5, 15, 30)
ACTS = ("CLEAN", "TRUE", "ISO", "DIAG", "V-EXACT")
D = Decimal
require, read_json, sha = metrics.require, metrics.read_json, metrics.sha256
IDENTITY = ("arm", "seed", "split", "dataset", "data_hash", "config_hash", "source_hash",
            "trajectory_id", "init_hash", "test_access_count")
ARCHIVES = {
    OLD_M3: ("kuairand_step2_20261207", "872037a92ed70f0751736646745cdcf3f79316f0",
             "b973bb0d71dde042e3dbc24b79bf9bb78209657548f4d6b4dd173d58f8cf61bc"),
    OLD_HG: ("kuairand_diagnosis_20261205", "ece7133ad3f262d99ea72a8ed3604496dbcdacbb",
             "b8393052767af0f8520ef6565c48f8aa7c8ed7d8ca87352198960d3a2c8c6dc6"),
}
GA_CURVES = {
    "EXP068": (GA / "2026-11-03_overnight_AB/VALIDATION_CURVES.csv.zst",
               "f402dcb76cdcb54892776fb520b2747d7c4906200d50959eac3ed2a01ad2d57d"),
    "EXP069": (GA / "2026-11-04_gaussian_domain_coverage/VALIDATION_CURVES.csv",
               "ac62eb75319b066e25af906445966c5e69dcab61272a6eaa5f934579a6772a71"),
}


def readouts(arm):
    if arm == OLD_HG:
        return {ONLINE, FAST, "ema_equiv"}
    if arm == OLD_M3:
        return {ONLINE, FAST}
    return {ONLINE, FAST, MS, PARAM} | ({SENS} if arm != HG1 else set())


def peak(rows):
    return max(rows, key=lambda r: (D(str(r["macro_auc"])), -int(r["epoch"])))


def validate_config(conf, arm):
    hg = arm not in (M3, OLD_M3)
    expected = dict(batch_size=1024, eval_batch_size=512 if hg else 40960, epochs=50,
                    lr=.001, weight_decay=0. if arm in (HG0, OLD_HG) else 1e-5, dropout=.3)
    if arm == OLD_HG:
        expected["rho"] = {"ema_equiv": .995 ** (49 / 1959), "ema_fast": .999}
    elif arm == OLD_M3:
        expected.update(regularizer="none", dombal=False, rho=.999)
    else:
        expected.update(rho_fast=.999, rho_slow=.999875, alpha=.5)
    for k, v in expected.items():
        require(conf[k] == v, f"{arm} config {k}: {conf[k]} != {v}")


def load_attempt(path, arm, seed, *, run_closure_sha256=None):
    receipt = read_json(path / "_SUCCESS.json")
    if arm in ARMS:
        approved = run_closure_sha256 if run_closure_sha256 is not None else source.verified_run_closure()
        require(receipt.get("run_closure_sha256") == approved, f"{path}: completion run closure differs from approved source")
    manifest = read_json(path / "run_manifest.json")
    table = path / "validation_epochs.csv"
    expected = readouts(arm)
    include_slow = "ema_slow" in receipt["selected"] and arm in ARMS
    if include_slow:
        expected.add("ema_slow")
    require(receipt["complete"] is True and receipt["epochs"] == 50
            and receipt["row_count"] == len(expected) * 50
            and receipt["csv_sha256"] == sha(table), f"Invalid completion: {path}")
    require(receipt["arm"] == arm and receipt["seed"] == seed and receipt["dataset"] == "kuairand"
            and receipt["split"] == "validation" and receipt["test_access_count"] == 0
            and receipt["data_hash"] == metrics.CURRENT_DATA_HASH, f"Unexpected run identity: {path}")
    identity_keys = IDENTITY + (("run_closure_sha256",) if arm in ARMS else ())
    require(all(manifest[k] == receipt[k] for k in identity_keys), f"Run identity disagreement: {path}")
    validate_config(manifest["config"], arm)
    if arm in ARMS:
        from experiments.kuairand_diagnosis_20261205.provenance import digest
        require(digest(manifest["config"]) == receipt["config_hash"]
                and digest(manifest["provenance"]["runtime_sources"]) == receipt["source_hash"],
                f"{path}: configuration or runtime source digest differs")
    rows = metrics.read_csv(table)
    by_key = {(int(r["epoch"]), r["readout"]): r for r in rows}
    require(len(rows) == len(by_key) == receipt["row_count"] and
            set(by_key) == {(e, m) for e in EPOCHS for m in expected}, f"Epoch coverage: {path}")
    curves = {m: [] for m in sorted(expected)}
    for e in EPOCHS:
        raw = read_json(path / f"epoch_{e:03d}.json")["rows"]
        require(len(raw) == len(expected) and {r["readout"] for r in raw} == expected, f"{path} E{e}")
        for r in raw:
            mode = r["readout"]
            csv_row = by_key[e, mode]
            require(all(str(csv_row[k]) == str(receipt[k]) and r[k] == receipt[k] for k in identity_keys),
                    f"{path} row identity")
            # The epoch JSON holds the native numeric types, the CSV is the signed aggregate.
            for k, v in r.items():
                if isinstance(v, (list, dict)):
                    equal = json.loads(csv_row[k]) == v
                else:
                    equal = csv_row[k] == str(v) or (v is None and csv_row[k] == "")
                require(equal, f"{path} E{e} {mode} {k}: epoch/CSV disagreement")
            require(r["epoch"] == e and r["updates"] == 1960 and r["optimizer_steps"] == e * 1960
                    and r["exposure_rows"] == 2006132, f"{path}: trajectory budget at E{e}")
            require(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("model_hash", "row_order_hash")),
                    f"{path}: missing fingerprint at E{e}")
            metrics.metric_values(r)
            if arm in ARMS:
                require(r["ema_updates"] == r["forward_calls"] == r["backward_calls"] == 1960
                        and r["ema_fast_steps"] == r["ema_slow_steps"] == e*1960
                        and r["tail_batch"] == 116, f"{path}: EMA/forward/backward counts at E{e}")
            curves[mode].append(dict(r, source_table=str(table)))
    require(set(receipt["selected"]) == expected, f"{path}: selected readout set")
    for mode, curve in curves.items():
        best = peak(curve)
        stated = receipt["selected"][mode]
        require(all(stated[k] == best[k] for k in ("epoch","macro_auc","model_hash")),
                f"{path}: independent peak differs for {mode}")
        for r in curve:
            stamped = by_key[r["epoch"],mode]
            require(int(stamped["best_epoch"]) == best["epoch"] and
                    int(stamped["selected"]) == int(r["epoch"] == best["epoch"]), f"{path}: CSV peak stamp")
    return curves, manifest, receipt


def pinned_attempts(arm):
    from experiments.scheme2_agnostic_noise_multiscale_20261209.source import historical_run
    for seed in SEEDS:
        archive = historical_run(M3 if arm == OLD_M3 else HG0, seed)
        curves = {}
        for mode in readouts(arm):
            rows = [archive.epochs[e][mode] for e in EPOCHS]
            for r in rows:
                metrics.metric_values(r)
            if arm in ARMS:
                require(r["ema_updates"] == r["forward_calls"] == r["backward_calls"] == 1960
                        and r["ema_fast_steps"] == r["ema_slow_steps"] == e*1960
                        and r["tail_batch"] == 116, f"{path}: EMA/forward/backward counts at E{e}")
            curves[mode] = [dict(r, source_table=str(archive.path / "validation_epochs.csv")) for r in rows]
        meta, receipt = archive.manifest, archive.success
        yield seed, curves, meta, receipt


def archive_curves():
    groups = {}
    for label, (path, digest) in GA_CURVES.items():
        require(sha(path) == digest, f"Archive digest differs at {path}")
        raw = subprocess.check_output(["zstd", "-dc", str(path)]) if label == "EXP068" else path.read_bytes()
        for row in csv.DictReader(io.StringIO(raw.decode())):
            if label == "EXP069":
                if (row["arm"], row["estimator"]) != ("G-D0", "fixed_ema"):
                    continue
                dataset, arm, mode = "kuairand", "G-D0", "fixed_ema"
            else:
                dataset, arm, mode = (row[k] for k in ("dataset", "arm", "model_kind"))
                if (dataset, arm, mode) not in {
                        ("movielens", "A0", ONLINE), ("movielens", "A0", "fixed_ema"),
                        ("movielens", "Gaussian", "fixed_ema"), ("movielens", "HYPERGATE", ""),
                        ("kuairand", "A0", "fixed_ema")}:
                    continue
                if arm == "HYPERGATE":
                    require((row["estimator"], row["stage"]) == ("online", "train"), "HG control selection")
                    mode = ONLINE
            seed, e = int(row["seed"]), int(row["epoch"])
            identity = f"{label}/{dataset}/{arm}"
            group = groups.setdefault((identity, mode, seed), [])
            out = {k: float(row[k]) for k in METRICS}
            require(all(math.isfinite(v) for v in out.values()), f"Invalid archive metrics at {identity}/{seed}/{e}")
            for cell in metrics.CELLS:
                for source, target in (("count","n"), ("positive","positives")):
                    out[f"{cell}_{target}"] = int(float(row[f"{cell}_{source}"]))
                negative = out[f"{cell}_n"] - out[f"{cell}_positives"]
                if row[f"{cell}_negative"]:
                    require(int(float(row[f"{cell}_negative"])) == negative, f"{path}: negative class support")
                out[f"{cell}_negative"] = negative
            if dataset == "kuairand":
                metrics.metric_values(out)
            group.append(dict(out, arm=identity, dataset=dataset, readout=mode, seed=seed, epoch=e,
                              train_objective=({"loss": float(v)} if (v := row.get("training_loss") or row.get("train_loss")) else {}),
                              model_hash=row.get("model_hash", ""), source_table=str(path)))
    require(len(groups) == 6 * 5, "Incomplete EXP068/069 control cohorts")
    for key, curve in groups.items():
        curve.sort(key=lambda r: r["epoch"])
        require(tuple(r["epoch"] for r in curve) == EPOCHS and key[2] in SEEDS, f"Invalid archive cohort {key}")
    return groups


def load_references():
    groups, manifests, receipts = archive_curves(), {}, {}
    for arm in ARCHIVES:
        for seed, curves, meta, success in pinned_attempts(arm):
            groups.update({(arm, mode, seed): rows for mode, rows in curves.items()})
            manifests[arm, seed], receipts[arm, seed] = meta, success
    return groups, manifests, receipts


def summary(values, loss=False):
    require(len(values) == 5, "A paired confidence interval requires five seeds")
    values = [D(str(v)) for v in values]
    avg, sd = mean(values), stdev(values)
    half = D("2.7764451052") * sd / D(5).sqrt()
    return dict(n=5, mean=avg, sd=sd, ci95_lo=avg-half, ci95_hi=avg+half,
                wins=sum(v < 0 if loss else v > 0 for v in values),
                **{f"without_{seed}": (sum(values)-v)/4 for seed, v in zip(SEEDS, values)})


def replay_audit(groups, manifests):
    audits = []
    for arm, history in ((M3, OLD_M3), (HG0, OLD_HG), (HG1, HG0)):
        for seed in SEEDS:
            left, right = manifests[arm, seed], manifests[history, seed]
            if arm == HG1:
                different = {key for key in left["config"] | right["config"]
                             if left["config"].get(key) != right["config"].get(key)}
                require(different == {"weight_decay","sensitivity"} and
                        left["initial_rng_hash"] == right["initial_rng_hash"],
                        f"HG WD-only protocol {seed}: {different}")
            require(left["init_hash"] == right["init_hash"], f"Initialization {arm}/{seed}")
            modes = (ONLINE, FAST)
            reference = SimpleNamespace(manifest=right, epochs={
                e: {mode: groups[history, mode, seed][e-1] for mode in modes} for e in EPOCHS})
            if arm != HG1:
                for mode in modes:
                    require(peak(groups[arm,mode,seed])["epoch"] == peak(groups[history,mode,seed])["epoch"],
                            f"Validation peak replay mismatch {arm}/{seed}/{mode}")
            for e in EPOCHS:
                readings = {mode: groups[arm,mode,seed][e-1] for mode in modes}
                if arm != HG1:
                    replay = worker.replay_epoch(reference, e, readings[ONLINE], readings, left)
                for mode, x in readings.items():
                    y = reference.epochs[e][mode]
                    if arm == HG1:
                        require(all(x[k] == y[k] for k in ("row_order_hash","updates","optimizer_steps","exposure_rows")),
                                f"Row order or counts {arm}/{seed}/E{e}")
                        status = "MATCHED_WD_INTERVENTION"
                        identity = source.runtime_differences(left, right)
                        delta = max(abs(x[k]-y[k]) for k in METRICS)
                    else:
                        item = replay["readouts"][mode]
                        status, identity = item["status"], replay["runtime_differences"]
                        delta = max(map(abs, item["metric_differences"].values()))
                    audits.append(dict(arm=arm, reference=history, seed=seed, epoch=e, readout=mode,
                                       max_abs_metric_delta=delta, model_hash_equal=x["model_hash"] == y["model_hash"], status=status,
                                       hardware_library_difference=json.dumps(identity, sort_keys=True)))
    return audits


def contrast_terms():
    # Linear contrasts keep both independent epochs in each seed, including the four-way WD interaction.
    for arm in ARMS:
        for label, candidate, base in (("ms_fast",MS,FAST), ("ms_param",MS,PARAM), ("ms_online",MS,ONLINE),
                                       ("fast_online",FAST,ONLINE)):
            yield f"{arm}/{label}", [(arm,candidate,1), (arm,base,-1)]
        yield f"{arm}/ms_historical_hg_online", [(arm,MS,1), (OLD_HG,ONLINE,-1)]
        if arm != HG1:
            yield f"{arm}/sensitivity", [(arm,SENS,1), (arm,MS,-1)]
    for mode in (ONLINE, FAST, PARAM, MS):
        yield f"hg_wd/{mode}", [(HG1,mode,1), (HG0,mode,-1)]
    yield "hg_wd/ms_fast_interaction", [(HG1,MS,1), (HG1,FAST,-1), (HG0,MS,-1), (HG0,FAST,1)]
    yield "kr_source_gd0_clean", [("EXP069/kuairand/G-D0","fixed_ema",1), ("EXP068/kuairand/A0","fixed_ema",-1)]
    yield "ml_source_gd0_clean", [("EXP068/movielens/Gaussian","fixed_ema",1), ("EXP068/movielens/A0","fixed_ema",-1)]


def paired(groups):
    stages = {"selected": {k: peak(v) for k,v in groups.items()}}
    stages.update({f"E{e}": {k: v[e-1] for k,v in groups.items()} for e in EPOCHS})
    raws, stats, index = [], [], {}
    for stage, selected in stages.items():
        for label, terms in contrast_terms():
            batch = []
            for seed in SEEDS:
                pair = [(selected[arm, mode, seed], sign) for arm,mode,sign in terms]
                row = dict(stage=stage, contrast=label, seed=seed,
                           terms=json.dumps([(r["arm"],r["readout"],r["epoch"],sign) for r,sign in pair]))
                row.update({k: sum(sign*D(str(r[k])) for r,sign in pair) for k in METRICS})
                batch.append(row)
            raws.extend(batch)
            if stage in ("selected", "E10", "E50"):
                for k in METRICS:
                    info = summary([r[k] for r in batch], k.endswith("logloss"))
                    stats.append(dict(stage=stage, contrast=label, metric=k, **info))
                    index[stage,label,k] = info
    return stages, raws, stats, index



def s2_contrasts(actions):
    result = {}
    for name, label in (("TRUE","G"), ("V-EXACT","P")):
        if name in actions and "CLEAN" in actions:
            result[label] = D(str(actions[name]["macro_auc"])) - D(str(actions["CLEAN"]["macro_auc"]))
    if "TRUE" in actions and "V-EXACT" in actions:
        result["J"] = mean(D(str(actions["V-EXACT"][k])) - D(str(actions["TRUE"][k]))
                           for k in ("d1t0_auc","d1t1_auc"))
    if "P" in result and "G" in result:
        result["P_minus_70G"] = result["P"] - D(".70") * result["G"]
    return result


def s2_statistics(anchors, audit):
    seed_rows, all_actions = [], []
    for seed in SEEDS:
        epochs = [e for e in ANCHORS if (seed,e) in anchors]
        if not epochs:
            continue
        coverage = dict(seed=seed, epochs=epochs, n_anchors=len(epochs))
        means = {}
        for act in ACTS:
            metrics_set = set.intersection(*(set(anchors[seed,e][act]) for e in epochs))
            require({"macro_auc","macro_logloss","d1t0_auc","d1t1_auc"} <= metrics_set, f"S2 metrics {seed}/{act}")
            for k in sorted(k for k in metrics_set if k.endswith(("_auc","_logloss"))):
                vals = [D(str(anchors[seed,e][act][k])) for e in epochs]
                require(all(v.is_finite() for v in vals), f"Nonfinite S2 action {seed}/{act}/{k}")
                means[act,k] = mean(vals)
        for act in ACTS:
            all_actions.append(dict(**coverage, action=act, **{
                k: v - means["CLEAN",k] for (a,k),v in means.items() if a == act
            }))
        contrasts = [s2_contrasts(anchors[seed,e]) for e in epochs]
        seed_rows.append(dict(**coverage, **{k: mean(c[k] for c in contrasts) for k in contrasts[0]}))
    expected = {(s,e) for s in SEEDS for e in ANCHORS}
    if set(anchors) != expected:
        return seed_rows, all_actions, {}, "MISSING_RESPONSE"
    stats = {k: summary([r[k] for r in seed_rows]) for k in ("G","P","J","P_minus_70G")}
    if {(r["seed"],r["epoch"]) for r in audit if r["evidence"] != "MISSING_RESPONSE"} != expected:
        return seed_rows, all_actions, stats, "MISSING_RESPONSE"
    if any(r["s1_status"] == "S1_UNRESOLVED" for r in audit):
        return seed_rows, all_actions, stats, "PRECISION_PENDING"
    passed = (stats["G"]["mean"] > 0 and stats["P_minus_70G"]["mean"] >= 0 and
              stats["J"]["ci95_lo"] > 0 and stats["J"]["wins"] >= 4)
    return seed_rows, all_actions, stats, "PASS" if passed else "FAIL"


def load_diagnostics(attempts):
    anchors, raw, audit = {}, [], []
    for seed in SEEDS:
        attempt = attempts[M3,seed]
        fixed = read_json(attempt / "epoch_001.json")["fixed_e1_batches"]
        success = read_json(attempt / "_SUCCESS.json")
        for e in ANCHORS:
            path = attempts[M3,seed] / "diagnostics" / f"e{e}"
            receipt_path, s1file, s2file = (path / name for name in ("receipt.json","s1.json","s2.json"))
            row = dict(seed=seed, epoch=e, global_step=e*1960, path=str(path),
                       status="MISSING", evidence="MISSING_RESPONSE", s1_status=None)
            if receipt_path.exists():
                receipt = read_json(receipt_path)
                row.update(status=receipt["status"], receipt_sha256=sha(receipt_path),
                           s1_status=receipt.get("s1_status"), error=receipt.get("error"))
                require(receipt["anchor"]["seed"] == seed and receipt["anchor"]["epoch"] == e
                        and receipt["anchor"]["global_step"] == e*1960 and receipt["test_access_count"] == 0,
                        f"{path}: diagnostic identity")
                require(success["diagnostics"].get(str(e)) == row["status"], f"{path}: status differs from worker")
                row.update({k: receipt[k] for k in ("cpu_seconds","elapsed_seconds","resources") if k in receipt})
            if row["status"] == "COMPLETE":
                require(receipt["state_equal"] is True and receipt["before"] == receipt["after"]
                        and receipt["anchor"]["row_digest"] == fixed[0]["row_digest"]
                        and receipt["anchor"]["row_digest_b2"] == fixed[1]["row_digest"],
                        f"{path}: anchor state or fixed Train batch differs")
            if s1file.exists():
                s1 = read_json(s1file)
                if row["s1_status"] is not None:
                    require(row["s1_status"] == s1.get("status"), f"{path}: S1 status disagrees")
                row.update(s1_file=str(s1file), s1_sha256=sha(s1file), K=s1["fit_draws"],
                           s1_status=s1.get("status"), s1_seconds=s1.get("fit_seconds"),
                           shared_fit=s1.get("fit", {}).get("groups", {}).get("shared_embedding"),
                           final_precision=s1["looks"][-1] if s1.get("looks") else None)
            if s2file.exists():
                s2 = read_json(s2file)
                row.update(s2_file=str(s2file), s2_sha256=sha(s2file), s2_seconds=s2.get("s2_seconds"),
                           s2_status=s2["status"], measured_actions=list(s2["actions"]))
                actions = s2["actions"]
                require(set(actions) <= set(ACTS), f"{path}: unexpected S2 actions")
                for act, values in actions.items():
                    require(all(math.isfinite(float(values[k])) for k in
                                ("macro_auc","macro_logloss","d1t0_auc","d1t1_auc")), f"{path}: S2 metrics")
                    raw.append(dict(seed=seed, epoch=e, action=act, s2_status=s2["status"],
                                    s1_status=row["s1_status"], measured_draws=len(s2["draws"][act]), **values))
                row.update(s2_contrasts(actions))
            if (row["status"] == "COMPLETE" and row.get("s2_status") == "COMPLETE"
                    and set(row["measured_actions"]) == set(ACTS)):
                k = s2["K"]
                require(k in (64,128,256), f"{path}: draw budget")
                require(receipt["counts"]["s2_steps"] == {
                    act: (1 if act in ("CLEAN","V-EXACT") else k) for act in ACTS
                }, f"{path}: S2 action coverage")
                anchors[seed,e] = actions
                if s1file.exists():
                    require(s1["fit_draws"] == k and row["s1_status"] in ("PASS","DEGENERATE","S1_UNRESOLVED"),
                            f"{path}: S1 draw count or status")
                    row["evidence"] = "PRECISION_PENDING" if row["s1_status"] == "S1_UNRESOLVED" else row["s1_status"]
            audit.append(row)
    return anchors, raw, audit


def routing(index, primary_means, s2_status):
    require(s2_status in ("PASS","FAIL","MISSING_RESPONSE","PRECISION_PENDING"), f"Unknown B gate {s2_status}")
    s2_pass = {"PASS": True, "FAIL": False}.get(s2_status)
    a = {}
    for arm in ARMS:
        gain = index["selected",arm+"/ms_fast","macro_auc"]
        ll = index["selected",arm+"/ms_fast","macro_logloss"]
        param = index["selected",arm+"/ms_param","macro_auc"]
        auc_gate = gain["mean"] >= D(".0010") and gain["wins"] >= 4
        joint_gate = gain["mean"] >= D(".0005") and ll["mean"] <= D("-.0015") and ll["wins"] == 5
        a[arm] = dict(ms_fast_auc=gain, ms_fast_logloss=ll, ms_param_auc=param,
                      auc_entry=auc_gate, joint_entry=joint_gate, pass_a=(auc_gate or joint_gate) and param["mean"]>0)
    any_a = any(r["pass_a"] for r in a.values())
    main = MS if any_a else FAST
    winning_hg = max((HG0,HG1), key=lambda arm: primary_means[arm,main])
    hg_reference = index["selected",HG1+"/ms_historical_hg_online","macro_auc"]
    stop_conditions = dict(all_gains_below_0008=all(v["ms_fast_auc"]["mean"] < D(".0008") for v in a.values()),
                           no_ll_upper_below_zero=all(v["ms_fast_logloss"]["ci95_hi"] >= 0 for v in a.values()),
                           hg_wd_ms_vs_history_below_003=hg_reference["mean"] < D(".003"))
    if any_a or s2_pass:
        status = "PROMOTE_PENDING_BRANCH_FREEZE_AND_REVIEW"
    elif s2_pass is None:
        status = "TECHNICAL_PENDING"
    elif all(stop_conditions.values()):
        status = "STOP"
    else:
        status = "NO_PROMOTION"
    advancing = status == "PROMOTE_PENDING_BRANCH_FREEZE_AND_REVIEW"
    return dict(status=status, A=a, any_A=any_a, A_both_backbones=a[M3]["pass_a"] and
                (a[HG0]["pass_a"] or a[HG1]["pass_a"]), S2=s2_pass, S2_status=s2_status, stop_conditions=stop_conditions,
                hg_wd_ms_vs_history_auc=hg_reference, frozen_readout=main if advancing else None,
                selected_hg_control=winning_hg if advancing else None,
                proposed_KR_preconditioned_controls=[M3,winning_hg] if advancing and s2_pass else [],
                proposed_ML_arms=["M3_WD1E4","HG_WD0","HG_WD1E4"] if advancing else [],
                ML_optimizer=("shared_denominator" if s2_pass else "ordinary_adam") if advancing else None,
                expected_additional_trajectories=(25 if s2_pass else 15) if advancing else 0,
                test_access_count=0)


def publish_json(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, default=float, indent=2, sort_keys=True)+"\n")
    tmp.replace(path)


def publish_csv(path, rows):
    tmp = path.with_suffix(path.suffix+".tmp")
    rows = [{k: json.dumps(v, ensure_ascii=False, sort_keys=True, default=float)
             if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows]
    metrics.write_csv(tmp, rows)
    tmp.replace(path)


def build():
    approved = source.verified_run_closure()
    output = REPORT / "stage21"
    output.mkdir(exist_ok=True)
    groups, manifests, receipts = load_references()
    attempts = {}
    for arm in ARMS:
        for seed in SEEDS:
            found = sorted((REPORT / "runs" / arm / f"s{seed}").glob("attempt*/_SUCCESS.json"))
            require(len(found)==1, f"{arm}/{seed}: expected one successful attempt, found {len(found)}")
            path = attempts[arm,seed] = found[0].parent
            curves, meta, success = load_attempt(path, arm, seed, run_closure_sha256=approved)
            groups.update({(arm,mode,seed): curve for mode,curve in curves.items()})
            manifests[arm,seed], receipts[arm,seed] = meta, success

    require(len({manifests[k]["source_hash"] for k in attempts}) == 1, "Mixed training source closures")
    replay = replay_audit(groups, manifests)
    stages, deltas, stats, index = paired(groups)
    endpoints, endpoint_summary = [], []
    for stage in ("selected","E10","E50"):
        for r in stages[stage].values():
            endpoints.append(dict(r, endpoint=stage))
        for arm, mode in dict.fromkeys((a,m) for a,m,_ in groups):
            rows = [stages[stage][arm,mode,s] for s in SEEDS]
            for k in METRICS:
                state = summary([r[k] for r in rows], k.endswith("logloss"))
                endpoint_summary.append(dict(endpoint=stage, arm=arm, readout=mode, metric=k,
                                             **{k:v for k,v in state.items() if k != "wins"}))
    primary_means = {(arm,mode): mean(D(str(stages["selected"][arm,mode,s]["macro_auc"])) for s in SEEDS)
                     for arm in ARMS for mode in (MS,FAST)}
    anchors, actions, audit = load_diagnostics(attempts)
    s2_seeds, action_seeds, s2_stat, s2_status = s2_statistics(anchors, audit)
    s2_action_summary = []
    for act in ACTS:
        rows = [row for row in action_seeds if row["action"] == act]
        if len(rows) == len(SEEDS) and all(r["n_anchors"] == len(ANCHORS) for r in rows):
            for k in sorted(rows[0].keys() - {"seed","action","epochs","n_anchors"}):
                s2_action_summary.append(dict(action=act, metric=k,
                    **summary([r[k] for r in rows], k.endswith("logloss"))))
    decision = routing(index, primary_means, s2_status)
    decision.update(s2_summary=s2_stat, s2_coverage=len(anchors), expected_anchors=15,
                    missing_anchors=[(r["seed"], r["epoch"]) for r in audit if r["evidence"] == "MISSING_RESPONSE"],
                    precision_pending_anchors=[(r["seed"], r["epoch"]) for r in audit if r["s1_status"] == "S1_UNRESOLVED"],
                    degenerate_anchors=[(r["seed"], r["epoch"]) for r in audit if r["s1_status"] == "DEGENERATE"],
                    s1_status_counts={s:sum(r.get("s1_status")==s for r in audit)
                                      for s in ("PASS","S1_UNRESOLVED","DEGENERATE")})
    costs = [dict(arm=arm, seed=seed, **{k:v for k,v in receipts[arm,seed].items()
                   if any(t in k for t in ("seconds","calls","bytes","steps","updates","exposure","device"))})
             for arm,seed in attempts]
    products = {"endpoint_seed.csv": endpoints, "endpoint_summary.csv":endpoint_summary,
                "paired_seed.csv":deltas, "paired_summary.csv":stats, "replay_audit.csv":replay,
                "trajectory_costs.csv":costs, "s2_anchor_actions.csv":actions, "anchor_receipts.csv":audit,
                "s2_action_summary.csv":s2_action_summary, "s2_seed.csv":s2_seeds, "s2_seed_action_deltas.csv":action_seeds}
    for name, rows in products.items():
        publish_csv(output/name, rows)
    publish_json(output/"routing.json",decision)
    publish_json(output/"manifest.json", dict(
        stage="2.1", seeds=SEEDS, epochs=50, split="validation", test_access_count=0,
        run_closure_sha256=approved,
        complete_attempts=len(attempts), complete_anchors=len(anchors), expected_anchors=15,
        train_validation_support={arm:manifests[arm,SEEDS[0]]["input_support"] for arm in ARMS},
        archived_runs={arm:dict(directory=d, commit=c, source_hash=h) for arm,(d,c,h) in ARCHIVES.items()},
        dedicated_validation_sha256={str(p):h for p,h in GA_CURVES.values()},
        trajectories=[dict(arm=arm,seed=seed,source_hash=r["source_hash"], data_hash=r["data_hash"],
                           config_hash=r["config_hash"],csv_sha256=r["csv_sha256"],trajectory_id=r["trajectory_id"],
                           csv_path=groups[arm,ONLINE,seed][0]["source_table"]) for (arm,seed),r in receipts.items()],
        outputs={name:sha(output/name) for name in [*products,"routing.json"]}))
    return decision


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(build()["status"])
