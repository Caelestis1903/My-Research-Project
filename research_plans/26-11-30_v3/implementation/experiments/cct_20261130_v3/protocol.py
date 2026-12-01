"""Source binding and canonical, resolved CCT trajectory identities."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess

from experiments.conditional_history_shared_update_20261122.protocol import read, sha, write

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
ORIGIN = Path("/home/xzf/Code/phase0-3")
STUDY = PACKAGE.name
PLAN = ROOT / "research_plans/26-11-30_v3"
ARTIFACTS = ROOT / "artifacts" / STUDY
REPORT = ROOT / "research_reports" / STUDY
PYTHON = "/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python"
DEV_SEEDS = (2022, 2023)
FORMAL_SEEDS = (*DEV_SEEDS, 2024, 2025, 2026)
READOUTS = ("online", "fixed_ema")
M3OE = "M3oE_fixed1_vendor"
SELECTION = "validation:E1..E50:independent_readout:six_cell_macro_auc:earliest_exact_max:v1"
PAIR = "cct-current-cell-iid-v1"
PROJECTION = "CCT-RP-v1"
MAIN = "63c0cf1a858965cbf9bf06ae294eb44834513711"
BASE = "c438e2153d057f233d04a5ebe236ef861f7a0219"

CCT_SETTINGS = {
    "C05": {}, "C06": {"alpha_pair": 0.0},
    "M00": {"control": "SCALAR_HIST"}, "M01": {"control": "CURRENT_FIT"},
    "M02": {"control": "SHUFFLE"}, "M03": {"control": "AGE_REPLAY"},
    "M04": {"control": "SOFT_KD"}, "M05": {"control": "CURRENT_CONF"},
    "M06": {"control": "NONNEG_PAIR", "lambda_cct": 0.0, "gamma": 1.0},
    "M07": {"control": "REVERSE"}, "M08": {"control": "VAR_MARGIN"},
    "M09": {"aggregation": "natural"}, "M10": {"aggregation": "natural"},
    "H01": {"history_group": "GLOBAL"}, "H02": {"history_group": "DOMAIN"},
    "H03": {"history_group": "TASK"},
    **{f"H{i}": {"history_group": "BALANCED", "source_pool": group}
       for i, group in zip(range(10, 14), ("CELL", "GLOBAL", "DOMAIN", "TASK"))},
    "H20": {"history_group": "BALANCED", "source_pool": "GLOBAL", "within_source": True},
    "P01": {"scope": ("EMBED", "STAR_SKIP", "EXPERT")},
    "P02": {"scope": ("EMBED",)}, "P03": {"scope": ("STAR_SKIP", "EXPERT")},
    "P04": {"scope": ("D0", "D1", "D2")}, "P05": {"scope": ("T0", "T1", "ALL_DT")},
}
L2_ARMS = frozenset(("C02", "C05", "C06", "M02", "M05", "M06", "M07",
                     "H01", "H02", "H03", "G00", "F00", "F01"))
L2_EPOCHS = frozenset((1, 5, 10, 20, 35, 50))
RELATIONSHIP_EPOCHS = frozenset((5, 10, 50))
DOSE_KEYS = ("K", "M", "beta_h", "rho_ridge", "projection_salt", "lambda_cct")
SCHEDULER_SOURCES = (
    "experiments/three_directions_20261128/scheduler.py",
    "experiments/conditional_history_shared_update_20261122/scheduler.py",
)
ROLES = frozenset(("dev", "matched", "competitive", "published", "conditional",
                   "sensitivity", "refinement", "cross_backbone", "check"))
TUNABLE = frozenset(("alpha_pair", "lambda_cct", "beta_h", "rho_ridge", "gamma"))
BASELINE_KEYS = frozenset((
    "dropout", "lambda_d", "lambda_t", "search_lr", "reuse_lr", "weight_decay",
    "reuse_weight_decay", "gate_lr_multiplier", "search_epochs", "embedding_dim",
    "search_batch_size", "reuse_batch_size", "num_experts", "embedding_l2", "emb_l2",
    "search_weight_decay", "structure", "device", "lr", "batch_size",
))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
                          .encode("utf-8")).hexdigest()


def file_digest(blob):
    return hashlib.sha256(blob).hexdigest()


def load_plan(plan=PLAN):
    plan = Path(plan)
    protocol, matrix, tasks, source = (read(plan / f"{name}.json")
                                      for name in ("protocol", "experiment_matrix", "task_checklist",
                                                   "source_manifest"))
    if any(item["study_id"] != STUDY for item in (protocol, matrix, tasks, source)):
        raise ValueError("The plan belongs to a different study")
    return protocol, matrix, tasks, source


def _git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def _scheduler_sources():
    rows = {}
    for path in SCHEDULER_SOURCES:
        blob = _git("rev-parse", f"{MAIN}:{path}").decode().strip()
        data = _git("cat-file", "blob", blob)
        if (ROOT / path).read_bytes() != data:
            raise ValueError(f"Pinned scheduler source changed: {path}")
        rows[path] = dict(commit=MAIN, git_blob=blob, sha256=file_digest(data), bytes=len(data))
    return rows


def audit_sources(plan, output):
    """Verify both raw Git and the published manifest representation."""
    output = Path(output)
    raw = output / "SOURCE_AUDIT.json"
    if not raw.exists():
        raw = ARTIFACTS / "SOURCE_AUDIT.json"
    pinned = read(raw)
    _, _, _, manifest = load_plan(plan)
    if (pinned["plan_base"], pinned["main_head"], pinned["plan_source_manifest_sha256"]) != (
        BASE, MAIN, sha(Path(plan) / "source_manifest.json")
    ):
        raise ValueError("T01 source receipt differs from the approved manifest")
    rows = {item["path"]: item for item in pinned["raw_git_files"]}
    listed = {item["path"]: item for item in manifest["project_source_files"]}
    if rows.keys() != listed.keys() or len(rows) != 36:
        raise ValueError("T01 raw source coverage differs from the approved manifest")
    verified = []
    for rel, item in listed.items():
        receipt = rows[rel]
        data = (ROOT / rel).read_bytes()
        blobs = {commit: _git("rev-parse", f"{commit}:{rel}").decode().strip()
                 for commit in (BASE, MAIN)}
        git_bytes = _git("cat-file", "blob", receipt["git_blob"])
        normalized = data.decode("gb18030").encode("utf-8") if rel == "start.md" else data
        normalized += b"\n"
        if (set(blobs.values()) != {receipt["git_blob"]} or data != git_bytes
                or len(data) != receipt["bytes"] or file_digest(data) != receipt["sha256"]
                or (len(normalized), file_digest(normalized)) != (item["bytes"], item["sha256"])):
            raise ValueError(f"Pinned raw or published source identity differs: {rel}")
        verified.append(dict(path=rel, blobs=blobs, runtime_sha256=file_digest(data),
                             manifest_sha256=file_digest(normalized), normalized_bytes=len(normalized)))
    # The uploaded plan input is used as stored in the approved planning tree.
    uploaded = []
    for item in manifest["uploaded_sources"]:
        path = Path(plan) / item["path"]
        data = path.read_bytes()
        representation = "raw"
        if (len(data), file_digest(data)) != (item["bytes"], item["sha256"]):
            data += b"\n"
            representation = "raw_plus_lf"
        if (len(data), file_digest(data)) != (item["bytes"], item["sha256"]):
            raise ValueError(f"Uploaded input identity differs: {item['path']}")
        uploaded.append(dict(path=item["path"], sha256=item["sha256"], representation=representation,
                             runtime_sha256=sha(path), runtime_bytes=path.stat().st_size))
    changes = _git("diff", "--name-status", BASE, MAIN).decode().splitlines()
    if len(changes) != 20 or any(not row.startswith("A\tresearch_plans/26-11-30_v3/") for row in changes):
        raise ValueError("Fetched main contains a source change outside the approved planning package")
    start = pinned["effective_start"]
    if sha(start["path"]) != start["sha256"]:
        raise ValueError("Effective local execution policy changed")
    result = dict(pinned, normalized_manifest_comparison=verified, uploaded_input_checks=uploaded,
                  plan_only_additions=changes, scheduler_dependencies=_scheduler_sources())
    write(output / "SOURCE_AUDIT.json", result)
    return result


def execution_source(artifacts, plan=PLAN, *, scope="cct"):
    pinned = read(Path(artifacts) / "SOURCE_AUDIT.json")
    raw = {r["path"]: r["sha256"] for r in pinned["raw_git_files"]}
    historical = "mdmt_research_context/"
    if any(sha(ROOT / path) != value for path, value in raw.items() if not path.startswith(historical)):
        raise ValueError("Pinned source changed after T01")
    if sha(pinned["effective_start"]["path"]) != pinned["effective_start"]["sha256"]:
        raise ValueError("Effective execution policy changed after T01")
    current = {str(path.relative_to(ROOT)): sha(path) for path in sorted(PACKAGE.glob("*.py"))}
    if scope in ("external", "cross"):
        current.update({str(path.relative_to(ROOT)): sha(path) for path in
                        sorted((PACKAGE / "baselines").rglob("*"))
                        if path.is_file() and path.suffix in (".py", ".json")})
    authority = {name: sha(Path(plan) / name) for name in (
        "protocol.json", "experiment_matrix.json", "source_manifest.json", "task_checklist.json")}
    authority["design"] = sha(REPORT / "DESIGN_SPECIFICATION.md")
    scheduler = _scheduler_sources()
    if "scheduler_dependencies" in pinned and pinned["scheduler_dependencies"] != scheduler:
        raise ValueError("Scheduler dependencies differ from the T01 receipt")
    out = dict(raw=raw, files=current, authority=authority, scheduler_dependencies=scheduler,
               local_start=pinned["effective_start"]["sha256"])
    return dict(out, source_hash=digest(out))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_config(config):
    for key in ("K", "M", "projection_salt", "epochs", "batch_size"):
        if type(config[key]) is not int or config[key] < (0 if key == "projection_salt" else 1):
            raise ValueError(f"Invalid integer configuration: {key}")
    if config["projection_salt"] not in (0, 1, 2):
        raise ValueError("Projection salt is outside the registered streams")
    if config["epochs"] not in (1, 50):
        raise ValueError("Only registered check and full-training epoch horizons are supported")
    lower = ("alpha_pair", "lambda_cct", "gamma", "weight_decay", "gaussian_kappa")
    for key in (*lower, "beta_h", "rho_ridge", "lr", "r_ema"):
        value = config[key]
        if (not _finite(value) or value < 0 or (key not in lower and key in ("rho_ridge", "lr") and not value)
                or (key in ("beta_h", "r_ema") and value >= 1)):
            raise ValueError(f"Invalid numeric configuration: {key}")
    if type(config["gaussian"]) is not bool or type(config["augmented_margin"]) is not bool:
        raise ValueError("Gaussian view flags must be resolved before launch")
    if config["augmented_margin"] and not config["gaussian"]:
        raise ValueError("Augmented margins require the registered Gaussian view")
    if config["aggregation"] not in ("equal", "natural"):
        raise ValueError("Unregistered auxiliary weighting")
    digest(config)
    return config


def resolve_config(protocol, arm, dataset, overrides=None, *, epochs=50, baseline=None):
    d = protocol["datasets"][dataset]
    method, settings = arm["id"], arm.get("settings", {})
    training = protocol["training"]
    out = dict(protocol["cct"]["canonical"], gamma=0.0, eps_w=1e-12, alpha_pair=0.0,
               lambda_cct=0.0, eta_var=0.0, history_group="CELL", control="SIGNED",
               aggregation="equal", gaussian=False, augmented_margin=False, scope=[],
               epochs=epochs, batch_size=training["batch_size"], lr=training["optimizer"]["lr"],
               weight_decay=d["weight_decay"], r_ema=d["r_ema"], gaussian_kappa=d["gaussian_kappa"],
               method_id=method, backbone=arm["backbone"], dataset=dataset)
    if arm["config_selector"] == "legacy_a21":
        out.update(alpha_pair=.05, legacy_role=method)
    out.update(CCT_SETTINGS.get(method, {}))
    overrides = dict(overrides or {})
    allowed = TUNABLE | {"K", "M", "projection_salt", "history_group", "control", "aggregation",
                         "scope", "source_pool", "within_source", "gaussian", "augmented_margin"}
    if overrides.keys() - allowed:
        raise ValueError(f"Unknown resolved CCT keys: {sorted(overrides.keys() - allowed)}")
    out.update(overrides)
    for key in (*TUNABLE, "K", "M", "projection_salt"):
        if key in settings and (key != "gamma" or key not in overrides):
            out[key] = settings[key]
    if settings.get("gaussian") is True or settings.get("gaussian") is False:
        out["gaussian"] = settings["gaussian"]
    if settings.get("margin_view") == "D0_aug_other_clean":
        out["augmented_margin"] = True
    if out["control"] == "VAR_MARGIN":
        out["eta_var"] = out["lambda_cct"]
    if baseline is not None:
        digest(baseline)
        out.update(baseline_config=baseline, batch_size=baseline["batch_size"],
                   lr=baseline.get("reuse_lr", baseline.get("lr")),
                   weight_decay=baseline.get("reuse_wd", baseline.get("reuse_weight_decay", baseline.get("weight_decay", 0.0))))
    validate_config(out)
    for key in (*TUNABLE, "eps_w", "eta_var", "lr", "weight_decay", "r_ema", "gaussian_kappa"):
        out[key] = float(out[key])
    return json.loads(json.dumps(out, allow_nan=False))


def canonical_trajectory(config):
    out = dict(config)
    method = out.pop("method_id")
    if method in ("C03", "C04", "C07", "B01", "B02"):
        out["implementation"] = method
        return out
    active_history = out["lambda_cct"] > 0 or (out["control"] == "NONNEG_PAIR" and out["gamma"] > 0 and out["alpha_pair"] > 0)
    if not active_history:
        for key in ("K", "beta_h", "rho_ridge", "projection_salt", "gamma", "eps_w", "control",
                    "eta_var", "history_group", "scope", "source_pool", "within_source"):
            out.pop(key, None)
        if out["alpha_pair"] == 0:
            out.pop("M")
            out.pop("aggregation")
            out.pop("augmented_margin")
    else:
        if out["control"] != "NONNEG_PAIR":
            out.pop("gamma")
            out.pop("eps_w")
        if out["control"] not in ("VAR_MARGIN",):
            out.pop("eta_var")
    return out


def execution_id(job):
    return job.get("evidence_id", job["spec"]["run_id"])


@dataclass(frozen=True)
class RunSpec:
    method_id: str
    role: str
    dataset: str
    seed: int
    stage: int
    readouts: tuple
    config: dict
    config_hash: str
    source_hash: str
    data_hash: str
    scope_hash: str
    projection_identity: dict
    pair_identity: dict
    view_identity: dict
    selection: str
    run_id: str
    slot_id: str
    dose_reference: dict | None = None

    @classmethod
    def make(cls, arm, role, dataset, seed, config, source_hash, data, manifest_hash, *, dose_reference=None):
        if role not in ROLES or seed not in (DEV_SEEDS if role == "dev" else FORMAL_SEEDS):
            raise ValueError("Run phase or seed is outside the registered protocol")
        if (config["epochs"] != (1 if role == "check" else 50) or config["dataset"] != dataset
                or config["method_id"] != arm["id"]):
            raise ValueError("Run phase or arm does not match the resolved configuration")
        validate_config(config)
        scientific = canonical_trajectory(config)
        cfg_hash = digest(scientific)
        proj = dict(version=PROJECTION, dataset=dataset, training_seed=seed,
                    K=config["K"], salt=config["projection_salt"], schema_hash=data.get("schema_hash"))
        pair = dict(version=PAIR, M=config["M"], dataset=dataset, training_seed=seed)
        if arm["id"] in ("C03", "C04"):
            pair["version"] = "legacy_joint_condition_current_batch"
        view = dict(gaussian=config["gaussian"], kappa=config["gaussian_kappa"],
                    augmented_margin=config["augmented_margin"], key="EXP083-G0")
        selection = SELECTION if role != "check" else "validation:E1:check-only"
        run_id = digest(dict(scientific=scientific, dataset=dataset, seed=seed, source_hash=source_hash,
                             data_hash=data["data_hash"], scope_hash=manifest_hash,
                             projection=proj if "K" in scientific else None,
                             pair=pair if "M" in scientific else None, view=view, selection=selection))
        if dose_reference is not None:
            if (set(dose_reference) != set(DOSE_KEYS) or config["lambda_cct"] != 0
                    or arm["id"] not in L2_ARMS or not config["alpha_pair"]
                    or dose_reference["lambda_cct"] <= 0):
                raise ValueError("Invalid matched signed diagnostic configuration")
            validate_config(dict(config, **dose_reference))
        slot_id = digest([arm["id"], role, dataset, seed, config, dose_reference])
        return cls(arm["id"], role, dataset, seed, arm["stage"], tuple(arm["readouts"]), config,
                   cfg_hash, source_hash, data["data_hash"], manifest_hash, proj, pair, view,
                   selection, run_id, slot_id, dose_reference)

    def record(self):
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    @property
    def directory(self):
        return f"runs/{self.dataset}/{self.method_id}/{self.role}/seed_{self.seed}/{self.run_id}"

    @property
    def l2(self):
        return self.method_id in L2_ARMS and bool(
            self.config["alpha_pair"] or self.config["lambda_cct"] or self.config["gamma"])

    @property
    def diagnostic_contract(self):
        return dict(l2=self.l2, dose_reference=self.dose_reference)

    @property
    def binding(self):
        return dict(study_id=STUDY, run_id=self.run_id, dataset=self.dataset, seed=self.seed,
                    config_hash=self.config_hash, source_hash=self.source_hash, data_hash=self.data_hash,
                    scope_hash=self.scope_hash, selection=self.selection, diagnostics=self.diagnostic_contract)
