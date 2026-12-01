"""Source binding and canonical, resolved CCT trajectory identities."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess

from experiments.conditional_history_shared_update_20261122.protocol import read, write

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
ORIGIN = Path("/home/xzf/Code/phase0-3")
STUDY = PACKAGE.name
PLAN = (ROOT / "research_plans/26-11-30_v3"
        if (ROOT / "research_plans/26-11-30_v3/protocol.json").is_file()
        else PACKAGE.parents[2])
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
}
# Defensive-only arms excluded from active execution:
# - H10-H13, H20: balanced 252-position routing & within-source covariance decomposition
# - P01-P05: per-parameter-group gradient masking runs
# - S06, S07: redundant extra projection salts (5 formal seeds already use 5 distinct projections)
EXCLUDED_DEFENSIVE_ARMS = frozenset((
    "H10", "H11", "H12", "H13", "H20",
    "P01", "P02", "P03", "P04", "P05",
    "S06", "S07",
))
# Only genuine algorithmic alternatives warrant independent competitive HPO.
# Destructive/sanity controls (e.g., M02 SHUFFLE, M00 SCALAR_HIST, M01 CURRENT_FIT) run matched only.
COMPETITIVE_CANDIDATES = frozenset(("C05", "C06", "M03", "M04", "M06"))
COMPETITIVE_DIMENSIONS = {
    "C05": ("lambda_cct",),
    "C06": ("lambda_cct",),
    "M03": ("lambda_cct",),
    "M04": ("lambda_cct",),
    "M06": ("gamma",),
}

TRAINING_SOURCE_FILES = (
    "data.py", "evaluation.py", "objectives.py", "pairs.py", "projection.py",
    "history.py", "solver.py", "controls.py", "legacy_adapters.py", "runner.py",
    "state.py",
)

ROLES = frozenset(("dev", "matched", "competitive", "published", "conditional",
                   "sensitivity", "refinement", "cross_backbone", "check"))
TUNABLE = frozenset(("alpha_pair", "lambda_cct", "beta_h", "rho_ridge", "gamma"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
                          .encode("utf-8")).hexdigest()


def file_digest(blob):
    return hashlib.sha256(blob).hexdigest()


def load_plan(plan=None):
    plan = Path(PLAN if plan is None else plan)
    protocol, matrix, tasks, source = (read(plan / f"{name}.json")
                                      for name in ("protocol", "experiment_matrix", "task_checklist",
                                                   "source_manifest"))
    if any(item["study_id"] != STUDY for item in (protocol, matrix, tasks, source)):
        raise ValueError("The plan belongs to a different study")
    return protocol, matrix, tasks, source


def _git_head():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


def execution_source(artifacts=None, plan=PLAN, *, scope="cct"):
    """Bind run identity to the active training source files; hash existing dependency roots if present."""
    plan = Path(plan)
    authority = read(plan / "protocol.json")
    identity = authority["execution_identity"]
    roots = identity.get("runtime_dependency_roots", [])
    extensions = identity.get("runtime_dependency_extensions", [".py", ".json", ".yaml", ".yml"])
    current = {}
    active = [PACKAGE / name for name in TRAINING_SOURCE_FILES]
    if scope in ("external", "cross"):
        baseline_root = PACKAGE / "baselines"
        if not baseline_root.is_dir():
            raise FileNotFoundError(f"Missing external baseline source root: {baseline_root}")
        active.extend(path for path in sorted(baseline_root.rglob("*"))
                      if path.is_file() and path.suffix in extensions)
    missing_roots = []
    for relative in roots:
        dependency_root = ROOT / relative
        if not dependency_root.is_dir():
            missing_roots.append(relative)
            continue
        active.extend(path for path in sorted(dependency_root.rglob("*"))
                      if path.is_file() and path.suffix in extensions)
    missing = [path for path in active if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing active training source: {missing[0]}")
    for path in active:
        key = path.relative_to(ROOT).as_posix()
        current[key] = file_digest(path.read_bytes())
    content_identity = dict(scope=scope, files=current)
    return dict(source_hash_scope=identity["source_hash_scope"], scope=scope, files=current,
                missing_dependency_roots=missing_roots,
                git_head=_git_head(), source_hash=digest(content_identity))


def audit_sources(plan, output):
    """Record current implementation and plan provenance without blocking on legacy commit locks."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(study_id=STUDY, plan=str(Path(plan).resolve()), **execution_source(output, plan, scope="external"))
    write(output / "SOURCE_AUDIT.json", result)
    return result


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_config(config):
    for key in ("K", "M", "projection_salt", "epochs", "batch_size"):
        if type(config[key]) is not int or config[key] < (0 if key == "projection_salt" else 1):
            raise ValueError(f"Invalid integer configuration: {key}")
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
               aggregation="equal", gaussian=False, augmented_margin=False,
               epochs=epochs, batch_size=training["batch_size"], lr=training["optimizer"]["lr"],
               weight_decay=d["weight_decay"], r_ema=d["r_ema"], gaussian_kappa=d["gaussian_kappa"],
               method_id=method, backbone=arm["backbone"], dataset=dataset)
    if arm["config_selector"] == "legacy_a21":
        out.update(alpha_pair=.05, legacy_role=method)
    out.update(CCT_SETTINGS.get(method, {}))
    overrides = dict(overrides or {})
    allowed = TUNABLE | {"K", "M", "projection_salt", "history_group", "control", "aggregation",
                         "gaussian", "augmented_margin"}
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
                    "eta_var", "history_group"):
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
    return job["spec"]["run_id"]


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

    @classmethod
    def make(cls, arm, role, dataset, seed, config, source_hash, data, manifest_hash, *,
             logical_family=None, candidate_id=None):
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
        logical_slot = [arm["id"], role, dataset, seed, config]
        if role == "dev" and logical_family is not None:
            if candidate_id is None:
                raise ValueError("Development HPO logical slots require a candidate identity")
            logical_slot.extend((logical_family, candidate_id))
        slot_id = digest(logical_slot)
        return cls(arm["id"], role, dataset, seed, arm["stage"], tuple(arm["readouts"]), config,
                   cfg_hash, source_hash, data["data_hash"], manifest_hash, proj, pair, view,
                   selection, run_id, slot_id)

    def record(self):
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    @property
    def directory(self):
        return f"runs/{self.dataset}/{self.method_id}/{self.role}/seed_{self.seed}/{self.run_id}"

    @property
    def binding(self):
        return dict(study_id=STUDY, run_id=self.run_id, dataset=self.dataset, seed=self.seed,
                    config_hash=self.config_hash, source_hash=self.source_hash, data_hash=self.data_hash,
                    scope_hash=self.scope_hash, selection=self.selection)
