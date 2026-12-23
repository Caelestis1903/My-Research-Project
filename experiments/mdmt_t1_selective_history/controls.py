"""Forward-only action tapes and dose-preserving randomized allocation."""
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np


SOURCE_ARMS = {"G": "P", "D": "P", "L": "P", "T": "P", "GB": "B"}
EMPTY_PREFIX = "0" * 64


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def row_digest(row_ids):
    rows = np.asarray(row_ids)
    if rows.ndim != 1 or rows.dtype != np.int64:
        raise ValueError("Batch row identities must be an int64 vector")
    return sha256(np.ascontiguousarray(rows).tobytes())


def private_rng(profile, seed, epoch, step, source_arm, control, operation):
    key = f"mdmt_4track_20261221|T1|{profile}|{seed}|{epoch}|{step}|{source_arm}|{control}|{operation}"
    entropy = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(entropy))


def domains_array(domain_ids, B):
    domains = np.asarray(domain_ids)
    if domains.shape != (B,) or not np.isin(domains, [0, 1, 2]).all():
        raise ValueError("Invalid domain identity vector")
    return domains.astype(np.int64, copy=False)


def flags(value):
    if not isinstance(value, list) or len(value) != 6 or any(type(x) is not int or x not in (0, 1) for x in value):
        raise ValueError("Invalid six-cell bit vector")
    return np.asarray(value, dtype=np.bool_).reshape(3, 2)


def allocate(u, a, domains, config, epoch, step):
    """Reallocate source row-history counts within their eligibility strata."""
    u = np.asarray(u, dtype=np.bool_).reshape(3, 2)
    a = np.asarray(a, dtype=np.bool_).reshape(3, 2)
    if np.any(a & ~u):
        raise ValueError("Source action violates support eligibility")
    row_u, row_a = u[domains], a[domains]
    m = row_u.sum(axis=1)
    h = row_a.sum(axis=1)
    assigned_h = h.copy()
    control = config["arm"]
    source_arm = SOURCE_ARMS[control]
    rng_args = config["profile"], config["seed"], epoch, step, source_arm, control
    flippable = (m == 2) & (h == 1)
    if control in ("G", "GB"):
        for count in (1, 2):
            rows = np.flatnonzero(m == count)
            if len(rows):
                if np.any(h[rows] != h[rows[0]]):
                    flippable[rows] = True
                assigned_h[rows] = private_rng(*rng_args, f"permute_m{count}").permutation(h[rows])
    if control in ("G", "D", "GB"):
        bits = private_rng(*rng_args, "choose_slot").integers(0, 2, size=len(domains))
        assigned = row_u & (assigned_h == m)[:, None]
        single_choice = (assigned_h == 1) & (m == 2)
        assigned[single_choice, bits[single_choice]] = True
    elif control in ("L", "T"):
        assigned = row_a.copy()
        flippable[:] = False
    else:
        raise ValueError(f"Unknown action control {control}")

    # These equalities are audited at every batch, not just in totals.
    if np.any(assigned & ~row_u) or not np.array_equal(assigned.sum(axis=1), assigned_h):
        raise ValueError("Control allocation failed the support/count invariant")
    for count in (0, 1, 2):
        subset = m == count
        if not np.array_equal(np.bincount(h[subset], minlength=3), np.bincount(assigned_h[subset], minlength=3)):
            raise ValueError("Control allocation changed eligibility-stratified history counts")
    if control == "D" and not np.array_equal(assigned_h, h):
        raise ValueError("D changed a row's history count")
    changed = assigned != row_a
    eligible_flip = np.broadcast_to(flippable[:, None], row_u.shape) & row_u
    return assigned, dict(changed=changed, flippable=eligible_flip, source=row_a, eligible=row_u)


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate action field {key}")
        value[key] = item
    return value


class ActionWriter:
    """Exclusive, deterministic compressed scalar tape; each record links its predecessor."""
    def __init__(self, path, config):
        self.config = config
        self.prefix = EMPTY_PREFIX
        self.last_step = 3 * config["steps_per_epoch"]
        self.raw = self.zipped = self.stream = None
        if path is not None:
            path = Path(path)
            self.raw = path.open("xb")
            self.zipped = gzip.GzipFile(filename="", fileobj=self.raw, mode="wb", mtime=0)
            self.stream = io.TextIOWrapper(self.zipped, encoding="utf-8", newline="\n")

    def append(self, record):
        if record["step"] != self.last_step + 1:
            raise ValueError("Action tape write is out of sequence")
        if record["epoch"] != (record["step"] - 1) // self.config["steps_per_epoch"] + 1:
            raise ValueError("Action tape epoch/step differs")
        slots = record["action_slots"]
        arm = record["arm"]
        body = dict(record, previous_prefix_digest=self.prefix,
                    history_probe_slots=slots if arm in ("P", "G", "D", "L", "T") else 0,
                    history_direction_slots=slots if arm in ("P", "G", "D") else 0,
                    outer_history_slots=slots if arm != "L" else 0,
                    joint_history_slots=slots if arm in ("P", "G", "D") else 0)
        prefix = sha256(canonical(body))
        full = dict(body, prefix_digest=prefix)
        if self.stream is not None:
            self.stream.write(canonical(full).decode("utf-8") + "\n")
        self.last_step = record["step"]
        self.prefix = prefix

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.raw.close()
            self.stream = None


class ActionReader:
    """Read exactly the current source record and validate all available identities."""
    def __init__(self, path, config):
        self.config = config
        self.source_arm = SOURCE_ARMS[config["arm"]]
        if not config.get("source_config_hash"):
            raise ValueError("An exact source configuration hash is required")
        self.stream = gzip.open(path, mode="rt", encoding="utf-8")
        self.prefix = EMPTY_PREFIX
        self.last_step = 3 * config["steps_per_epoch"]

    def take(self, epoch, step, B, order_hash, batch_digest, domain_counts):
        if (step != self.last_step + 1 or epoch != (step - 1) // self.config["steps_per_epoch"] + 1):
            raise ValueError("Source action read is out of sequence")
        line = self.stream.readline()
        if not line:
            raise ValueError(f"Missing source action at step {step}")
        try:
            record = json.loads(line, object_pairs_hook=unique_object)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Malformed source action at step {step}") from exc
        if not isinstance(record, dict):
            raise ValueError("Source action is not a JSON object")
        expected = dict(source_config_hash=self.config["source_config_hash"],
                        config_hash=self.config["source_config_hash"], arm=self.source_arm,
                        profile=self.config["profile"], seed=self.config["seed"],
                        h=self.config["h"], signal=self.config["signal"], epoch=epoch, step=step,
                        B=B, order_hash=order_hash, batch_row_id_digest=batch_digest,
                        n_d=list(domain_counts), previous_prefix_digest=self.prefix)
        for name, value in expected.items():
            if type(record.get(name)) is not type(value) or record.get(name) != value:
                raise ValueError(f"Source action mismatch ({name}) at step {step}")
        prefix = record.pop("prefix_digest", None)
        if prefix != sha256(canonical(record)):
            raise ValueError(f"Source action digest mismatch at step {step}")
        u, a = flags(record.get("u")), flags(record.get("a"))
        if np.any(a & ~u):
            raise ValueError(f"Source action outside eligible slots at step {step}")
        if any(type(count) is not int or count < 0 for count in record["n_d"]) or sum(record["n_d"]) != B:
            raise ValueError(f"Invalid source domain counts at step {step}")
        modes = [0, 0, 0, 0]
        for domain, count in enumerate(domain_counts):
            mode = 2 * int(a[domain, 0]) + int(a[domain, 1])
            modes[mode] += count
        if record.get("row_modes") != modes or record.get("action_slots") != modes[1] + modes[2] + 2*modes[3]:
            raise ValueError(f"Source action exposure mismatch at step {step}")
        slots = record["action_slots"]
        expected_history = slots if self.source_arm == "P" else 0
        if (record.get("history_probe_slots") != expected_history or
                record.get("history_direction_slots") != expected_history or
                record.get("joint_history_slots") != expected_history or
                record.get("outer_history_slots") != slots):
            raise ValueError(f"Source inner/outer history exposure mismatch at step {step}")
        self.prefix = prefix
        self.last_step = step
        return u, a

    def require_end(self):
        if self.last_step != self.config["epochs"] * self.config["steps_per_epoch"]:
            raise ValueError("Source actions ended before the complete trajectory")
        if self.stream.readline():
            raise ValueError("Source action tape has extra or repeated records")

    def close(self):
        self.stream.close()
