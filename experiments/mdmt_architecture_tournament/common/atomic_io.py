"""Atomic writes for registered scalar worker artifacts."""

import csv
import json
import os
from pathlib import Path
import re
import tempfile

from .config import SUITE_ROOT

_RUN_FILE = re.compile(
    r"(?:run_manifest\.json|epoch_[0-9]{3}\.json|validation_epochs\.csv|"
    r"diagnostic_scalars\.csv|_SUCCESS\.json|preflight\.json)"
)


def output_path(path):
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("Write paths must be absolute and stay within their declared root")
    if any(path.is_relative_to(SUITE_ROOT / owner / "runs") for owner in ("common", "scheme_2")):
        if _RUN_FILE.fullmatch(path.name):
            return path
    raise ValueError("Write path is outside the registered worker artifacts")


def _write(path, emit):
    path = output_path(path)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
        prefix=f".{path.name}.", suffix=".tmp",
    ) as stream:
        tmp = Path(stream.name)
        try:
            emit(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    _write(path, lambda stream: json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False))


def write_csv(path, columns, rows):
    def emit(stream):
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    _write(path, emit)
