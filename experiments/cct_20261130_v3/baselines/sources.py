"""Verify and load the pinned upstream runtime files by immutable content."""

from contextlib import contextmanager
from functools import cache
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType
from urllib.request import urlopen

from torch import nn


@cache
def source_lock():
    return json.loads(Path(__file__).with_name("source_lock.json").read_bytes())


def source_root():
    return Path.home() / ".cache" / "cct_20261130_v3" / "upstream"


def _verify(content, entry):
    sha256 = hashlib.sha256(content).hexdigest()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if sha256 != entry["sha256"] or blob != entry["git_blob"]:
        raise ValueError(f"Upstream baseline source mismatch: {entry['path']}")


def stage_sources():
    """Explicit setup for new machines. Model construction only reads verified files."""
    for group, locked in source_lock()["upstream"].items():
        repo, commit = locked["repository"], locked["commit"]
        for entry in locked["files"]:
            relative = entry["path"]
            path = source_root() / group / relative
            if path.exists():
                _verify(path.read_bytes(), entry)
                continue
            url = f"https://raw.githubusercontent.com/{repo}/{commit}/{relative}"
            with urlopen(url, timeout=30) as response:
                content = response.read()
            _verify(content, entry)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def _file_contents(group):
    locked = source_lock()["upstream"][group]
    files = {}
    for entry in locked["files"]:
        name = entry["path"]
        path = source_root() / group / name
        try:
            content = path.read_bytes()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Pinned baseline source missing. Run "
                "python -m experiments.cct_20261130_v3.baselines.sources"
            ) from exc
        _verify(content, entry)
        files[name] = content
    return files


@contextmanager
def _temporary_modules(prefix):
    def belongs(name):
        return name == prefix or name.startswith(prefix + ".")

    previous = {name: sys.modules.pop(name) for name in tuple(sys.modules) if belongs(name)}
    try:
        yield
    finally:
        for name in tuple(sys.modules):
            if belongs(name):
                del sys.modules[name]
        sys.modules.update(previous)


def _module(name, content=None, path=None):
    module = ModuleType(name)
    sys.modules[name] = module
    if content is None:
        module.__path__ = []
    else:
        module.__file__ = str(path)
        module.__package__ = name.rpartition(".")[0]
        exec(compile(content, module.__file__, "exec"), module.__dict__)
    return module


@cache
def load_autoifs_class():
    files = _file_contents("autoifs")
    root = source_root() / "autoifs"
    with _temporary_modules("modules"):
        parent = _module("modules")
        for name in ("layers", "autoifs"):
            relative = f"modules/{name}.py"
            module = _module(f"modules.{name}", files[relative], root / relative)
            setattr(parent, name, module)
        return parent.autoifs.AutoIFS


@cache
def load_recstudio_classes():
    files = _file_contents("recstudio")
    root = source_root() / "recstudio"
    with _temporary_modules("recstudio"):
        for name in ("recstudio", "recstudio.model", "recstudio.model.multitask",
                     "recstudio.model.module"):
            _module(name)

        def load(name):
            relative = name.replace(".", "/") + ".py"
            return _module(name, files[relative], root / relative)

        initializer = load("recstudio.model.init").xavier_normal_initialization

        class MultiTaskBase(nn.Module):
            """Pinned EXP068 subset of the RecStudio construction lifecycle."""

            def __init__(self, config):
                super().__init__()
                self.config = config

            def _init_model(self, train_data, drop_unused_field=False):
                self.fields = train_data.use_field
                self.frating = train_data.frating
                self.embed_dim = self.config["model"]["embed_dim"]
                key = self.config["eval"]["multi_domain_key"]
                self.domain_dict = train_data.field2token2idx[key]

            def _init_parameter(self):
                for module in self.children():
                    module.apply(initializer)

        base = _module("recstudio.model.multitask._base")
        base._MultiTaskBase = MultiTaskBase
        layers = load("recstudio.model.module.layers")
        package = sys.modules["recstudio.model.module"]
        package.ctr = load("recstudio.model.module.ctr")
        package.MLPModule = layers.MLPModule
        package.get_act = layers.get_act
        return {"HyperGate": load("recstudio.model.multitask.hypergate").HyperGate,
                "MMoE": load("recstudio.model.multitask.mmoe").MMoE}


if __name__ == "__main__":
    stage_sources()
