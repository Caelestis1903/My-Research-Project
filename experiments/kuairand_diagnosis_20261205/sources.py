"""EXP068 RecStudio loader with pinned source verification by file SHA-256."""
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

from torch import nn

from .provenance import LOCK, sha_file


@lru_cache(maxsize=1)
def verify_recstudio(root):
    for entry in LOCK["recstudio"]:
        path = root / entry["path"]
        if sha_file(path) != entry["sha256"]:
            raise ValueError(f"RecStudio source digest differs from EXP068: {path}")


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load pinned RecStudio module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_hypergate_initializer(source_root: str | Path):
    """Return the official initializer from the pinned RecStudio checkout."""
    root = Path(source_root).expanduser().resolve()
    verify_recstudio(root)
    path = root / "recstudio/model/init.py"
    module = sys.modules.get("recstudio.model.init")
    if module is None or Path(module.__file__).resolve() != path:
        module = _module("recstudio.model.init", path)
    return module.xavier_normal_initialization


def load_hypergate_class(source_root: str | Path):
    """Load the official HyperGate class and RecStudio layers without nni.

    RecStudio's root package imports optional experiment tooling (including
    NNI). This loader exposes only the pinned model/layer modules HyperGate
    needs and supplies the narrow base lifecycle that RecStudio's runner owns.
    The HyperGate equations and layers remain the upstream implementations.
    """
    root = Path(source_root).expanduser().resolve()
    verify_recstudio(root)
    base = root / "recstudio"
    if "recstudio.model.multitask.hypergate" in sys.modules:
        module = sys.modules["recstudio.model.multitask.hypergate"]
        if Path(module.__file__).resolve() == base / "model/multitask/hypergate.py":
            return module.HyperGate

    package_paths = {
        "recstudio": base,
        "recstudio.model": base / "model",
        "recstudio.model.module": base / "model/module",
        "recstudio.model.multitask": base / "model/multitask",
    }
    for name, path in package_paths.items():
        package = sys.modules.get(name)
        if package is None:
            package = type(sys)(name)
            package.__path__ = [str(path)]
            package.__package__ = name
            sys.modules[name] = package

    prefix = "recstudio.model.module"
    _module("recstudio.model.init", base / "model/init.py")
    layers = _module(prefix + ".layers", base / "model/module/layers.py")
    ctr = _module(prefix + ".ctr", base / "model/module/ctr.py")
    module_package = sys.modules[prefix]
    module_package.ctr = ctr
    module_package.MLPModule = layers.MLPModule
    module_package.get_act = layers.get_act

    initializer = load_hypergate_initializer(root)

    class MultiTaskBase(nn.Module):
        def __init__(self, config=None, *args, **kwargs):
            super().__init__()
            self.config = config or {}

        def _init_model(self, train_data, drop_unused_field=True):
            self.fields = train_data.use_field
            self.frating = train_data.frating
            self.embed_dim = int(self.config["model"]["embed_dim"])
            key = self.config["eval"].get("multi_domain_key")
            self.domain_dict = train_data.field2token2idx[key] if key else None

        def _init_parameter(self):
            if self.config["train"].get("init_method") != "xavier_normal":
                raise ValueError("Pinned HyperGate lifecycle requires init_method=xavier_normal")
            for _, module in self.named_children():
                module.apply(initializer)

    base_module = type(sys)("recstudio.model.multitask._base")
    base_module._MultiTaskBase = MultiTaskBase
    sys.modules[base_module.__name__] = base_module
    multitask_package = sys.modules["recstudio.model.multitask"]
    multitask_package._base = base_module

    official = _module(
        "recstudio.model.multitask.hypergate",
        base / "model/multitask/hypergate.py",
    )
    return official.HyperGate
