"""CCT external-backbone configuration and construction."""

from copy import deepcopy

_NAMES = {
    "b01": "HyperGate", "hypergate": "HyperGate",
    "b02": "AutoIFS", "autoifs": "AutoIFS",
    "mmoe_cross": "MMoE", "mmoe": "MMoE",
}


def baseline_config(name, dataset):
    from .sources import source_lock

    if dataset not in ("movielens", "kuairand"):
        raise ValueError(f"Unregistered baseline dataset {dataset!r}")
    try:
        config = deepcopy(source_lock()["configs"][_NAMES[name.lower()]][dataset])
    except KeyError as exc:
        raise ValueError(f"Unregistered baseline {name!r}") from exc
    return config


def make_baseline(name, schema, config):
    from .autoifs_adapter import AutoIFSAdapter
    from .common import FeatureFields
    from .hypergate_adapter import HyperGateAdapter
    from .mmoe_adapter import MMoEAdapter

    fields = FeatureFields(schema)
    frozen = baseline_config(name, fields.dataset)
    if config != frozen:
        raise ValueError(f"Baseline requires complete frozen configuration for {name}/{fields.dataset}")

    model_type = {"HyperGate": HyperGateAdapter, "AutoIFS": AutoIFSAdapter, "MMoE": MMoEAdapter}
    return model_type[frozen["name"]](fields, frozen)


__all__ = ["baseline_config", "make_baseline"]
