"""Use the original MPT-Rec GRL horizon with the recheck fit budget."""

from importlib import import_module

original = import_module("..MPT-Rec", __package__)
ROUTING = original.ROUTING


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    model = original.build_model(
        feature_specs, num_domains=num_domains, num_tasks=num_tasks,
        config=dict(config, max_epochs=config["grl_horizon_epochs"]), train_data=train_data,
    )
    model.reporting_metadata = {
        "fit_max_epochs": config["max_epochs"],
        "grl_horizon_epochs": config["grl_horizon_epochs"],
    }
    return model
