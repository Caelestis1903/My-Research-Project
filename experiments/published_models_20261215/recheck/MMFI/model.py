"""Published MMFI readout and task-tower regularization candidates."""

from collections import OrderedDict

from torch import nn

from ...MMFI import ROUTING, build_model as build_original


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    # Construct every candidate from the hard model's initialization stream.
    model = build_original(feature_specs, num_domains=num_domains, num_tasks=num_tasks,
                           config={**config, "hard_sparse": True}, train_data=train_data)
    model.hard_sparse = config["hard_sparse"]
    dropout = config.get("tower_dropout", 0)
    model.reporting_metadata.update(hard_sparse=model.hard_sparse, tower_dropout=dropout)
    if not model.hard_sparse:
        for cells in model.cells:
            for cell in cells:
                cell.pair_reduce = None
    if dropout > 0:
        for task, tower in enumerate(model.towers):
            layers = OrderedDict()
            for name, layer in tower.named_children():
                layers[name] = layer
                if isinstance(layer, nn.ReLU):
                    layers[f"dropout_{name}"] = nn.Dropout(dropout)
            model.towers[task] = nn.Sequential(layers)
    return model
