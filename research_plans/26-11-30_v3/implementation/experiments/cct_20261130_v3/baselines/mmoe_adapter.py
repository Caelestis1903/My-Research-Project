"""Two-task RecStudio MMoE with the natural domain as an input feature."""

from .common import RecStudioAdapter
from .sources import load_recstudio_classes


class MMoEAdapter(RecStudioAdapter):
    def __init__(self, fields, config):
        super().__init__(load_recstudio_classes()["MMoE"], fields, config, domain_padding=True)
