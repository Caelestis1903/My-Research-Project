"""Frozen, label-free Rademacher columns in FeatureSchema order."""
import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
import torch


def digest(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


@dataclass(frozen=True)
class ProjectionSchema:
    fields: tuple
    encoder_hash: str
    scaler_hash: str
    oov_index: int

    @classmethod
    def from_features(cls, features):
        offset, fields = 0, []
        if (set(features.columns) != set(features.sparse_columns) | set(features.dense_columns)
                or set(features.sparse_columns) & set(features.dense_columns)
                or len(set(features.columns)) != len(features.columns)
                or features.columns[-1] != features.domain_column):
            raise ValueError("Invalid frozen projection field definitions")
        for name in features.columns:
            size = features.vocab_sizes[name] if name in features.sparse_columns else None
            if size is not None and size <= features.oov_index:
                raise ValueError(f"Invalid vocabulary size for {name}")
            fields.append((name, offset, size))
            offset += 1 if size is None else size
        return cls(tuple(fields), features.encoder_hash, features.scaler_hash, features.oov_index)

    @property
    def width(self):
        _, offset, size = self.fields[-1]
        return offset + (1 if size is None else size)

    def identity(self):
        return dict(fields=[dict(name=n, offset=o, vocab_size=s, dense=s is None)
                            for n, o, s in self.fields],
                    encoder_hash=self.encoder_hash, scaler_hash=self.scaler_hash, oov_index=self.oov_index)

    @property
    def schema_hash(self):
        return digest(self.identity())


class FixedSignProjector:
    version = "sha256-sign-v1"

    def __init__(self, schema, dataset, seed, K, salt=0):
        self.schema, self.dataset, self.seed, self.K, self.salt = schema, dataset, seed, K, salt
        self.scale = 1 / math.sqrt(K)
        self._key = f"CCT-RP-v1|{dataset}|{schema.schema_hash}|{seed}|{salt}"
        self._signs = None
        self._device_signs = None
        self._identity = None

    def _columns(self):
        if self._signs is None:
            signs = np.empty((self.schema.width, self.K), dtype=np.int8)
            for column in range(self.schema.width):
                raw = b"".join(hashlib.sha256(f"{self._key}|{column}|{block}".encode()).digest()
                               for block in range((self.K + 255) // 256))
                bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")[:self.K]
                signs[column] = bits.astype(np.int8) * 2 - 1
            self._signs = torch.from_numpy(signs)
        return self._signs

    def sign_columns(self, columns):
        if self._device_signs is None or self._device_signs.device != columns.device:
            self._device_signs = self._columns().to(columns.device)
        return self._device_signs[columns]

    @torch.no_grad()
    def project_rows(self, values):
        """Project [rows, fields] encoded input in FP64."""
        out = torch.zeros((len(values), self.K), dtype=torch.float64, device=values.device)
        for index, (_, offset, size) in enumerate(self.schema.fields):
            feature = values[:, index]
            if size is None:
                col = self.sign_columns(torch.tensor(offset, device=values.device))
                out.add_(feature.double()[:, None] * col.double(), alpha=self.scale)
            else:
                out.add_(self.sign_columns(feature.long() + offset).double(), alpha=self.scale)
        return out

    def state_dict(self):
        if self._identity is None:
            identity = dict(version=self.version, dataset=self.dataset, projection_seed=self.seed,
                            projection_salt=self.salt, K=self.K, schema_hash=self.schema.schema_hash,
                            schema=self.schema.identity(),
                            sign_columns_sha256=hashlib.sha256(self._columns().numpy()).hexdigest())
            identity["projection_hash"] = digest(identity)
            self._identity = identity
        return dict(self._identity, schema=self.schema.identity())
