"""Fixed ordinary/joint schedule and row assignment."""

import hashlib
import struct

import numpy as np
import torch

MEMBER_COUNT = 3
JOINT_PERIOD = 4
ASSIGNMENT_HASH = (
    'SHA256(b"member_assign\\0" + struct.pack("<QQq", seed, epoch, row_id))[:8] '
    "little-endian unsigned % 3"
)


def is_joint(optimizer_step):
    return optimizer_step % JOINT_PERIOD == 0


def assign_members(seed, epoch, row_ids):
    return np.fromiter(
        (
            int.from_bytes(
                hashlib.sha256(b"member_assign\0" + struct.pack("<QQq", seed, epoch, row_id)).digest()[:8],
                "little",
            ) % MEMBER_COUNT
            for row_id in row_ids
        ),
        dtype=np.int64,
        count=len(row_ids),
    )


def ordinary_groups(seed, context, device):
    assignments = assign_members(seed, context["epoch"], context["row_id_cpu"])
    by_member = [np.flatnonzero(assignments == k) for k in range(MEMBER_COUNT)]
    by_domain = [
        np.flatnonzero(context["domain_cpu"][rows] == d)
        for rows in by_member
        for d in range(3)
    ]
    indices = torch.from_numpy(np.concatenate((*by_member, *by_domain))).to(device, non_blocking=True)
    sizes = tuple(map(len, by_member))
    domain_groups = indices[len(assignments):].split(tuple(map(len, by_domain)))
    return indices[:len(assignments)], sizes, tuple(
        domain_groups[3 * k:3 * k + 3] for k in range(MEMBER_COUNT)
    )
