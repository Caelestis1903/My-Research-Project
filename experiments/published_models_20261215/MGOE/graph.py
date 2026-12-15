"""Train-only macro graphs and history snapshots."""

import resource
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from ._cache import array_hash, cached_arrays, file_hash
from .graph_keys import GRAPH_KEYS

CLUSTERS = 20
RECENT = 20
TAU = 1.3
# Even a dense CSR Gram at the direct limit fits within ~110 MiB of values/indices.
DIRECT_LIMIT = 3_000


def merged_graph(user, item, labels, shape):
    # Sparse duplicate accumulation implements a union for each task independently.
    task_edges = []
    for task in range(2):
        positive = labels[:, task] == 1
        edges = sparse.csr_matrix(
            (np.ones(positive.sum(), dtype=np.float64), (user[positive], item[positive])),
            shape=shape,
        )
        edges.data.fill(1 << task)
        task_edges.append(edges)
    return task_edges[0] + task_edges[1]


def gram_squared(matrix, transpose, vectors):
    return matrix @ (transpose @ (matrix @ (transpose @ vectors)))


def gram_diagonal(matrix, transpose):
    diagonal = np.empty(matrix.shape[0], dtype=np.float64)
    for start in range(0, len(diagonal), 256):
        stop = min(start + 256, len(diagonal))
        gram_rows = matrix[start:stop] @ transpose
        diagonal[start:stop] = np.asarray(gram_rows.power(2).sum(axis=1)).ravel()
    return diagonal


def gram_distances(diagonal, members, mapped):
    centers = np.einsum("ij,ij->j", members, mapped)
    return np.maximum(diagonal[:, None] - 2 * mapped + centers, 0)


def weighted_members(labels, weights, clusters, distances):
    rows = np.arange(len(labels))
    membership = np.zeros((len(labels), clusters), dtype=np.float64)
    membership[rows, labels] = weights
    mass = membership.sum(axis=0)
    empty = np.flatnonzero(mass == 0)
    if len(empty):
        # Move the farthest eligible entity first, breaking ties by stable row order.
        for row in np.argsort(-distances[rows, labels], kind="stable"):
            source = labels[row]
            if mass[source] <= weights[row]:
                continue
            target = empty[0]
            membership[row, source] = 0.0
            membership[row, target] = weights[row]
            mass[source] -= weights[row]
            mass[target] = weights[row]
            empty = empty[1:]
            if not len(empty):
                break
    return membership / mass


def implicit_kmeans(matrix, weights, n_clusters):
    """Weighted k-means++ and Lloyd updates on Gram rows without storing the Gram."""
    transpose = matrix.T.tocsr()
    diagonal = gram_diagonal(matrix, transpose)
    rows = np.arange(len(weights))
    rng = np.random.RandomState(1)
    first = rng.choice(len(rows), p=weights / weights.sum())
    members = np.zeros((len(rows), n_clusters), dtype=np.float64)
    members[first, 0] = 1
    mapped = gram_squared(matrix, transpose, members[:, :1])
    nearest = gram_distances(diagonal, members[:, :1], mapped)[:, 0]
    selected = {first}
    trials = 2 + int(np.log(n_clusters))
    for cluster in range(1, n_clusters):
        potential = np.cumsum(weights * nearest)
        if potential[-1] > 0:
            picks = np.searchsorted(potential, rng.uniform(size=trials) * potential[-1])
            picks = np.minimum(picks, len(rows) - 1)
        else:
            picks = np.array([next(row for row in rows if row not in selected)])
        candidates = np.zeros((len(rows), len(picks)), dtype=np.float64)
        candidates[picks, np.arange(len(picks))] = 1
        distances = gram_distances(
            diagonal, candidates, gram_squared(matrix, transpose, candidates)
        )
        closest = np.minimum(nearest[:, None], distances)
        chosen = int(np.argmin(weights @ closest))
        members[picks[chosen], cluster] = 1
        selected.add(picks[chosen])
        nearest = closest[:, chosen]

    mapped = gram_squared(matrix, transpose, members)
    average = np.full((len(rows), 1), 1.0 / len(rows))
    variance_sum = diagonal.mean() - float((average.T @ gram_squared(
        matrix, transpose, average
    ))[0, 0])
    tolerance = max(variance_sum / len(rows), 0.0) * 1e-4
    old_labels = np.full(len(rows), -1)
    for iteration in range(1, 301):
        distances = gram_distances(diagonal, members, mapped)
        labels = np.argmin(distances, axis=1)
        if np.array_equal(labels, old_labels):
            return labels, iteration
        updated = weighted_members(labels, weights, n_clusters, distances)
        mapped_updated = gram_squared(matrix, transpose, updated)
        shift = np.sum((updated - members) * (mapped_updated - mapped))
        members, mapped, old_labels = updated, mapped_updated, labels
        if shift <= tolerance:
            break
    return np.argmin(gram_distances(diagonal, members, mapped), axis=1), iteration


def cluster(matrix):
    started = time.monotonic()
    strong = matrix.copy()
    strong.data = (strong.data >= 2).astype(np.float64)
    count = np.asarray(strong.sum(axis=1)).ravel()
    weights = np.where(count > 9, 2.0, np.where(count < 5, 0.5, 1.0))
    k = min(CLUSTERS, matrix.shape[0])
    if matrix.shape[0] <= DIRECT_LIMIT:
        fit = KMeans(n_clusters=k, random_state=1, n_init=1, max_iter=300).fit(
            matrix @ matrix.T, sample_weight=weights
        )
        labels, iterations, algorithm = fit.labels_, fit.n_iter_, "explicit_sparse_gram"
    else:
        labels, iterations = implicit_kmeans(matrix, weights, k)
        algorithm = "implicit_gram_lloyd"
    return labels, {
        "algorithm": algorithm, "iterations": int(iterations),
        "entities": matrix.shape[0], "requested_clusters": k,
        "seconds": time.monotonic() - started,
    }


def align_clusters(raw_labels, current_ids, previous):
    # Canonical local order follows the first entity in each nonempty cluster.
    local = np.unique(raw_labels, return_index=True)[1]
    label_order = raw_labels[np.sort(local)]
    positions = np.full(CLUSTERS, -1, dtype=np.int64)
    positions[label_order] = np.arange(len(label_order))
    labels = positions[raw_labels]
    overlap = np.zeros((len(label_order), CLUSTERS), dtype=np.int64)
    current_old = previous[current_ids]
    common = current_old >= 0
    np.add.at(overlap, (labels[common], current_old[common]), 1)
    local_ids, old_ids = linear_sum_assignment(overlap, maximize=True)
    matching = {int(left): int(right) for left, right in zip(local_ids, old_ids)
                if overlap[left, right]}
    available = iter(sorted(set(range(CLUSTERS)).difference(matching.values())))
    mapping = np.array([matching[label] if label in matching else next(available)
                        for label in range(len(label_order))])
    aligned = mapping[labels]
    return aligned, {
        "macros": np.bincount(aligned, minlength=CLUSTERS).tolist(),
        "common_entities": int(common.sum()),
        "matches": [{"local": left, "previous": right, "overlap": int(overlap[left, right])}
                    for left, right in matching.items()],
        "local_to_slot": mapping.tolist(),
    }


def macro_weights(adjacency, active):
    weights = np.zeros(adjacency.shape, dtype=np.float32)
    scores = np.exp(np.log1p(adjacency[:, active]) / TAU)
    if len(active):
        weights[:, active] = (scores / scores.sum(axis=1, keepdims=True)).astype(np.float32)
    return weights


def recent_neighbors(source, neighbor, entity_count):
    neighbors = np.zeros((entity_count, RECENT), dtype=np.int32)
    order = np.argsort(source, kind="stable")
    sorted_source = source[order]
    counts = np.bincount(sorted_source, minlength=entity_count)
    starts = counts.cumsum() - counts
    position = np.arange(len(source)) - starts[sorted_source]
    slot = position - np.maximum(counts[sorted_source] - RECENT, 0)
    keep = slot >= 0
    neighbors[sorted_source[keep], slot[keep]] = neighbor[order[keep]]
    return neighbors


def build_snapshots(rows, users, items, event_time, labels):
    started = time.monotonic()
    vocab_u, user = np.unique(users, return_inverse=True)
    vocab_i, item = np.unique(items, return_inverse=True)
    user, item = user + 1, item + 1
    order = np.lexsort((rows, event_time))
    sorted_time = event_time[order]
    # A cutoff on a new timestamp is already legal; only extend a split tie.
    cuts = [len(rows) * percent // 100 for percent in (10, 30, 60)]
    for j, cut in enumerate(cuts):
        if 0 < cut < len(rows) and sorted_time[cut - 1] == sorted_time[cut]:
            cuts[j] = int(np.searchsorted(sorted_time, sorted_time[cut], side="right"))
    ends = [0, *cuts, len(rows)]
    row_order = np.argsort(rows, kind="stable")
    version = np.empty(len(rows), dtype=np.uint8)
    version[order] = np.searchsorted(cuts, np.arange(len(rows)), side="right")
    arrays = {"u_vocab": vocab_u, "i_vocab": vocab_i, "train_rows": rows[row_order],
              "train_versions": version[row_order]}
    sizes = {"u": len(vocab_u) + 2, "i": len(vocab_i) + 2}
    arrays["frequencies"] = np.zeros((len(ends), sizes["u"], CLUSTERS, 2), dtype=np.int32)
    for side, size in sizes.items():
        arrays[f"{side}_seen"] = np.zeros((len(ends), size), dtype=bool)
        arrays[f"{side}_active"] = np.zeros((len(ends), CLUSTERS), dtype=bool)
        arrays[f"{side}_cluster"] = np.full((len(ends), size), -1, dtype=np.int32)
        for hop in (1, 2):
            arrays[f"{side}_{hop}"] = np.zeros((len(ends), size, CLUSTERS), dtype=np.float32)
        arrays[f"{side}_recent"] = np.zeros((len(ends), size, 2, RECENT), dtype=np.int32)

    receipts = []
    for snap, end in enumerate(ends):
        prefix = order[:end]
        details = {
            "snapshot": snap, "rows": end, "row_sha256": array_hash(rows[prefix]),
            "last_event_time": int(sorted_time[end - 1]) if end else None,
            "next_event_time": int(sorted_time[end]) if end < len(rows) else None,
        }
        if end:
            u, i, y = user[prefix], item[prefix], labels[prefix]
            u_ids, u_local = np.unique(u, return_inverse=True)
            i_ids, i_local = np.unique(i, return_inverse=True)
            matrix = merged_graph(u_local, i_local, y, (len(u_ids), len(i_ids)))
            details["positive_edges"] = matrix.nnz
            details["positive_events"] = y.sum(axis=0).astype(np.int64).tolist()
            transpose = matrix.T.tocsr()
            cluster_ids = {}
            for side, ids, source in (("u", u_ids, matrix), ("i", i_ids, transpose)):
                raw, clustering = cluster(source)
                aligned, alignment = align_clusters(
                    raw, ids, arrays[f"{side}_cluster"][snap - 1]
                )
                details[side] = {**clustering, **alignment}
                arrays[f"{side}_cluster"][snap, ids] = aligned
                arrays[f"{side}_seen"][snap, ids] = True
                cluster_ids[side] = aligned
                arrays[f"{side}_active"][snap, aligned] = True

            u_col = sparse.csr_matrix(
                (np.ones(len(u_ids)), (np.arange(len(u_ids)), cluster_ids["u"])),
                shape=(len(u_ids), CLUSTERS),
            )
            i_col = sparse.csr_matrix(
                (np.ones(len(i_ids)), (np.arange(len(i_ids)), cluster_ids["i"])),
                shape=(len(i_ids), CLUSTERS),
            )
            u1, i1 = matrix @ i_col, transpose @ u_col
            for side, hop, ids, adjacent, users_of_slots in (
                ("u", 1, u_ids, u1, "i"), ("u", 2, u_ids, matrix @ i1, "u"),
                ("i", 1, i_ids, i1, "u"), ("i", 2, i_ids, transpose @ u1, "i"),
            ):
                active = np.flatnonzero(arrays[f"{users_of_slots}_active"][snap])
                arrays[f"{side}_{hop}"][snap, ids] = macro_weights(adjacent.toarray(), active)
            for task in range(2):
                positive = y[:, task] == 1
                exposure = positive if task == 0 else slice(None)
                arrays["u_recent"][snap, :, task] = recent_neighbors(
                    u[exposure], i[exposure], sizes["u"]
                )
                arrays["i_recent"][snap, :, task] = recent_neighbors(
                    i[exposure], u[exposure], sizes["i"]
                )
                frequency_index = u[positive] * CLUSTERS + cluster_ids["i"][i_local[positive]]
                arrays["frequencies"][snap, :, :, task] = np.bincount(
                    frequency_index, minlength=sizes["u"] * CLUSTERS
                ).reshape(sizes["u"], CLUSTERS)
        receipts.append(details)
    return arrays, {
        "versions": receipts, "build_seconds": time.monotonic() - started,
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


def prepare_graph(train_data, config):
    started = time.monotonic()
    rows = train_data.rows.numpy()
    labels = train_data.y.numpy()
    users, items, event_time = (train_data.x[key].numpy() for key in GRAPH_KEYS)
    domains = train_data.domain.numpy()
    if not len(rows) or np.any(domains != config["route_id"]):
        raise ValueError("MGOE graph requires the nonempty Train route for one domain")
    identity = {
        "version": file_hash(Path(__file__)),
        "dataset": config["dataset"], "data_identity": config["data_identity"],
        "domain": int(config["route_id"]), "clusters": CLUSTERS, "recent": RECENT,
        "tau": TAU, "partition_percentiles": [10, 30, 60], "cluster_seed": 1,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__,
        "train": [array_hash(value) for value in (rows, users, items, event_time, labels)],
    }

    def build():
        with threadpool_limits(limits=1):
            return build_snapshots(rows, users, items, event_time, labels)

    arrays, receipt = cached_arrays(config["cache_dir"], "graph", identity, build)
    return arrays, {**receipt, "domain": int(config["route_id"]),
                    "access_seconds": time.monotonic() - started}
