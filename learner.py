import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import kmeans_plusplus

from tu_data import Graph


@dataclass(frozen=True)
class PilotData:
    features: np.ndarray
    train_ids: np.ndarray
    audit_ids: np.ndarray
    test_ids: np.ndarray
    peer_train_ids: tuple[np.ndarray, ...]
    wl_fingerprints: tuple[str, ...]
    split_seed: int
    partition_seed: int
    partition_attempts: int
    max_fingerprint_group: int
    n_clusters: int
    wl_depth: int
    wl_bins: int
    temperature: float
    context: str


def _wl_features(
    graphs: tuple[Graph, ...], depth: int, bins: int
) -> tuple[np.ndarray, tuple[str, ...]]:
    features = np.zeros((len(graphs), (depth + 1) * bins), dtype=float)
    fingerprints = []
    for graph, hist in zip(graphs, features):
        tokens = [f"l{label}" for label in graph.node_labels]
        signature = hashlib.sha256()
        for level in range(depth + 1):
            signature.update((",".join(sorted(tokens)) + "\n").encode("utf-8"))
            for token in tokens:
                bucket = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:12], 16) % bins
                hist[level * bins + bucket] += 1.0
            if level == depth:
                break
            updated = []
            for token, neighbors in zip(tokens, graph.neighbors):
                payload = token + "|" + "|".join(sorted(tokens[n] for n in neighbors))
                updated.append(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20])
            tokens = updated
        hist /= max(len(tokens), 1)
        fingerprints.append(signature.hexdigest())
    return np.log1p(features), tuple(fingerprints)


def _split_roles(fingerprints: tuple[str, ...], seed: int, cfg, ids=None) -> tuple[np.ndarray, ...]:
    groups: dict[str, list[int]] = {}
    if ids is None:
        ids = np.arange(len(fingerprints))
    for index in ids:
        groups.setdefault(fingerprints[index], []).append(int(index))

    batches = list(groups.values())
    randomized = [batches[i] for i in np.random.default_rng(seed).permutation(len(batches))]
    stops = np.cumsum([0, *map(len, randomized)])
    n = len(ids)
    train_target = int(cfg.train_fraction * n)
    audit_target = int(cfg.audit_fraction * n)
    first = int(np.argmin(np.abs(stops - train_target)))
    second = int(np.argmin(np.abs(stops - train_target - audit_target)))
    return tuple(
        np.asarray(sorted(i for group in role for i in group), dtype=np.int64)
        for role in (randomized[:first], randomized[first:second], randomized[second:])
    )


def _partition_peers(
    train_ids: np.ndarray,
    labels: np.ndarray,
    seed: int,
    peers: int,
    alpha: float,
    min_peer: int,
    max_attempts: int,
) -> tuple[tuple[np.ndarray, ...], int]:
    rng = np.random.default_rng(seed)
    by_class = [train_ids[labels[train_ids] == label] for label in np.unique(labels[train_ids])]
    for attempt in range(1, max_attempts + 1):
        assignments = [[] for _ in range(peers)]
        for ids in by_class:
            proportions = rng.dirichlet(np.full(peers, alpha))
            counts = rng.multinomial(len(ids), proportions)
            batches = np.split(rng.permutation(ids), np.cumsum(counts)[:-1])
            for peer, batch in enumerate(batches):
                assignments[peer].extend(batch)
        if min(map(len, assignments)) >= min_peer:
            return tuple(np.asarray(sorted(ids), dtype=np.int64) for ids in assignments), attempt
    if min_peer * peers > len(train_ids):
        raise ValueError("Insufficient training graphs")
    for peer in range(peers):
        while len(assignments[peer]) < min_peer:
            donor = max(assignments, key=len)
            assignments[peer].append(donor.pop(int(rng.integers(len(donor)))))
    return tuple(np.array(sorted(ids), dtype=np.int64) for ids in assignments), max_attempts + 1


def _distances(features: np.ndarray, centers: np.ndarray) -> np.ndarray:
    squared = (
        np.einsum("ij,ij->i", features, features)[:, None]
        + np.einsum("ij,ij->i", centers, centers)[None, :]
        - 2.0 * np.einsum("ij,kj->ik", features, centers)
    )
    return np.maximum(squared, 0.0)


def _lloyd(features: np.ndarray, start: np.ndarray, epochs: int, step: float) -> np.ndarray:
    centers = start.copy()
    for _ in range(epochs):
        groups = np.argmin(_distances(features, centers), axis=1)
        for cluster in range(len(centers)):
            members = features[groups == cluster]
            if len(members):
                centers[cluster] += step * (members.mean(axis=0) - centers[cluster])
    return centers


def predict(pilot: PilotData, centers: np.ndarray, ids: np.ndarray) -> np.ndarray:
    if centers.shape != (pilot.n_clusters, pilot.features.shape[1]):
        raise ValueError("Expected one aligned prototype bank")
    logits = (
        -_distances(pilot.features[np.asarray(ids, dtype=np.int64)], centers) / pilot.temperature
    )
    numerators = np.exp(logits - logits.max(axis=1, keepdims=True))
    return numerators / numerators.sum(axis=1, keepdims=True)


def all_peer_predictions(pilot: PilotData, centers: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return np.asarray([predict(pilot, bank, ids) for bank in centers])


def rng(seed, round_no, purpose):
    return np.random.default_rng(np.random.SeedSequence([seed, round_no, purpose]))


def canonicalize(maps, decimals):
    rounded = np.asarray(np.round(maps, decimals), dtype="<f8", order="C")
    if not np.isfinite(rounded).all():
        raise ValueError("Local learner produced a nonfinite operator")
    rounded[rounded == 0] = 0
    return rounded


def align(centers, reference):
    _, order = linear_sum_assignment(_distances(reference, centers))
    return centers[order]


def initial_maps(pilot, seed, epochs, decimals):
    bank = []
    for client, ids in enumerate(pilot.peer_train_ids):
        local = pilot.features[ids]
        initial, _ = kmeans_plusplus(
            local,
            n_clusters=pilot.n_clusters,
            random_state=int(rng(seed, client, 0).integers(2**32)),
        )
        bank.append(_lloyd(local, initial, epochs, 1.0))
    return canonicalize(np.stack([align(centers, bank[0]) for centers in bank]), decimals)


def proposals(pilot, bank, seed, round_no, topology, epochs, cfg):
    result = np.empty_like(bank)
    size = len(bank)
    for client, ids in enumerate(pilot.peer_train_ids):
        neighbors = ((client - 1) % size, (client + 1) % size)
        if topology == "Complete":
            neighbors = tuple(i for i in range(size) if i != client)
        start = (1 - cfg.mixing) * bank[client] + cfg.mixing * bank[list(neighbors)].mean(axis=0)
        stream = rng(seed, round_no, 100 + client)
        for _ in range(epochs):
            sample = stream.choice(ids, min(cfg.batch_size, len(ids)), replace=False)
            start = _lloyd(pilot.features[sample], start, 1, cfg.local_step)
        result[client] = align(start, bank[client])
    return canonicalize(result, cfg.decimals)


def _nci_split(signatures, seed, size, cfg):
    grouped = {}
    for i, sig in enumerate(signatures):
        grouped.setdefault(sig, []).append(i)
    blocks = list(grouped.values())
    audit = []
    for i in rng(seed, 0, 41).permutation(len(blocks)):
        if len(audit) + len(blocks[i]) <= size:
            audit.extend(blocks[i])
        if len(audit) == size:
            break
    if len(audit) != size:
        raise ValueError("Cannot allocate the specified fingerprint-disjoint NCI1 pool")
    remain = np.setdiff1d(np.arange(len(signatures)), audit)
    a, b, test = _split_roles(signatures, seed, cfg, remain)
    return np.union1d(a, b), np.array(sorted(audit)), test


def _timing_split(signatures, labels, seed, cfg):
    from sklearn.model_selection import StratifiedGroupKFold

    def divide(ids, k):
        splitter = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
        a, b = next(splitter.split(ids, labels[ids], np.asarray(signatures)[ids]))
        return ids[a], ids[b]

    training, audit = divide(np.arange(len(labels)), cfg.outer_folds)
    train, inner = divide(training, cfg.inner_folds)
    return train, audit, inner


def load_features(dataset, case, cfg, mmfd_dir):
    from representations import graph_features

    wl, signatures = _wl_features(dataset.graphs, case.depth, case.bins)
    raw = graph_features(dataset, case, cfg, mmfd_dir)
    return wl, signatures, raw


def prepare(dataset, raw, case, cfg):
    features, signatures, extra = raw
    if case.study == "nci1":
        train, audit, test = _nci_split(signatures, case.split, cfg.nci_pool, cfg)
    elif case.study in ("timing", "pilot"):
        train, audit, test = _timing_split(signatures, dataset.labels, case.split, cfg)
    else:
        train, audit, test = _split_roles(signatures, case.split, cfg)
    groups = [{signatures[i] for i in ids} for ids in (train, audit, test)]
    if not all(groups) or sum(map(len, groups)) != len(set(signatures)):
        raise ValueError("Invalid feature split")
    from representations import transform

    idf = 1 + np.log((len(train) + 1) / (1 + np.count_nonzero(features[train], axis=0)))
    wl = features * idf
    wl /= np.maximum(np.linalg.norm(wl, axis=1, keepdims=True), np.finfo(float).eps)
    matrix = transform(case.feature, wl, extra, train, cfg, dataset.n_clusters)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite feature matrix")
    minimum = max(dataset.n_clusters, cfg.min_peer)
    peers, attempts = _partition_peers(
        train,
        dataset.labels,
        case.partition,
        case.peers,
        case.alpha,
        minimum,
        cfg.partition_attempts,
    )
    if not np.array_equal(np.sort(np.concatenate(peers)), train):
        raise ValueError("Peer assignment mismatch")
    context = hashlib.sha256(dataset.source_sha256.encode())
    for x in (train, audit, test, *peers, matrix):
        x.setflags(write=False)
        context.update(str(x.shape).encode())
        context.update(x.tobytes())
    context.update(repr((case.depth, case.bins, cfg.temperature, dataset.n_clusters)).encode())
    return PilotData(
        matrix,
        train,
        audit,
        test,
        peers,
        signatures,
        case.split,
        case.partition,
        attempts,
        max(Counter(signatures).values()),
        dataset.n_clusters,
        case.depth,
        case.bins,
        cfg.temperature,
        context.hexdigest(),
    )
