from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA, KernelPCA
from sklearn.mixture import GaussianMixture

EPS = np.finfo(float).eps


def adjacency(graph):
    a = np.zeros((len(graph.neighbors),) * 2)
    for row, neighbors in enumerate(graph.neighbors):
        a[row, list(neighbors)] = 1
    return a


def mmfd(graph, rank):
    a = adjacency(graph)
    np.fill_diagonal(a, 1)
    values, vectors = np.linalg.eigh(a)
    ids = np.argsort(-np.abs(values), kind="stable")[:rank]
    return np.sqrt(np.sum(np.square(vectors[:, ids].mean(axis=0)) * np.abs(values[ids])))


def structure(graph, cfg, roles):
    a = adjacency(graph)
    n = len(a)
    if roles:
        np.fill_diagonal(a, 0)
    d = a.sum(axis=1)
    denom = d * (d - 1)
    tri = np.einsum("ij,ij->i", a @ a, a)
    local = np.divide(tri, denom, out=np.zeros_like(d), where=denom > 0)
    if roles:
        degree = d / max(1, n - 1)
        neighbors = np.divide(a @ degree, d, out=np.zeros_like(d), where=d > 0)
        hist = [
            np.histogram(np.clip(v, 0, 1), bins=cfg.role_bins, range=(0, 1))[0] / n
            for v in (degree, neighbors, local)
        ]
        paths = shortest_path(a, directed=False, unweighted=True)[np.triu_indices(n, 1)]
        lengths = np.histogram(paths, bins=[*cfg.path_edges, np.inf])[0] / max(1, len(paths))
        return np.sqrt(np.concatenate([*hist, lengths]))
    norm = np.divide(1.0, np.sqrt(d), out=np.zeros_like(d), where=d > 0)
    laplacian = np.diag((d > 0).astype(float)) - a * np.outer(norm, norm)
    eigen = np.linalg.eigvalsh(laplacian)
    heat = np.exp(-np.outer(eigen, cfg.heat_times)).mean(axis=0)
    types = [np.mean(np.asarray(graph.node_labels) == kind) for kind in cfg.node_types]
    return np.r_[
        np.log1p([n, d.mean(), d.std(), d.max()]),
        local.mean(),
        np.quantile(d, cfg.degree_quantiles),
        types,
        heat,
    ]


def graph_features(dataset, case, cfg, mmfd_dir):
    if case.feature == "wl":
        return None
    if case.feature.startswith("mmfd"):
        if mmfd_dir is None:
            return np.array([mmfd(g, cfg.mmfd_rank) for g in dataset.graphs])[:, None]
        with np.load(Path(mmfd_dir) / (case.dataset + ".npz"), allow_pickle=False) as bank:
            if (
                str(bank["source_sha256"].item()) != dataset.source_sha256
                or int(bank["rank"].item()) != cfg.mmfd_rank
            ):
                raise ValueError("MMFD archive or rank mismatch")
            if not np.array_equal(bank["graph_ids"], np.arange(len(dataset.graphs))):
                raise ValueError("MMFD graph order mismatch")
            scalar = bank["mmfd"]
            if (
                scalar.shape != (len(dataset.graphs),)
                or scalar.dtype.kind != "f"
                or not np.isfinite(scalar).all()
            ):
                raise ValueError("Expected one finite MMFD scalar per graph")
            return scalar.astype(float)[:, None]
    return np.stack([structure(graph, cfg, case.study == "role") for graph in dataset.graphs])


def scale(x, train):
    centered = x - x[train].mean(axis=0)
    rms = np.sqrt(np.square(centered[train]).sum(axis=1).mean())
    if not rms > EPS:
        raise ValueError("Constant training representation")
    return centered / rms


def spectral(x, train, bandwidth):
    width = bandwidth * pdist(x[train], metric="cityblock").mean()
    if not width > EPS:
        raise ValueError("Invalid spectral bandwidth")
    affinity = np.exp(-cdist(x, x[train], "sqeuclidean") / width**2)
    sub = affinity[train].copy()
    np.fill_diagonal(sub, 0)
    degrees = sub.sum(axis=1)
    if np.any(degrees <= 0):
        raise ValueError("Disconnected kernel")
    norm = sub / np.sqrt(np.outer(degrees, degrees))
    values, vectors = eigh(norm, subset_by_index=(len(train) - 2, len(train) - 1))
    if abs(values[0]) <= EPS:
        raise ValueError("Singular spectral extension")
    cross = affinity / np.sqrt(np.outer(affinity.sum(axis=1), degrees))
    axis = cross @ vectors[:, 0] / values[0]
    axis[train] = vectors[:, 0]
    return scale(axis[:, None], train)


def transform(feature, wl, raw, train, cfg, k):
    if feature == "wl":
        return wl
    if feature == "mmfd":
        return scale(raw, train)
    if feature == "mmfd_spectral":
        return spectral(raw, train, cfg.bandwidth)
    x = raw
    if feature.startswith("topology"):
        lo, hi = np.quantile(raw[train], cfg.clip_quantiles, axis=0)
        keep = hi > lo
        x = scale(np.clip((raw[:, keep] - lo[keep]) / (hi - lo)[keep], 0, 1), train)
        if feature == "topology":
            return x
        pca = PCA(cfg.pca_dim, svd_solver="randomized", random_state=cfg.projection_seed).fit(
            wl[train]
        )
        x = np.column_stack((x, scale(pca.transform(wl), train)))
    dist = np.median(pdist(x[train], "sqeuclidean"))
    kpca = KernelPCA(
        n_components=cfg.kernel_dim,
        kernel="rbf",
        gamma=1 / max(dist, EPS),
        eigen_solver="arpack",
        random_state=cfg.projection_seed,
    ).fit(x[train])
    features = scale(kpca.transform(x), train)
    if feature == "role_mixture":
        mixture = GaussianMixture(
            n_components=k,
            covariance_type="tied",
            n_init=cfg.mixture_starts,
            reg_covar=cfg.regularization,
            random_state=cfg.projection_seed,
        ).fit(features[train])
        return scale(mixture.predict_proba(features)[:, 1:], train)
    return features
