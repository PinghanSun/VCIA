import hashlib
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

TU_DATASETS = {
    "IMDB-BINARY": (1000, 2, "b291ec8b26d85c70faa2ba0a2433e1f407ed2ef5d0fc072d36b9a95e49a1bb27"),
    "NCI1": (4110, 2, "10e1458f3bd9224f14e6d7627e74dcfd13e48d376d73935e7bd2900590ef1d82"),
    "MUTAG": (188, 2, "c419bdc853c367d2d83da4973c45100954ae15e10f5ae2cddde6ca431f8207f6"),
    "PROTEINS": (1113, 2, "2da8de15284b88edabca2888ce5444d62f364ed41159260977088c4e53d4d848"),
    "ENZYMES": (600, 6, "13d832eb6ffa084192daf6e5750250028a18437ee692c38d29a10cd60e18aaf4"),
}


@dataclass(frozen=True)
class Graph:
    neighbors: tuple[tuple[int, ...], ...]
    node_labels: tuple[int, ...]


@dataclass(frozen=True)
class Dataset:
    graphs: tuple[Graph, ...]
    labels: np.ndarray
    source_sha256: str
    n_clusters: int


def _tu_lines(archive: zipfile.ZipFile, name: str, file: str) -> list[str]:
    return archive.read(f"{name}/{name}_{file}.txt").decode("utf-8").splitlines()


def load_tu(zip_path: str | Path, name: str) -> Dataset:
    path = Path(zip_path).resolve(strict=True)
    expected_size, expected_classes, expected_digest = TU_DATASETS[name]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_digest:
        raise ValueError(
            f"Dataset SHA-256 for {name} differs from the registered archive: {digest}"
        )
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("TU archive CRC mismatch")
        indicator = [int(line) - 1 for line in _tu_lines(archive, name, "graph_indicator")]
        raw_labels = np.asarray(
            [int(line) for line in _tu_lines(archive, name, "graph_labels")],
            dtype=np.int64,
        )
        node_labels = (
            None
            if name == "IMDB-BINARY"
            else [int(line) for line in _tu_lines(archive, name, "node_labels")]
        )
        edges = _tu_lines(archive, name, "A")
    if len(raw_labels) != expected_size:
        raise ValueError(f"Expected the complete {expected_size}-graph {name} archive at {path}")
    classes, labels = np.unique(raw_labels, return_inverse=True)
    if len(classes) != expected_classes or set(indicator) != set(range(len(labels))):
        raise ValueError("Unexpected class count or invalid graph indicator")
    if node_labels is not None and len(indicator) != len(node_labels):
        raise ValueError("TU graph indicator and node label counts differ")

    nodes_by_graph = [[] for _ in labels]
    for node, graph in enumerate(indicator):
        nodes_by_graph[graph].append(node)
    adjacency = [set() for _ in indicator]
    for edge in edges:
        first, second = (int(item) - 1 for item in edge.replace(",", " ").split())
        if not (
            0 <= first < len(indicator)
            and 0 <= second < len(indicator)
            and indicator[first] == indicator[second]
        ):
            raise ValueError("TU edge leaves its graph")
        adjacency[first].add(second)
        adjacency[second].add(first)

    graphs = []
    for nodes in nodes_by_graph:
        local_index = {node: index for index, node in enumerate(nodes)}
        neighbors = tuple(tuple(sorted(local_index[n] for n in adjacency[node])) for node in nodes)
        labels_at_nodes = (
            tuple(map(len, neighbors))
            if node_labels is None
            else tuple(node_labels[node] for node in nodes)
        )
        graphs.append(Graph(neighbors, labels_at_nodes))
    return Dataset(tuple(graphs), labels, digest, expected_classes)


def read_dataset(folder, name, *, fetch=False):
    if name not in TU_DATASETS:
        raise ValueError(name)
    path = Path(folder) / f"{name}.zip"
    if fetch and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{name}-", delete=False) as f:
            staged = Path(f.name)
        try:
            with (
                urlopen(
                    f"https://www.chrsmrrs.com/graphkerneldatasets/{name}.zip", timeout=60
                ) as src,
                staged.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
            loaded = load_tu(staged, name)
            staged.replace(path)
            return loaded
        finally:
            staged.unlink(missing_ok=True)
    return load_tu(path, name)
