import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix


def quality(scores, labels):
    assignments = scores.argmax(axis=1)
    classes, encoded = np.unique(labels, return_inverse=True)
    counts = contingency_matrix(encoded, assignments)
    i, j = linear_sum_assignment(counts, maximize=True)
    assigned_ids = np.unique(assignments)
    matched = np.full(scores.shape[1], -1, dtype=int)
    matched[assigned_ids[j]] = i
    return {
        "acc": float(counts[i, j].sum() / labels.size),
        "macro_f1": f1_score(
            encoded,
            matched[assignments],
            labels=np.arange(len(classes)),
            average="macro",
            zero_division=0,
        ),
        "nmi": normalized_mutual_info_score(labels, assignments),
        "ari": adjusted_rand_score(labels, assignments),
    }


def digest(path):
    with Path(path).open("rb") as f:
        checksum = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False, sort_keys=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
