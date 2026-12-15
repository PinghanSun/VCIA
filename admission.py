from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class DecisionConfig:
    q: int
    kappa: float
    chi: float
    gamma: float
    nu: float
    eta: float
    age_cap: int
    epsilon: float
    claim_cap: float
    delta_screen: float
    delta_verify: float

    @classmethod
    def normalized(cls, q, *, n_clusters, kappa, chi, nu, **kwargs):
        output_range = 2 / n_clusters
        return cls(
            q, kappa=kappa * output_range, chi=chi * output_range, nu=nu * output_range, **kwargs
        )

    def validate(self, n_peers, n_clusters):
        output_range = 2 / n_clusters
        if not isinstance(self.q, (int, np.integer)) or not 1 <= self.q <= n_peers:
            raise ValueError("q must be an integer between 1 and the number of peers")
        if not (0 < self.chi <= output_range and 0 <= self.nu < self.kappa <= output_range):
            raise ValueError("kappa, chi, and nu must be in the native d_K range")
        if not (
            0 < self.gamma < 1
            and 0 < self.eta <= 1
            and 0 < self.delta_screen < 1
            and 0 < self.delta_verify < 1
        ):
            raise ValueError("gamma and the failure budgets must be in (0, 1), eta in (0, 1]")
        if not (
            np.isfinite(self.epsilon)
            and self.epsilon > 0
            and np.isfinite(self.claim_cap)
            and self.claim_cap > 0
            and np.isfinite(self.age_cap)
            and self.age_cap > 0
        ):
            raise ValueError("epsilon, claim cap, and age cap must be positive")


@dataclass(frozen=True)
class Candidate:
    selected: tuple[int, ...]
    H: int
    A: float
    U: float
    phi: float
    ell: float


@dataclass(frozen=True)
class VerificationResult:
    accepted: bool
    ell: float
    phi: float
    upper_ell: float
    upper_phi: float
    flips: int
    draws: int
    unique_graphs: int
    drift_failed: bool
    assignment_failed: bool
    seconds: float


@dataclass(frozen=True)
class ExactResult:
    ell: float
    phi: float
    flips: int
    size: int
    within_tolerance: bool


class _Pool:
    def __init__(self, current, stored, current_claims, stored_claims, indices, config):
        current = np.asarray(current)
        stored = np.asarray(stored)
        if current.ndim != 3 or current.shape != stored.shape:
            raise ValueError("current and stored must share the (peer, graph, cluster) shape")
        self.n_peers, self.n_graphs, self.n_clusters = current.shape
        if self.n_peers < 2 or self.n_graphs < 1 or self.n_clusters < 2:
            raise ValueError("the pool needs at least two peers, one graph, and two clusters")
        config.validate(self.n_peers, self.n_clusters)
        if indices is not None:
            current, stored = current[:, indices], stored[:, indices]
        current = np.asarray(current, dtype=np.float64)
        stored = np.asarray(stored, dtype=np.float64)
        for outputs in (current, stored):
            if (
                not np.all(np.isfinite(outputs))
                or np.any(outputs < 0)
                or not np.allclose(outputs.sum(axis=-1), 1.0, rtol=0.0, atol=5e-7)
            ):
                raise ValueError("each accessed peer output must be a probability vector")
        self.cur_weights = self._weights(current_claims, config)
        self.mem_weights = self._weights(stored_claims, config)
        self.cur_weighted = self.cur_weights[:, None, None] * current
        self.mem_weighted = self.mem_weights[:, None, None] * stored
        self.range = 2 / self.n_clusters

    def _weights(self, claims, config):
        claims = np.asarray(claims, dtype=np.float64)
        if claims.shape != (self.n_peers,) or np.any(claims < 0) or not np.all(np.isfinite(claims)):
            raise ValueError("each peer must have a finite nonnegative claim")
        return config.epsilon + np.minimum(claims, config.claim_cap)

    def composed(self, selected):
        take_current = np.zeros(self.n_peers, dtype=bool)
        take_current[list(selected)] = True
        weighted = np.where(take_current[:, None, None], self.cur_weighted, self.mem_weighted)
        weights = np.where(take_current, self.cur_weights, self.mem_weights)
        return weighted.sum(axis=0) / weights.sum()


def _selected(candidate, n_peers):
    values = candidate.selected if isinstance(candidate, Candidate) else tuple(candidate)
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < n_peers for i in values) or len(
        set(values)
    ) != len(values):
        raise ValueError("selected identities must be distinct zero-based peer indices")
    return values


def aggregate(current, stored, current_claims, stored_claims, selected, config):
    pool = _Pool(current, stored, current_claims, stored_claims, None, config)
    return pool.composed(_selected(selected, pool.n_peers))


def _draw_counts(indices, n_graphs):
    draws = np.asarray(indices)
    if (
        draws.ndim != 1
        or len(draws) < 2
        or not np.issubdtype(draws.dtype, np.integer)
        or np.any(draws < 0)
        or np.any(draws >= n_graphs)
    ):
        raise ValueError("probe draws must be at least two valid graph indices")
    return np.unique(draws, return_counts=True)


def _distance(left, right):
    return np.abs(left - right).mean(axis=-1)


def _moments(values, counts, draws):
    mean = float(np.dot(values, counts) / draws)
    variance = float(np.dot((values - mean) ** 2, counts) / (draws - 1))
    return mean, variance


def empirical_bernstein_upper(mean, variance, output_range, draws, alpha):
    log_term = np.log(2 / alpha)
    radius = np.sqrt(2 * variance * log_term / draws) + 7 * output_range * log_term / (
        3 * (draws - 1)
    )
    return float(min(output_range, mean + radius))


def clopper_pearson_upper(flips, draws, alpha):
    if flips == draws:
        return 1.0
    if flips == 0:
        return float(-np.expm1(np.log(alpha) / draws))
    return float(beta.isf(alpha, flips + 1, draws - flips))


def _composition_effect(pool, selected, baseline, baseline_labels, counts):
    output = pool.composed(selected)
    distances = _distance(output, baseline)
    flips = int(np.dot(output.argmax(axis=-1) != baseline_labels, counts))
    return distances, flips


def _full_key(candidate):
    return (-candidate.H, -candidate.A, candidate.phi, candidate.ell, candidate.selected)


def verify(current, stored, current_claims, stored_claims, candidate, verify_idx, config):
    start = perf_counter()
    indices, counts = _draw_counts(verify_idx, np.shape(current)[1])
    draws = int(counts.sum())
    pool = _Pool(current, stored, current_claims, stored_claims, indices, config)
    selected = _selected(candidate, pool.n_peers)
    if len(selected) != config.q or (isinstance(candidate, Candidate) and candidate.H < 1):
        raise ValueError(
            "verification requires one selected, positive-update exact-quota candidate"
        )
    baseline = pool.composed(())
    distances, flips = _composition_effect(
        pool, selected, baseline, baseline.argmax(axis=-1), counts
    )
    ell, variance = _moments(distances, counts, draws)
    alpha = config.delta_verify / 2
    upper_ell = empirical_bernstein_upper(ell, variance, pool.range, draws, alpha)
    upper_phi = clopper_pearson_upper(flips, draws, alpha)
    drift_failed = upper_ell > config.chi
    assignment_failed = upper_phi > config.gamma
    return VerificationResult(
        not (drift_failed or assignment_failed),
        ell,
        flips / draws,
        upper_ell,
        upper_phi,
        flips,
        draws,
        len(indices),
        drift_failed,
        assignment_failed,
        perf_counter() - start,
    )


def exact(current, stored, current_claims, stored_claims, candidate, config):
    pool = _Pool(current, stored, current_claims, stored_claims, None, config)
    selected = _selected(candidate, pool.n_peers)
    baseline = pool.composed(())
    counts = np.ones(pool.n_graphs, dtype=np.int64)
    distances, flips = _composition_effect(
        pool, selected, baseline, baseline.argmax(axis=-1), counts
    )
    ell, phi = float(distances.mean()), flips / pool.n_graphs
    return ExactResult(ell, phi, flips, pool.n_graphs, ell <= config.chi and phi <= config.gamma)


def mask(choice):
    return None if choice is None else sum(1 << i for i in choice.selected)


def search(
    cur, mem, claims, old_claims, changed, ages, draws, config, policy, valid, budget, stream, trace
):
    ids, weights = _draw_counts(draws, cur.shape[1])
    m = len(draws)
    pool = _Pool(cur, mem, claims, old_claims, ids, config)
    peers = tuple(int(i) for i in np.flatnonzero(valid))
    if len(peers) < max(2, config.q):
        raise ValueError("Insufficient valid peers")
    total_weight = pool.cur_weights[list(peers)].sum()
    current = pool.cur_weighted[list(peers)].sum(axis=0) / total_weight
    stats = {}
    eligible = []
    for i in peers:
        other = [j for j in peers if j != i]
        bg_sum = pool.cur_weighted[other].sum(axis=0)
        bg_weight = pool.cur_weights[other].sum()
        background = bg_sum / bg_weight
        denominator = bg_weight + pool.mem_weights[i]
        substituted = (bg_sum + pool.mem_weighted[i]) / denominator
        j = _distance(current, substituted)
        d = _distance(current, background) - _distance(substituted, background)
        mean, var = _moments(j, weights, m)
        upper = None
        if policy != "Unscreened":
            upper = (
                mean
                if policy == "Census-Direct"
                else empirical_bernstein_upper(
                    mean, var, pool.range, m, config.delta_screen / len(peers)
                )
            )
        stats[i] = {
            "J": mean,
            "D": float(d @ weights / m),
            "upper": upper,
            "u": bool(changed[i] and mean > config.nu),
        }
        if upper is None or upper <= config.kappa:
            eligible.append(i)
    masks = list(combinations(eligible, config.q))
    if budget != "all" and len(masks) > budget:
        masks = [masks[j] for j in stream.permutation(len(masks))[:budget]]
    baseline = pool.composed(())
    labels = baseline.argmax(axis=-1)
    capped = np.minimum(ages, config.age_cap)
    margin = 1.0 if policy == "Census-Direct" else config.eta
    positive = []
    feasible = 0
    records = []
    for subset in masks:
        distances, flips = _composition_effect(pool, subset, baseline, labels, weights)
        ell, phi = float(distances @ weights / m), flips / m
        if trace:
            records.append(
                {
                    "selected": subset,
                    "ell": ell,
                    "phi": phi,
                    "G_ok": ell <= margin * config.chi,
                    "X_ok": phi <= margin * config.gamma,
                    "H": sum(stats[i]["u"] for i in subset),
                }
            )
        if (
            policy not in ("J-Rank", "No-Composition", "Reassignment only")
            and ell > margin * config.chi
        ):
            continue
        if policy not in ("J-Rank", "No-Composition", "Drift only") and phi > margin * config.gamma:
            continue
        feasible += 1
        useful = [i for i in subset if stats[i]["u"]]
        if useful:
            positive.append(
                Candidate(
                    subset,
                    len(useful),
                    float(capped[useful].sum()),
                    sum(stats[i]["upper"] or 0.0 for i in subset),
                    phi,
                    ell,
                )
            )

    def priority(candidate):
        if policy in ("J-Rank", "J-Rank-Feasible"):
            return candidate.U, candidate.selected
        if policy == "Drop count":
            return -candidate.A, candidate.phi, candidate.ell, candidate.selected
        if policy == "Drop age":
            return -candidate.H, candidate.phi, candidate.ell, candidate.selected
        if policy == "Drop both":
            return candidate.phi, candidate.ell, candidate.selected
        return _full_key(candidate)

    choice = min(positive, key=priority, default=None)
    detail = {
        "peers": stats,
        "eligible": len(eligible),
        "evaluations": len(masks),
        "feasible": feasible,
        "reason": "screen"
        if not masks
        else "constraints"
        if not feasible
        else "zero_count"
        if choice is None
        else "nominated",
    }
    if trace:
        detail["candidates"] = records
    return choice, detail
