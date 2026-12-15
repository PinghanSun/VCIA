import hmac
import secrets
from dataclasses import asdict, dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from admission import DecisionConfig, aggregate, exact, mask, search, verify
from learner import (
    all_peer_predictions,
    initial_maps,
    predict,
    proposals,
    rng,
)


@dataclass(frozen=True)
class State:
    maps: np.ndarray
    claims: np.ndarray
    last_submit: np.ndarray
    last_content: np.ndarray

    def __post_init__(self):
        for value in (self.maps, self.claims, self.last_submit, self.last_content):
            value.setflags(write=False)

    def fingerprint(self):
        return state_id(self.maps, self.claims)

    def version(self):
        return sha256(
            self.fingerprint().encode() + self.last_submit.tobytes() + self.last_content.tobytes()
        ).hexdigest()


def operator_key(operator):
    return sha256(np.asarray(operator, dtype="<f8").tobytes()).hexdigest()


def state_id(maps, claims):
    return sha256(maps.tobytes() + np.asarray(claims, dtype="<f8").tobytes()).hexdigest()


class PredictionCache:
    def __init__(self, pilot):
        self.pilot = pilot
        self.outputs = {}
        self.seen_graphs = set()
        self.requested = 0
        self.evaluated = 0
        self.calls = 0
        self.seconds = 0.0

    def get(self, operators, ids):
        self.seen_graphs.update(ids.tolist())
        output = []
        for operator in operators:
            cached = self.outputs.setdefault(operator_key(operator), {})
            missing = np.asarray(
                [graph_id for graph_id in ids if graph_id not in cached], dtype=int
            )
            self.requested += len(ids)
            if missing.size:
                start = perf_counter()
                predicted = predict(self.pilot, operator, missing)
                self.seconds += perf_counter() - start
                cached.update(zip(missing.tolist(), predicted))
                self.evaluated += len(missing)
                self.calls += 1
            output.append(np.stack([cached[graph_id] for graph_id in ids]))
        return np.stack(output)


def draw_ids(pilot, seed, round_no, phase, count):
    drawn = rng(seed, round_no, phase).choice(pilot.audit_ids, size=count, replace=True)
    unique, inverse = np.unique(drawn, return_inverse=True)
    return drawn, unique, inverse


def full_state(state, maps, claims, selected):
    ii = np.asarray(selected, dtype=int)
    combined_maps, combined_claims = state.maps.copy(), state.claims.copy()
    combined_maps[ii], combined_claims[ii] = maps[ii], claims[ii]
    return combined_maps, combined_claims


def counts(state, maps, claims, selected):
    take = np.zeros(len(maps), dtype=bool)
    take[list(selected)] = True
    op = np.any(maps != state.maps, axis=(1, 2)) & take
    claim = (claims != state.claims) & take
    return {
        "operator_only": int(np.sum(op & ~claim)),
        "claim_only": int(np.sum(claim & ~op)),
        "joint": int(np.sum(op & claim)),
    }, op | claim


def decision_config(pilot, case, cfg):
    config = DecisionConfig.normalized(
        case.q,
        n_clusters=pilot.n_clusters,
        kappa=cfg.kappa,
        chi=cfg.chi,
        gamma=case.gamma,
        nu=cfg.nu,
        eta=cfg.eta,
        age_cap=cfg.age_cap,
        epsilon=cfg.epsilon,
        claim_cap=cfg.cap,
        delta_screen=cfg.delta_screen,
        delta_verify=cfg.delta_verify,
    )
    config.validate(case.peers, pilot.n_clusters)
    return config


def initialize(pilot, case, cfg):
    maps = initial_maps(pilot, case.seed, cfg.initial_epochs, cfg.decimals)
    return State(
        maps,
        np.full(case.peers, cfg.claim, dtype=float),
        np.zeros(case.peers, int),
        np.zeros(case.peers, int),
    )


def readout(pilot, state, config):
    scores = all_peer_predictions(pilot, state.maps, pilot.test_ids)
    return aggregate(scores, scores, state.claims, state.claims, (), config)


def sign(key, context, t, i, operator, claim):
    header = repr((context, t, i, operator_key(operator), float(claim).hex())).encode()
    return hmac.digest(key, header, "sha256")


class Authority:
    def __init__(self, peers):
        self.keys = tuple(secrets.token_bytes(32) for _ in range(peers))

    def issue(self, context, t, maps, claims):
        return tuple(
            sign(key, context, t, i, maps[i], claims[i]) for i, key in enumerate(self.keys)
        )

    def validate(self, context, t, maps, claims, tags):
        expected = self.issue(context, t, maps, claims)
        return np.array(
            [
                i < len(tags)
                and isinstance(tags[i], bytes)
                and hmac.compare_digest(tags[i], token)
                and np.isfinite(maps[i]).all()
                and np.isfinite(claims[i])
                and claims[i] >= 0
                for i, token in enumerate(expected)
            ],
            dtype=bool,
        )


@dataclass(frozen=True)
class Frame:
    t: int
    old: State
    maps: np.ndarray
    claims: np.ndarray
    valid: np.ndarray
    changed: np.ndarray
    context: str

    def __post_init__(self):
        for array in (self.maps, self.claims, self.valid, self.changed):
            array.setflags(write=False)

    def evaluate(self, cache, ids):
        return (
            cache.get(self.maps, ids),
            cache.get(self.old.maps, ids),
            self.claims,
            self.old.claims,
        )

    def bind(self, choice, transcript):
        target = state_id(*full_state(self.old, self.maps, self.claims, choice.selected))
        return sha256(
            repr(
                (
                    self.context,
                    self.t,
                    self.old.version(),
                    state_id(self.maps, self.claims),
                    tuple(self.valid),
                    choice,
                    target,
                    transcript,
                )
            ).encode()
        ).hexdigest(), target

    def finalize(self, choice, transcript, binding, config):
        selected = choice.selected
        if (
            len(set(selected)) != config.q
            or len(selected) != config.q
            or not self.valid[list(selected)].all()
            or self.bind(choice, transcript) != binding
        ):
            raise ValueError("Commit binding mismatch")
        claims = self.claims
        new_maps, new_claims = full_state(self.old, self.maps, claims, selected)
        if state_id(new_maps, new_claims) != binding[1]:
            raise ValueError("State digest mismatch")
        details, changed = counts(self.old, self.maps, claims, selected)
        submit = self.old.last_submit.copy()
        content = self.old.last_content.copy()
        submit[list(selected)] = self.t
        content[changed] = self.t
        return State(new_maps, new_claims, submit, content), details


def freeze(pilot, case, cfg, t, state, authority):
    maps = proposals(pilot, state.maps, case.seed, t, case.topology, case.epochs, cfg)
    claims = state.claims.copy()
    context = sha256(repr((pilot.context, case, cfg, state.version())).encode()).hexdigest()
    tags = authority.issue(context, t, maps, claims)
    valid = authority.validate(context, t, maps, claims, tags)
    maps[~valid] = state.maps[~valid]
    claims[~valid] = state.claims[~valid]
    _, changed = counts(state, maps, claims, range(case.peers))
    return Frame(t, state, maps, claims, valid, changed, context)


def design_batch(pilot, case, cfg, t, arm):
    if arm == "Census-Direct":
        return pilot.audit_ids, pilot.audit_ids, np.arange(len(pilot.audit_ids))
    return draw_ids(pilot, case.seed, t, 1, cfg.design_draws)


def evaluate_nominee(pilot, case, config, frame, choice, cache, arm, log):
    if arm == "No-Verify":
        return True
    if arm in ("Census-Audit", "Census-Direct"):
        log["audit_graphs"] = len(pilot.audit_ids)
        outcome = exact(*frame.evaluate(cache, pilot.audit_ids), choice, config)
        log["audit"] = asdict(outcome)
        return outcome.within_tolerance
    draws, ids, inverse = draw_ids(pilot, case.seed, frame.t, 2, case.audit_size)
    log.update(
        audit_draws=len(draws),
        audit_graphs=len(ids),
        audit_hash=sha256(draws.tobytes()).hexdigest(),
    )
    result = verify(*frame.evaluate(cache, ids), choice, inverse, config)
    log["audit"] = asdict(result)
    return result.accepted


def decide(pilot, case, cfg, config, frame, arm, cache, log):
    log["valid"] = int(frame.valid.sum())
    if log["valid"] < max(2, case.q):
        log["reason"] = "insufficient"
        return frame.old, None
    if not frame.changed.any():
        log["reason"] = "unchanged"
        return frame.old, None
    t = frame.t
    draws, ids, inverse = design_batch(pilot, case, cfg, t, arm)
    log.update(design_draws=len(draws), design_hash=sha256(draws.tobytes()).hexdigest())
    inputs = frame.evaluate(cache, ids)
    ages = t - frame.old.last_content
    choice, detail = search(
        *inputs,
        frame.changed,
        ages,
        inverse,
        config,
        arm,
        frame.valid,
        case.budget,
        rng(case.seed, t, 3),
        case.study == "composition" and arm == "VCIA",
    )
    log.update(detail)
    if choice is None:
        return frame.old, None
    log.update(mask=mask(choice), nominee=asdict(choice))
    transcript = (arm, config, log["design_hash"], state_id(*inputs[:2]), repr(detail))
    binding = frame.bind(choice, transcript)
    log["binding"] = binding[0]
    if not evaluate_nominee(pilot, case, config, frame, choice, cache, arm, log):
        log["reason"] = "audit"
        return frame.old, choice
    updated, committed = frame.finalize(choice, transcript, binding, config)
    log.update(
        committed,
        admitted=True,
        reason="committed",
        replacements=committed["operator_only"] + committed["joint"],
        detectable=choice.H,
        ages=[int(ages[i]) for i in choice.selected if detail["peers"][i]["u"]],
    )
    return updated, choice


def run_round(pilot, case, cfg, config, t, state, authority, *, snapshot=None, compare=None):
    arm = compare or case.arm
    log = {
        "t": t,
        "arm": arm,
        "mask": None,
        "admitted": False,
        "replacements": 0,
        "detectable": 0,
        "ages": [],
        "evaluations": 0,
        "design_draws": 0,
        "audit_draws": 0,
        "above": None,
        "reason": "invalid",
    }
    cache = PredictionCache(pilot)
    frame = snapshot
    start = perf_counter()
    try:
        if frame is None:
            frame = freeze(pilot, case, cfg, t, state, authority)
        elif frame.old is not state or frame.t != t:
            raise ValueError("Replay state mismatch")
        new, choice = decide(pilot, case, cfg, config, frame, arm, cache, log)
    except (ValueError, ArithmeticError, RuntimeError, OSError) as error:
        log.update(reason="failure", error=str(error))
        new, choice = state, None
    log.update(
        seconds=perf_counter() - start,
        misses=cache.evaluated,
        requests=cache.requested,
        inference_seconds=cache.seconds,
        state=new.fingerprint(),
        version=new.version(),
    )
    if choice is not None:
        census = exact(*frame.evaluate(cache, pilot.audit_ids), choice, config)
        log.update(census=asdict(census), above=not census.within_tolerance)
    return new, log, frame, choice
