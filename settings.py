from dataclasses import asdict, dataclass, fields, replace
from itertools import product
from math import isfinite
from types import SimpleNamespace

from tu_data import TU_DATASETS

RANKERS = ("VCIA", "J-Rank-Feasible")
ABLATIONS = (
    *RANKERS,
    "No-Composition",
    "Drift only",
    "Reassignment only",
    "Drop both",
    "Drop count",
    "Drop age",
)
PROFILES = (
    "VCIA",
    "J-Rank",
    "Unscreened",
    "Census-Audit",
    "No-Verify",
    "Census-Direct",
    "J-Rank-Feasible",
)
SWEEPS = ("alpha", "audit_size", "budget", "gamma", "epochs")
FEATURES = {
    "spectral": ("mmfd", "mmfd_spectral"),
    "topology": ("topology", "topology_wl"),
    "role": ("role", "role_mixture"),
    "mmfd": ("mmfd",),
}
ARMS = {
    "ranking": (*RANKERS, "No-Verify"),
    "extension": RANKERS,
    "ablation": ABLATIONS,
    "mmfd": (*RANKERS, "No-Composition"),
    "composition": ("VCIA",),
    "replay": ("VCIA",),
    "timing": ("VCIA", "Unscreened"),
    "pilot": ("VCIA", "Unscreened"),
    "nci1": ("VCIA",),
    "trajectory": PROFILES,
    "sensitivity": ("VCIA",),
    "budget": ("VCIA", "No-Composition"),
    **{
        key: (*RANKERS, "Stored-only", "Pooled K-means") for key in ("topology", "spectral", "role")
    },
}
STUDIES = tuple(ARMS)
COMMON = [
    "temperature",
    "kappa",
    "chi",
    "eta",
    "nu",
    "epsilon",
    "cap",
    "age_cap",
    "claim",
    "delta_screen",
    "delta_verify",
    "design_draws",
    "local_step",
    "batch_size",
    "mixing",
    "initial_epochs",
    "min_peer",
    "partition_attempts",
    "decimals",
    "train_fraction",
    "audit_fraction",
    "threads",
]
EXTRAS = {
    "mmfd": "mmfd_rank",
    "spectral": "mmfd_rank bandwidth",
    "topology": "heat_times degree_quantiles node_types clip_quantiles pca_dim kernel_dim projection_seed",
    "role": "role_bins path_edges kernel_dim projection_seed mixture_starts regularization",
    "replay": "replay_rounds",
    "timing": "repeats outer_folds inner_folds",
    "pilot": "outer_folds inner_folds",
    "budget": "audit_budgets",
    "nci1": "audit_budgets nci_pool",
}
POSITIVE_INTS = {
    "threads",
    "age_cap",
    "design_draws",
    "batch_size",
    "initial_epochs",
    "min_peer",
    "partition_attempts",
    "mmfd_rank",
    "pca_dim",
    "kernel_dim",
    "role_bins",
    "mixture_starts",
    "repeats",
    "outer_folds",
    "inner_folds",
    "nci_pool",
}
ARRAYS = {
    "heat_times",
    "degree_quantiles",
    "node_types",
    "clip_quantiles",
    "path_edges",
    "replay_rounds",
    "audit_budgets",
}


@dataclass(frozen=True)
class Inputs:
    dataset: str
    split: int
    partition: int
    seed: int
    peers: int
    q: int
    topology: str
    rounds: int
    depth: int
    bins: int
    alpha: float
    audit_size: int
    budget: int | str
    gamma: float
    epochs: int

    @property
    def condition_key(self):
        return tuple(
            getattr(self, f.name)
            for f in fields(Inputs)
            if f.name not in ("split", "partition", "seed")
        )

    def validate(self):
        for f in fields(Inputs):
            x = getattr(self, f.name)
            if f.type is int and (type(x) != int or x < 0):
                raise ValueError(f.name)
            if f.type is float and (type(x) not in (int, float) or not isfinite(x) or x < 0):
                raise ValueError(f.name)
        if self.dataset not in TU_DATASETS or self.topology not in ("Ring", "Complete"):
            raise ValueError("dataset or topology")
        if self.budget != "all" and (type(self.budget) != int or self.budget < 1):
            raise ValueError("budget must be a positive integer or 'all'")
        if not (
            self.peers >= 2
            and 1 <= self.q <= self.peers
            and self.alpha > 0
            and 0 < self.gamma < 1
            and self.audit_size >= 2
            and min(self.rounds, self.bins, self.epochs) > 0
        ):
            raise ValueError("Invalid experiment parameters")


@dataclass(frozen=True)
class Case(Inputs):
    study: str
    arm: str
    feature: str
    order: int
    factor: str


def template(study):
    if study not in STUDIES:
        raise ValueError(f"Unknown study {study}")
    result = {
        "settings": dict.fromkeys([*COMMON, *EXTRAS.get(study, "").split()]),
        "jobs": [dict.fromkeys(f.name for f in fields(Inputs))],
    }
    if study == "sensitivity":
        result["sweeps"] = dict.fromkeys(SWEEPS)
    return result


def settings(study, values):
    blank = template(study)["settings"]
    missing = [k for k in blank if values.get(k) is None]
    if missing or values.keys() - blank.keys():
        raise ValueError(f"Unset {missing}, unknown {sorted(values.keys() - blank.keys())}")
    for k, x in values.items():
        if k in ARRAYS:
            if (
                not isinstance(x, list)
                or not x
                or not all(type(v) in (int, float) and isfinite(v) for v in x)
            ):
                raise ValueError(k)
            if k in ("audit_budgets", "replay_rounds") and any(
                type(v) != int or v < (2 if k == "audit_budgets" else 1) for v in x
            ):
                raise ValueError(k)
        elif (
            type(x) not in (int, float)
            or not isfinite(x)
            or x < 0
            or k in POSITIVE_INTS
            and (type(x) != int or x == 0)
            or k in ("decimals", "projection_seed")
            and type(x) != int
        ):
            raise ValueError(k)
    c = SimpleNamespace(**values)
    if not (
        c.design_draws >= 2
        and c.temperature > 0
        and c.claim <= c.cap
        and 0 < c.local_step <= 1
        and c.mixing <= 1
        and min(c.train_fraction, c.audit_fraction) > 0
        and c.train_fraction + c.audit_fraction < 1
    ):
        raise ValueError("Invalid training, audit, or split settings")
    if not (
        c.epsilon > 0
        and c.cap > 0
        and 0 < c.delta_screen < 1
        and 0 < c.delta_verify < 1
        and 0 <= c.nu < c.kappa <= 1
        and 0 < c.chi <= 1
        and 0 < c.eta <= 1
    ):
        raise ValueError("Invalid decision parameters")
    if study in ("timing", "pilot") and min(c.outer_folds, c.inner_folds) < 2:
        raise ValueError("At least two folds required")
    if study == "topology" and (
        len(c.clip_quantiles) != 2
        or not 0 <= c.clip_quantiles[0] < c.clip_quantiles[1] <= 1
        or any(not 0 <= v <= 1 for v in c.degree_quantiles)
        or min(c.heat_times) <= 0
    ):
        raise ValueError("Invalid topology feature settings")
    if study == "role" and any(a >= b for a, b in zip(c.path_edges, c.path_edges[1:])):
        raise ValueError("Path histogram edges must increase")
    if study == "spectral" and c.bandwidth <= 0:
        raise ValueError("Positive spectral bandwidth required")
    return c


def expand(jobs):
    if not jobs:
        raise ValueError("jobs")
    for job in jobs:
        if set(job) != {f.name for f in fields(Inputs)}:
            raise ValueError("Job fields must match Inputs")
        for k, v in job.items():
            if v is None or v == []:
                raise ValueError(f"Unset job field {k}")
        for values in product(*(v if isinstance(v, list) else [v] for v in job.values())):
            item = Inputs(**dict(zip(job, values)))
            item.validate()
            yield item


def cases(study, cfg, plan, selected=None):
    seen = set()
    if study == "sensitivity":
        sweep = plan["sweeps"]
        if set(sweep) != set(SWEEPS) or any(
            not isinstance(v, list) or not v for v in sweep.values()
        ):
            raise ValueError("All sensitivity sweeps require explicit values")
    for item in expand(plan["jobs"]):
        if study == "nci1" and item.dataset != "NCI1":
            raise ValueError("NCI1 dataset required")

        if study == "extension" and item.condition_key not in selected:
            continue
        if study == "replay" and max(cfg.replay_rounds) > item.rounds:
            raise ValueError("Replay round beyond trajectory")
        for feature in FEATURES.get(study, ("wl",)):
            repeats = range(cfg.repeats) if study == "timing" else (0,)
            for order in repeats:
                arms = ARMS[study]
                for arm in arms[::-1] if order % 2 else arms:
                    base = Case(
                        **asdict(item),
                        arm=arm,
                        study=study,
                        feature=feature,
                        order=order,
                        factor="",
                    )
                    variants = [base]
                    if study == "sensitivity":
                        variants.extend(
                            replace(base, factor=k, **{k: v})
                            for k, values in sweep.items()
                            for v in values
                            if v != getattr(base, k)
                        )
                    if study == "budget" and arm == "VCIA":
                        variants.extend(
                            replace(base, audit_size=m)
                            for m in cfg.audit_budgets
                            if m != item.audit_size
                        )
                    for case in variants:
                        case.validate()
                        if case in seen:
                            raise ValueError(f"Duplicate trajectory {case}")
                        seen.add(case)
                        yield case
