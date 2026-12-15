from pathlib import Path

from main import run
from settings import STUDIES, template

STUDY = None
DATA_DIR = None
OUTPUT_DIR = None
DOWNLOAD = None
MMFD_DIR = None
RANKING_RUN = None

JOB = {
    "dataset": None,
    "split": None,
    "partition": None,
    "seed": None,
    "peers": None,
    "q": None,
    "topology": None,
    "rounds": None,
    "depth": None,
    "bins": None,
    "alpha": None,
    "audit_size": None,
    "budget": None,
    "gamma": None,
    "epochs": None,
}

JOBS = [JOB]

PARAMETERS = {
    "train_fraction": None,
    "audit_fraction": None,
    "min_peer": None,
    "partition_attempts": None,
    "initial_epochs": None,
    "batch_size": None,
    "local_step": None,
    "mixing": None,
    "temperature": None,
    "decimals": None,
    "claim": None,
    "epsilon": None,
    "cap": None,
    "age_cap": None,
    "design_draws": None,
    "kappa": None,
    "chi": None,
    "eta": None,
    "nu": None,
    "delta_screen": None,
    "delta_verify": None,
    "threads": None,
    "replay_rounds": None,
    "audit_budgets": None,
    "nci_pool": None,
    "repeats": None,
    "outer_folds": None,
    "inner_folds": None,
    "mmfd_rank": None,
    "bandwidth": None,
    "heat_times": None,
    "degree_quantiles": None,
    "node_types": None,
    "clip_quantiles": None,
    "pca_dim": None,
    "kernel_dim": None,
    "projection_seed": None,
    "role_bins": None,
    "path_edges": None,
    "mixture_starts": None,
    "regularization": None,
}

SWEEPS = {
    "alpha": None,
    "audit_size": None,
    "budget": None,
    "gamma": None,
    "epochs": None,
}


def path(value):
    return Path(value).expanduser().resolve() if value else None


def launch():
    if STUDY not in STUDIES:
        raise ValueError("STUDY = " + " | ".join(STUDIES))
    plan = template(STUDY)
    plan["settings"] = {name: PARAMETERS[name] for name in plan["settings"]}
    missing = [name for name, value in plan["settings"].items() if value is None]
    if not OUTPUT_DIR:
        missing.append("OUTPUT_DIR")
    if not DATA_DIR:
        missing.append("DATA_DIR")
    if not isinstance(DOWNLOAD, bool):
        missing.append("DOWNLOAD")
    plan["jobs"] = JOBS
    for i, job in enumerate(JOBS):
        missing.extend(f"JOBS[{i}].{key}" for key, val in job.items() if val is None)
    if STUDY == "extension" and not RANKING_RUN:
        missing.append("RANKING_RUN")
    if STUDY == "sensitivity":
        plan["sweeps"] = SWEEPS
        missing.extend("SWEEPS." + name for name, value in SWEEPS.items() if value is None)
    if missing:
        raise ValueError("Unset: " + ", ".join(missing))
    return run(
        STUDY, plan, path(DATA_DIR), path(OUTPUT_DIR), DOWNLOAD, path(MMFD_DIR), path(RANKING_RUN)
    )


if __name__ == "__main__":
    try:
        print(launch())
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc
