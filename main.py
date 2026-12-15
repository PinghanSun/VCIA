import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.cluster import kmeans_plusplus
from threadpoolctl import threadpool_info, threadpool_limits

from audits import supplementary
from engine import (
    Authority,
    decision_config,
    initialize,
    readout,
    run_round,
)
from learner import _lloyd, load_features, predict, prepare
from score import digest, quality, read_json, write_json
from settings import cases, settings
from tu_data import read_dataset


def execute(pilot, case, cfg, directory):
    config = decision_config(pilot, case, cfg)
    directory.mkdir()
    authority = Authority(case.peers)
    state = initialize(pilot, case, cfg)
    predictions = {}
    header = {
        "case": asdict(case),
        "context": pilot.context,
        "train": len(pilot.train_ids),
        "audit": len(pilot.audit_ids),
        "evaluation": len(pilot.test_ids),
        "partition_attempts": pilot.partition_attempts,
        "evaluation_role": "inner" if case.study in ("timing", "pilot") else "held_out",
        "initial": state.fingerprint(),
        "config": asdict(config),
    }
    write_json(directory / "case.json", header)
    with (directory / "rounds.jsonl").open("x", encoding="utf-8") as log:
        if case.arm == "Pooled K-means":
            x = pilot.features[pilot.train_ids]
            start, _ = kmeans_plusplus(x, pilot.n_clusters, random_state=case.seed)
            centers = _lloyd(x, start, cfg.initial_epochs, 1.0)
            predictions[case.rounds] = predict(pilot, centers, pilot.test_ids)
        elif case.arm == "Stored-only":
            predictions[case.rounds] = readout(pilot, state, config)
        else:
            for t in range(1, case.rounds + 1):
                state, row, frame, choice = run_round(pilot, case, cfg, config, t, state, authority)
                row.update(supplementary(pilot, case, cfg, config, frame, choice, authority, row))
                log.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                if case.study == "trajectory" or t == case.rounds:
                    predictions[t] = readout(pilot, state, config)
    path = directory / "predictions.npz"
    np.savez_compressed(
        path,
        ids=pilot.test_ids,
        rounds=list(predictions),
        scores=np.stack(list(predictions.values())),
    )
    checks = {
        name: digest(directory / name) for name in ("predictions.npz", "case.json", "rounds.jsonl")
    }
    write_json(directory / "seal.json", checks)


def evaluate(directory, labels):
    for name, checksum in read_json(directory / "seal.json").items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Changed experiment output {directory / name}")
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        truth = labels[data["ids"]]
        outcome = [
            dict(t=int(t), **quality(scores, truth))
            for t, scores in zip(data["rounds"], data["scores"], strict=True)
        ]
    write_json(directory / "scores.json", outcome)
    return outcome


def run(study, plan, data, out, fetch, mmfd_dir, prior):
    from analysis import extension_keys, reduce_trajectory, summarize

    cfg = settings(study, plan["settings"])
    selected = None
    if study == "extension":
        if prior is None:
            raise ValueError("RANKING_RUN required")
        source = read_json(prior / "manifest.json")
        if source["study"] != "ranking" or source["plan"]["settings"] != plan["settings"]:
            raise ValueError("Extension requires the same settings as ranking")
        selected = extension_keys(read_json(prior / "trajectories.json"))
    jobs = list(cases(study, cfg, plan, selected))
    if study == "extension":
        prior_splits = {
            (r["case"]["dataset"], r["case"]["split"])
            for r in read_json(prior / "trajectories.json")
        }
        if any((job.dataset, job.split) in prior_splits for job in jobs):
            raise ValueError("Extension requires unused splits")
        if selected != {job.condition_key for job in jobs}:
            raise ValueError("Missing extension conditions")
    if data is None:
        raise ValueError("DATA_DIR required")
    out.mkdir(parents=True, exist_ok=False)
    results = []
    with threadpool_limits(limits=cfg.threads):
        manifest = {
            "study": study,
            "plan": plan,
            "host": platform.platform(),
            "python": sys.version,
            "backend": threadpool_info(),
            "sources": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
            "jobs": len(jobs),
        }
        write_json(out / "manifest.json", manifest)
        last_dataset = last_source = last_input = None
        for i, case in enumerate(jobs):
            source = (case.dataset, case.depth, case.bins)
            key = (source, case.feature, case.split, case.partition, case.peers, case.alpha)
            if case.dataset != last_dataset:
                dataset = read_dataset(data, case.dataset, fetch=fetch)
                last_dataset = case.dataset
            if source != last_source:
                raw = load_features(dataset, case, cfg, mmfd_dir)
                last_source = source
            if key != last_input:
                pilot = prepare(dataset, raw, case, cfg)
                last_input = key
            directory = out / str(i)
            execute(pilot, case, cfg, directory)
            scores = evaluate(directory, dataset.labels)
            with (directory / "rounds.jsonl").open(encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            results.append(reduce_trajectory(case, scores, rows))
    write_json(out / "trajectories.json", results)
    write_json(out / "summary.json", summarize(study, results))
    failures = sum(r["failures"] for r in results)
    if failures:
        raise RuntimeError(f"{failures} failed rounds recorded as Hold")
    return len(jobs)
