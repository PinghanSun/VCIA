from time import perf_counter

from admission import exact, verify
from engine import PredictionCache, design_batch, draw_ids, run_round
from learner import rng


def timed_audits(pilot, case, cfg, config, frame, choice):
    t = frame.t
    _, design, _ = design_batch(pilot, case, cfg, t, case.arm)
    budgets = [None, *cfg.audit_budgets]
    measurements = {}
    for j in rng(case.seed, t, 70).permutation(len(budgets)):
        m = budgets[j]
        cache = PredictionCache(pilot)
        frame.evaluate(cache, design)
        before = cache.evaluated
        start = perf_counter()
        if m is None:
            ids = pilot.audit_ids
            result = exact(*frame.evaluate(cache, ids), choice, config)
            accepted = result.within_tolerance
        else:
            _, ids, inverse = draw_ids(pilot, case.seed, t, 2, m)
            result = verify(*frame.evaluate(cache, ids), choice, inverse, config)
            accepted = result.accepted
        elapsed = perf_counter() - start
        measurements[m] = {
            "budget": m,
            "graphs": len(ids),
            "misses": cache.evaluated - before,
            "seconds": elapsed,
            "accepted": accepted,
        }
    reference = measurements.pop(None)
    return {
        "t": t,
        "census": reference,
        "samples": [
            {**r, "paired_ms": 1000 * (r["seconds"] - reference["seconds"])}
            for r in measurements.values()
        ],
    }


def supplementary(pilot, case, cfg, config, frame, choice, authority, row):
    if frame is None:
        return {}
    extra = {}
    replay = case.study == "replay" and frame.t in cfg.replay_rounds
    if replay or case.study == "composition":
        comparators = (
            ("J-Rank-Feasible", "Drop count", "Drop age", "Drop both")
            if replay
            else ("No-Composition",)
        )
        comparisons = {}
        for arm in comparators:
            _, log, _, _ = run_round(
                pilot, case, cfg, config, frame.t, frame.old, authority, snapshot=frame, compare=arm
            )
            if log.get("error"):
                raise RuntimeError(log["error"])
            if log.get("design_hash") != row.get("design_hash"):
                raise ValueError("Different replay designs")
            if log["audit_draws"] and row["audit_draws"] and log["audit_hash"] != row["audit_hash"]:
                raise ValueError("Different replay audits")
            comparisons[arm] = log
        extra["alternatives"] = comparisons
        if row.get("candidates"):
            full = frame.evaluate(PredictionCache(pilot), pilot.audit_ids)
            for candidate in row["candidates"]:
                audited = exact(*full, candidate["selected"], config)
                candidate.update(
                    census_G=audited.ell,
                    census_X=audited.phi,
                    within_tolerance=audited.within_tolerance,
                )
    if choice is not None and case.study == "nci1":
        extra["budgets"] = timed_audits(pilot, case, cfg, config, frame, choice)
    return extra
