from collections import defaultdict
from dataclasses import asdict
from statistics import mean, median, stdev

from settings import SWEEPS, Case


def average(values):
    values = list(values)
    return float(mean(values)) if values else None


def groups(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def reduce_trajectory(case, scores, rows):
    snapshots = []
    for r in rows:
        if "alternatives" in r:
            for arm, alt in r["alternatives"].items():
                outcome = {}
                for name, entry in (("main", r), ("other", alt)):
                    outcome[name] = {
                        k: entry[k] for k in ("mask", "admitted", "above", "replacements")
                    }
                snapshots.append(dict(comparator=arm, t=r["t"], **outcome))
    return dict(
        case=asdict(case),
        scores=scores,
        scheduled=len(rows),
        nominees=sum(r["mask"] is not None for r in rows),
        above=sum(r["above"] is True for r in rows),
        admissions=sum(r["admitted"] for r in rows),
        above_admitted=sum(r["admitted"] and r["above"] is True for r in rows),
        failures=sum(r["reason"] == "failure" for r in rows),
        **{
            k: sum(r.get(k, 0) for r in rows)
            for k in (
                "audit_draws",
                "evaluations",
                "misses",
                "seconds",
                "replacements",
                "detectable",
                "claim_only",
                "operator_only",
                "joint",
            )
        },
        ages=[v for r in rows for v in r["ages"]],
        states=[r["state"] for r in rows],
        masks=[r["mask"] for r in rows],
        snapshots=snapshots,
        budgets=[r["budgets"] for r in rows if "budgets" in r],
    )


def totals(rows):
    output = {
        key: sum(r[key] for r in rows)
        for key in (
            "scheduled",
            "nominees",
            "above",
            "admissions",
            "above_admitted",
            "failures",
            "audit_draws",
            "evaluations",
            "misses",
            "seconds",
            "replacements",
            "detectable",
            "operator_only",
            "claim_only",
            "joint",
        )
    }
    output["trajectories"] = len(rows)
    output["audit_millions"] = output["audit_draws"] / 1e6
    for metric in ("acc", "nmi", "ari", "macro_f1"):
        output[metric] = average(r["scores"][-1][metric] for r in rows)
    ages = [age for r in rows for age in r["ages"]]
    output["median_age"] = median(ages) if ages else None
    for k in ("replacements", "detectable"):
        output[k + "_per_admission"] = (
            output[k] / output["admissions"] if output["admissions"] else None
        )
    return output


def paired(rows):
    result = []
    for batch in groups(
        rows, lambda r: tuple((k, v) for k, v in r["case"].items() if k != "arm")
    ).values():
        arms = {r["case"]["arm"]: r for r in batch}
        if "VCIA" not in arms:
            continue
        main = arms.pop("VCIA")
        for arm, other in arms.items():
            a, b = main["scores"][-1], other["scores"][-1]
            result.append(
                dict(
                    case=main["case"],
                    comparator=arm,
                    **{k: 100 * (a[k] - b[k]) for k in ("acc", "nmi", "ari", "macro_f1")},
                    paired_rounds=min(len(main["masks"]), len(other["masks"])),
                    unequal_nominees=sum(x != y for x, y in zip(main["masks"], other["masks"])),
                    same_states=main["states"] == other["states"],
                    same_misses=main["misses"] == other["misses"],
                    similar_nmi=a["nmi"] == b["nmi"],
                    replacements=main["replacements"] - other["replacements"],
                )
            )
    return result


def extension_keys(rows):
    if any(r["failures"] for r in rows):
        raise ValueError("Failed parent rounds cannot define additional splits")
    choices = [p for p in paired(rows) if p["comparator"] == "J-Rank-Feasible"]
    selected = set()
    for key, batch in groups(choices, lambda p: Case(**p["case"]).condition_key).items():
        splits = groups(batch, lambda p: p["case"]["split"])
        for metric in ("nmi", "ari"):
            signs = [average(p[metric] for p in group) for group in splits.values()]
            if min(signs) < 0 < max(signs):
                selected.add(key)
    return selected


def replay_stats(rows):
    summary = []
    for arm, batch in groups(
        [s for r in rows for s in r["snapshots"]], lambda s: s["comparator"]
    ).items():
        both = [s for s in batch if all(s[k]["mask"] is not None for k in ("main", "other"))]
        passed = [s for s in both if s["main"]["admitted"] and s["other"]["admitted"]]
        row = {
            "comparator": arm,
            "snapshots": len(batch),
            "both_nominated": len(both),
            "both_passed": len(passed),
            "skipped_feasible": sum(
                s["main"]["mask"] is None and s["other"]["above"] is False for s in batch
            ),
        }
        for k in ("main", "other"):
            row[k] = {
                "above_when_both": sum(s[k]["above"] is True for s in both),
                "above": sum(s[k]["above"] is True for s in batch),
                "feasible": sum(s[k]["above"] is False for s in batch),
                "feasible_held": sum(
                    s[k]["above"] is False and not s[k]["admitted"] for s in batch
                ),
                "above_held": sum(s[k]["above"] is True and not s[k]["admitted"] for s in batch),
                "passes": sum(s[k]["admitted"] for s in batch),
                "prospective": sum(s[k]["replacements"] for s in batch),
                "joint_replacements": sum(s[k]["replacements"] for s in passed),
            }
        summary.append(row)
    return summary


def budget_stats(rows):
    output = []
    entries = [
        (x["census"]["accepted"], s) for r in rows for x in r["budgets"] for s in x["samples"]
    ]
    for m, items in groups(entries, lambda pair: pair[1]["budget"]).items():
        output.append(
            {
                "budget": m,
                "nominees": len(items),
                "feasible": sum(a for a, b in items),
                "admitted_feasible": sum(a and b["accepted"] for a, b in items),
                "false_admissions": sum(not a and b["accepted"] for a, b in items),
                "median_graphs": median(b["graphs"] for a, b in items),
                "median_ms": median(b["paired_ms"] for a, b in items),
            }
        )
    return output


def timing_stats(rows):
    table = []
    for key, batch in groups(rows, lambda r: r["case"]["dataset"]).items():
        by_arm = groups(batch, lambda r: r["case"]["arm"])
        a, b = totals(by_arm["VCIA"]), totals(by_arm["Unscreened"])
        table.append(
            dict(
                dataset=key,
                VCIA_ms=a["seconds"] * 1000,
                unscreened_ms=b["seconds"] * 1000,
                **{
                    k + "_saved_pct": 100 * (1 - a[k] / b[k]) if b[k] else None
                    for k in ("seconds", "evaluations")
                },
            )
        )
    return table


def trajectory_stats(rows):
    output = []
    for batch in groups(
        rows, lambda r: Case(**r["case"]).condition_key + (r["case"]["arm"],)
    ).values():
        config = {
            k: v for k, v in batch[0]["case"].items() if k not in ("seed", "partition", "split")
        }
        for measurements in zip(*(r["scores"] for r in batch), strict=True):
            summary = {"case": config, "round": measurements[0]["t"], "count": len(measurements)}
            for metric in ("acc", "nmi", "ari", "macro_f1"):
                values = [m[metric] for m in measurements]
                summary[metric] = mean(values)
                summary[metric + "_sd"] = stdev(values) if len(values) > 1 else None
            output.append(summary)
    return output


def figure_key(row, skip):
    return tuple((k, v) for k, v in row["case"].items() if k not in skip)


def sensitivity(rows):
    deltas = defaultdict(list)
    defaults = [r for r in rows if not r["case"]["factor"]]
    for r in defaults:
        for k in SWEEPS:
            deltas[r["case"]["dataset"], k, r["case"][k]].append(0.0)
    for r in rows:
        c = r["case"]
        k = c["factor"]
        if not k:
            continue
        keys = {k, "factor"}
        matches = [d for d in defaults if figure_key(d, keys) == figure_key(r, keys)]
        if len(matches) != 1:
            raise ValueError("Sensitivity requires a unique paired baseline")
        diff = r["scores"][-1]["acc"] - matches[0]["scores"][-1]["acc"]
        deltas[c["dataset"], k, c[k]].append(100 * diff)
    return [
        {"dataset": k[0], "factor": k[1], "value": k[2], "n": len(v), "delta_pp": average(v)}
        for k, v in deltas.items()
    ]


def summarize(study, rows):
    output = {"totals": totals(rows), "by_arm": [], "by_condition": [], "pairs": paired(rows)}
    for key, batch in groups(rows, lambda r: r["case"]["arm"]).items():
        output["by_arm"].append(dict(arm=key, **totals(batch)))
    facets = (
        "dataset",
        "arm",
        "feature",
        "peers",
        "q",
        "topology",
        "audit_size",
        "alpha",
        "gamma",
        "epochs",
        "budget",
    )
    for key, batch in groups(rows, lambda r: tuple(r["case"][k] for k in facets)).items():
        output["by_condition"].append({**dict(zip(facets, key)), **totals(batch)})
    if study == "ranking":
        output["extension_conditions"] = (
            sorted(extension_keys(rows), key=repr) if not output["totals"]["failures"] else None
        )
    if study in ("replay", "composition"):
        output["replay"] = replay_stats(rows)
    if study == "nci1":
        output["budget"] = budget_stats(rows)
    if study in ("pilot", "timing"):
        output["timing"] = timing_stats(rows)
    if study == "trajectory":
        output["trajectories"] = trajectory_stats(rows)
    if study == "sensitivity":
        output["sensitivity"] = sensitivity(rows)
    return output
