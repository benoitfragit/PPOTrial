#!/usr/bin/env python3
"""Compare the arms of the T6 exploration study, seed by seed.

Take-off: update of the first training record that is no longer at the first curriculum stage.
A run still there at the end of the budget counts as budget + 1. No verdict is given unless every
planned run is present. The other results are
descriptive and take no part in the decision.
"""
import argparse
import json
import math
import pathlib
import statistics
import sys

FIRST_STAGE = "approach-1"
REFERENCE = "base"
RISK = 0.05
MINIMUM_GAIN = 0.10
ARMS = ("base", "floor", "entropy")
SEEDS = tuple(range(2001, 2019))
CONFIRMATION_SEEDS = tuple(range(3001, 3021))
CONFIRMED = "floor"
LANDING_RATE = 0.92


def read_run(folder):
    """Return the facts of one run, or refuse a run that did not end as planned."""
    status = json.loads((folder / "status.json").read_text())
    if status["status"] not in (0, 3):
        raise ValueError(f"{folder.name}: ppokit-run ended with {status['status']}")
    records = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    updates = [record for record in records if record["event"] == "update"]
    evaluations = [record for record in records if record["event"] == "evaluation"]
    last = updates[-1]["update"]
    if status["status"] == 3 and last != status["updates"]:
        raise ValueError(f"{folder.name}: stops at update {last} of {status['updates']}")
    take_off = next((record["update"] for record in updates if record["stage"] != FIRST_STAGE), None)
    return {
        "arm": status["arm"], "seed": status["seed"], "budget": status["updates"], "updates": last,
        "environment_seed": records[0]["settings"]["environment_seed"],
        "take_off": take_off, "validated": last if status["status"] == 0 else None,
        "stage": updates[-1]["stage"],
        "lands": next((record["update"] for record in evaluations
                       if record["metrics"]["airborne_stopped.rate"] >= LANDING_RATE), None),
        "stopped": evaluations[-1]["metrics"]["stopped.rate"],
        "entropy_100": next((r["ppo"]["entropy"] for r in updates if r["update"] == 100), None),
    }


def signed_rank_p(differences):
    """Two-sided exact Wilcoxon signed-rank p-value; zeros are dropped, ties share their rank."""
    values = sorted((abs(value), value > 0) for value in differences if value != 0)
    if not values:
        return 1.0
    doubled = []  # Twice the average rank, so that shared ranks stay whole numbers.
    for magnitude, _ in values:
        same = [index + 1 for index, (other, _) in enumerate(values) if other == magnitude]
        doubled.append(same[0] + same[-1])
    observed = sum(rank for rank, (_, positive) in zip(doubled, values) if positive)
    counts = {0: 1}
    for rank in doubled:
        following = dict(counts)
        for total, ways in counts.items():
            following[total + rank] = following.get(total + rank, 0) + ways
        counts = following
    distance = abs(2 * observed - sum(doubled))
    extreme = sum(ways for total, ways in counts.items() if abs(2 * total - sum(doubled)) >= distance)
    return extreme / 2 ** len(doubled)


def holm(p_values):
    """Holm-adjusted p-values, by name."""
    adjusted, floor = {}, 0.0
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    for index, (name, value) in enumerate(ordered):
        floor = max(floor, min(1.0, value * (len(ordered) - index)))
        adjusted[name] = floor
    return adjusted


def main():
    """Print one line per run, then each arm against the reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=pathlib.Path)
    parser.add_argument("--confirmation", action="store_true", help=f"new seeds, {CONFIRMED} alone is decided")
    options = parser.parse_args()
    seeds = CONFIRMATION_SEEDS if options.confirmation else SEEDS
    runs = {}
    for status in sorted(options.results.rglob("status.json")):
        run = read_run(status.parent)
        if (run["arm"], run["seed"]) in runs:
            raise ValueError(f"{run['arm']}-{run['seed']} appears twice")
        runs[run["arm"], run["seed"]] = run
    if len({run["budget"] for run in runs.values()}) != 1:
        raise ValueError("the runs have different budgets")
    for seed in {seed for _, seed in runs}:
        if len({run["environment_seed"] for run in runs.values() if run["seed"] == seed}) != 1:
            raise ValueError(f"seed {seed}: the arms used different environment seeds")

    print("run            take-off  lands  validated  last stage             stopped  entropy@100")
    for (arm, seed), run in sorted(runs.items()):
        print(f"{arm + '-' + str(seed):<14} {run['take_off'] or '-':>8} {run['lands'] or '-':>6} {run['validated'] or '-':>10}  "
              f"{run['stage']:<22} {run['stopped']:>7.2f}  {run['entropy_100'] or math.nan:>8.2f}")

    missing = [f"{arm}-{seed}" for arm in ARMS for seed in seeds if (arm, seed) not in runs]
    if missing or len(runs) != len(ARMS) * len(seeds):
        print("\nNo decision: the campaign is not the planned one. Missing: " + (", ".join(missing) or "none"))
        return 1
    compare(runs, seeds, (CONFIRMED,) if options.confirmation else tuple(arm for arm in ARMS if arm != REFERENCE))
    return 0


def compare(runs, seeds, decided):
    """Print each arm of a complete campaign, then the decision on the `decided` ones against the reference."""
    delay = {key: run["take_off"] or run["budget"] + 1 for key, run in runs.items()}
    late = {arm: sum(runs[arm, seed]["take_off"] is None for seed in seeds) for arm in ARMS}
    for arm in ARMS:
        values = [delay[arm, seed] for seed in seeds]
        lands = [runs[arm, seed]["lands"] or runs[arm, seed]["budget"] + 1 for seed in seeds]
        validated = sum(runs[arm, seed]["validated"] is not None for seed in seeds)
        print(f"\n{arm}: median take-off {statistics.median(values):g}, no take-off {late[arm]}/{len(seeds)}, "
              f"median noise-free landing {statistics.median(lands):g}, validated {validated}/{len(seeds)}")
    others = [arm for arm in ARMS if arm != REFERENCE]
    differences = {arm: [delay[arm, seed] - delay[REFERENCE, seed] for seed in seeds] for arm in others}
    adjusted = holm({arm: signed_rank_p(differences[arm]) for arm in decided})
    reference = statistics.median(delay[REFERENCE, seed] for seed in seeds)
    for arm in others:
        sooner = sum(value < 0 for value in differences[arm])
        later = sum(value > 0 for value in differences[arm])
        gain = 1 - statistics.median(delay[arm, seed] for seed in seeds) / reference
        counts = f"{arm} vs {REFERENCE}: sooner {sooner}, later {later}, median gain {gain:.0%}"
        if arm not in decided:
            print(f"{counts} (descriptive)")
            continue
        keep = adjusted[arm] < RISK and gain >= MINIMUM_GAIN and late[arm] <= late[REFERENCE]
        verdict = "confirmed" if len(decided) == 1 else "to confirm on new seeds"
        print(f"{counts}, Holm p {adjusted[arm]:.4f} -> {verdict if keep else 'not retained'}")


if __name__ == "__main__":
    sys.exit(main())
