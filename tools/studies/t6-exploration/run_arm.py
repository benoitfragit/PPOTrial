#!/usr/bin/env python3
"""Train one arm of the T6 exploration study on a copy of the project.

One arm changes one setting of training.json. The seed changes only the environment
(scenario.json, training.seed): the network initialisation and the action noise keep the
repository's seed, as in a normal T6 training.
"""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys

ARMS = {
    "base": {},
    "floor": {"minimum_log_std": -2.0},
    "entropy": {"entropy_coefficient": 0.01},
}
# ppokit-run: 0 = the validation suite passed, 3 = the budget ended first.
EXPECTED_STATUS = (0, 3)


def edit(path, change):
    """Rewrite one JSON file after applying change(document)."""
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document, indent=2) + "\n")


def main():
    """Prepare the copy, train it and keep the journal, the log and the settings used."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=pathlib.Path)
    parser.add_argument("--project", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--updates", required=True, type=int)
    options = parser.parse_args()

    name = f"{options.arm}-{options.seed}"
    work = options.out / "work" / name
    results = options.out / "results" / name
    results.mkdir(parents=True)
    shutil.copytree(options.project, work, ignore=shutil.ignore_patterns("checkpoints"))
    edit(work / "training.json", lambda document: document["ppo"].update(ARMS[options.arm]))
    edit(work / "scenario.json", lambda document: document["training"].update(
        {"seed": options.seed, "randomizeEnvironmentSeed": False}))

    with open(results / "training.log", "w") as log:
        status = subprocess.run(
            [options.runner, "train", "--project", work, "--updates", str(options.updates),
             "--until-passed", "validation", "--evaluate-every", "10", "--threads", "1"],
            stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    for path in (work / "training.json", work / "scenario.json", work / "checkpoints" / "metrics.jsonl"):
        if path.exists():
            shutil.copy(path, results)
    (results / "status.json").write_text(json.dumps(
        {"arm": options.arm, "seed": options.seed, "updates": options.updates, "status": status}) + "\n")
    print(f"{name}: exit {status}")
    return 0 if status in EXPECTED_STATUS else 1


if __name__ == "__main__":
    sys.exit(main())
