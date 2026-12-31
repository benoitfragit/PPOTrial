#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Prove that two installations of PPOTrial behave alike, bit for bit.

    compare_trees.py record TREE OUT --trace PROJECT_TRACE [--jobs N] [--only TEXT]
    compare_trees.py diff REFERENCE CANDIDATE

TREE is a new installation (`cmake --install build/release` with a --prefix of its own), where nothing was
trained nor changed. A version which had no installation is its checkout, with the DLLs in its projects and a
link `bin` to build/release/ppostudio/bin. Its red aircraft play the RLMission of the checkout, never the one
that a job trains: fresh_RLMission_* differ from those of an installation.
PROJECT_TRACE is built by `cmake --build build/release --target project_trace` (one program for
both trees; it loads each tree's own libraries).

`record` plays, trains, resumes and evaluates the seven projects of TREE and writes what each job
produced in OUT. Every job that can write works on its own copy of the projects: TREE is never
modified, and `record` checks it. `diff` compares two records: any difference makes it fail. Record
the reference twice first: it must be identical to itself.

Not covered: Windows, Debug, the drawing of the visualisers, the Studio, the CI scripts.
Not compared, because they change from one run to the next of the same program: dates,
durations, speeds and absolute paths (VOLATILE below).
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECTS = {
    "RLMission": "Airspace", "RLSNA": "Airspace", "BluePatrol": "BlueDefense",
    "T6": "FlightControl3D", "PC7": "FlightControl3D",
    "CloudbreakPilot": "Cloudbreak", "Cloudbreak": "Cloudbreak",
}
SEEDS = (101, 202, 303)
# Keys of the journals, reports and headers which name a moment, a duration, a speed or a folder.
# "timing" is the section of the training journal which holds only durations and speeds.
VOLATILE = {"created", "elapsed_s", "policy_file", "timing"}
# Exit code of a suite whose gates are missed: a result, not a failure.
GATES_MISSED = 3


def project_of(tree: Path, name: str) -> Path:
    return tree / "Examples" / PROJECTS[name] / "projects" / name


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable(value):
    """The JSON value without its volatile keys."""
    if isinstance(value, dict):
        return {key: stable(item) for key, item in value.items() if key not in VOLATILE}
    if isinstance(value, list):
        return [stable(item) for item in value]
    return value


def describe_file(path: Path):
    """What a file holds, without the volatile keys: readable for JSON, a digest otherwise."""
    data = path.read_bytes()
    if path.suffix == ".ppokit":
        header, payload = data.split(b"\n", 1)
        return {"header": stable(json.loads(header)), "payload": sha(payload)}
    if path.suffix == ".jsonl":
        return [stable(json.loads(line)) for line in data.decode().splitlines()]
    if path.suffix == ".json":
        return stable(json.loads(data))
    return sha(data)


def describe_folder(folder: Path) -> dict:
    """Every file, where the digest of a dated file is replaced by the digest of what it holds.

    A saved model carries its date, so its SHA-256, which manifests and states quote, differs
    between two identical runs.
    """
    # A former run is archived under the moment it was put away.
    paths = [path for path in sorted(folder.rglob("*")) if path.is_file()]
    files = {re.sub(r"^archive/run-[-\d]+", "archive/run", path.relative_to(folder).as_posix()): path for path in paths}
    if len(files) != len(paths):
        raise RuntimeError(f"{folder}: two archived runs: their files would hide each other")
    contents = [[name, describe_file(path)] for name, path in files.items()]
    # Models first, then the reports which quote them, then the files which quote the reports.
    # The name of a frozen opponent is a digest too. The digest of the settings file, which `diff`
    # treats apart, does not enter the digest of the report which quotes it.
    for _ in range(3):
        text = json.dumps(contents, sort_keys=True)
        for (_, description), path in zip(contents, files.values()):
            if path.suffix in (".ppokit", ".json"):
                described = json.loads(json.dumps(description))
                settings_digests(described)
                content = sha(json.dumps(described, sort_keys=True).encode())
                text = text.replace(sha(path.read_bytes()), "content:" + content)
        contents = json.loads(text)
    return dict(contents)


def checkpoints_of(project: Path) -> Path:
    manifest = json.loads((project / "project.json").read_text(encoding="utf-8"))
    return project / manifest["checkpoints"].get("root", "checkpoints")


class Recorder:
    def __init__(self, tree: Path, out: Path, trace: Path, workers: int):
        self.tree, self.out, self.trace, self.workers = tree, out, trace, workers
        self.run_program = tree / "bin/ppokit-run"

    # --- Traces, on a copy too: self-play keeps its frozen opponent in the project --------

    def trace_job(self, name: str, mode: str):
        target = self.out / f"trace_{mode}_{name}.txt"
        with tempfile.TemporaryDirectory(prefix="ppo_regression_") as temporary:
            result = subprocess.run([self.trace, self.copy(Path(temporary), name), target, mode],
                                    capture_output=True, text=True, cwd=self.out)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])

    # --- ppokit-run on a copy ------------------------------------------------------------

    def copy(self, folder: Path, name: str) -> Path:
        """The projects and what they read beside them, where a copy may be written."""
        shutil.copytree(self.tree / "Examples", folder / "Examples", ignore=shutil.ignore_patterns("*.cpp", "*.hpp"))
        # The BluePatrol of an older tree has no curriculum.json: it reads this file.
        if (self.tree / "tools/ci/adaptive_curriculum/gates.json").is_file():
            shutil.copytree(self.tree / "tools/ci/adaptive_curriculum", folder / "tools/ci/adaptive_curriculum")
        return project_of(folder, name)

    def set_seed(self, project: Path, seed):
        """The learner's seed, and no seed drawn from the machine for the flight projects."""
        if seed is not None:
            path = project / "training.json"
            training = json.loads(path.read_text(encoding="utf-8"))
            training["ppo"]["seed"] = seed
            path.write_text(json.dumps(training, indent=2), encoding="utf-8")
        settings = json.loads((project / "project.json").read_text(encoding="utf-8")).get("settings")
        if settings and project.name in ("T6", "PC7"):
            path = project / settings
            scenario = json.loads(path.read_text(encoding="utf-8"))
            scenario["training"]["randomizeEnvironmentSeed"] = False
            path.write_text(json.dumps(scenario, indent=2), encoding="utf-8")

    def run_job(self, job: str, name: str, steps: list, seed=None, before=None):
        """Run each ppokit-run command in turn on one copy; record its files after each one."""
        record = []
        with tempfile.TemporaryDirectory(prefix="ppo_regression_") as temporary:
            project = self.copy(Path(temporary), name)
            self.set_seed(project, seed)
            if before:
                before(project)
            for step in steps:
                # A project folder relative to the current one, as a person types it.
                result = subprocess.run([self.run_program, step[0], "--project", project.relative_to(temporary), *step[1:]],
                                        capture_output=True, text=True, cwd=temporary)
                record.append({"command": step, "exit": result.returncode,
                               "episodes": [line for line in result.stdout.splitlines() if "return" in line],
                               "files": describe_folder(checkpoints_of(project))})
                if result.returncode:
                    record[-1]["error"] = (result.stdout + result.stderr)[-1500:].replace(temporary, "<copy>")
        (self.out / f"{job}.json").write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")

    def jobs(self) -> dict:
        jobs = {}
        # The last update always plays the suites of the project: --no-... has no switch for it.
        each = ["--save-every", "1", "--history-every", "1", "--history-keep", "50"]
        for name in PROJECTS:
            for mode in ("models", "curriculum"):
                jobs[f"trace_{mode}_{name}"] = lambda n=name, m=mode: self.trace_job(n, m)
            for seed in SEEDS:
                jobs[f"fresh_{name}_{seed}_continuous"] = lambda n=name, s=seed: self.run_job(
                    f"fresh_{n}_{s}_continuous", n, [["train", "--threads", "1", "--fresh", "--updates", "5", *each]], s)
                jobs[f"fresh_{name}_{seed}_reloaded"] = lambda n=name, s=seed: self.run_job(
                    f"fresh_{n}_{s}_reloaded", n, [["train", "--threads", "1", "--fresh", "--updates", "3", *each],
                                                   ["train", "--threads", "1", "--resume", "--updates", "2", *each]], s)
            jobs[f"fresh_{name}_threads"] = lambda n=name: self.run_job(
                f"fresh_{n}_threads", n, [["train", "--threads", "4", "--fresh", "--updates", "3", *each]], SEEDS[0])
            jobs[f"best_eval_{name}"] = lambda n=name: self.run_job(f"best_eval_{n}", n, [
                # The pilot's task declares no world to record.
                ["eval", "--best", *([] if n == "CloudbreakPilot" else ["--replay"]), "--suite", self.suite_of(n)], ["play", "--best", "--episodes", "2"]])
            if name == "PC7":
                continue  # No versioned training checkpoint: nothing to resume, by design.
            extra = {"CloudbreakPilot": ["--no-curriculum"], "Cloudbreak": ["--curriculum-stage", "3v3-consolidation"],
                     "BluePatrol": ["--curriculum-stage", "4v4"]}.get(name, [])
            resume = ["train", "--threads", "1", "--resume", "--updates", "2", *each]
            jobs[f"resume_latest_{name}"] = lambda n=name, x=extra: self.run_job(f"resume_latest_{n}", n, [resume + x])
            jobs[f"resume_plain_{name}"] = lambda n=name: self.run_job(f"resume_plain_{n}", n, [resume])
            if (checkpoints_of(project_of(self.tree, name)) / "best/training.ppokit").is_file():
                jobs[f"resume_best_{name}"] = lambda n=name, x=extra: self.run_job(
                    f"resume_best_{n}", n, [resume + x], before=self.start_from_best)
        jobs["selfplay_Cloudbreak"] = lambda: self.run_job("selfplay_Cloudbreak", "Cloudbreak", [
            ["train", "--threads", "1", "--resume", "--updates", "2", *each, "--curriculum-stage", "sp-3v3"]])
        return jobs

    def suite_of(self, name: str) -> str:
        return "campaign" if PROJECTS[name] == "Airspace" else "validation"

    @staticmethod
    def start_from_best(project: Path):
        checkpoints = checkpoints_of(project)
        for name in ("policy.ppokit", "training.ppokit"):
            shutil.copyfile(checkpoints / "best" / name, checkpoints / "latest" / name)

    def record(self, only: str) -> bool:
        self.out.mkdir(parents=True, exist_ok=True)
        before = self.sources()
        failed = []

        def attempt(item):
            job, action = item
            for former in self.out.glob(f"{job}.*"):
                former.unlink()
            try:
                action()
                print("done", job, flush=True)
            except Exception as error:  # Reported below, with every other failure.
                failed.append(f"{job}: {error}")
                (self.out / f"{job}.failed").write_text(str(error), encoding="utf-8")  # `diff` refuses it.
        selected = [item for item in self.jobs().items() if only in item[0]]
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(attempt, selected))
        if self.sources() != before:
            failed.append("the projects of the tree changed")
        for line in failed:
            print("FAILED", line)
        print(f"{len(selected) - len(failed)} of {len(selected)} jobs recorded in {self.out}")
        return not failed

    def sources(self) -> dict:
        """Digest of every file of the projects: a record must leave the tree as it found it."""
        return {path: sha(path.read_bytes()) for path in (self.tree / "Examples").rglob("*") if path.is_file()}


def first_difference(left, right, place=""):
    """Path and values of the first difference between two JSON values, or None."""
    if type(left) is not type(right):
        return place, left, right
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{place}/{key}", left.get(key, "<absent>"), right.get(key, "<absent>")
            found = first_difference(left[key], right[key], f"{place}/{key}")
            if found:
                return found
        return None
    if isinstance(left, list):
        for index, (one, two) in enumerate(zip(left, right)):
            found = first_difference(one, two, f"{place}[{index}]")
            if found:
                return found
        return None if len(left) == len(right) else (f"{place} length", len(left), len(right))
    # NaN is written as such by the runner: two of them are the same number here.
    return None if left == right or (left != left and right != right) else (place, left, right)


def diff_trace(reference: Path, candidate: Path):
    left, right = reference.read_text().splitlines(), candidate.read_text().splitlines()
    for number, (one, two) in enumerate(zip(left, right), 1):
        if one != two:
            fields = [a.split("=")[0] for a, b in zip(one.split(), two.split()) if a != b]
            return f"line {number}, first in {fields[0] if fields else 'its length'}\n    {one}\n    {two}"
    return None if len(left) == len(right) else f"{len(left)} lines against {len(right)}"


def count_updates(record: list) -> int:
    return sum(int(step["command"][step["command"].index("--updates") + 1])
               for step in record if "--updates" in step["command"] and step["exit"] == 0)


def settings_digests(value) -> list:
    """Takes out the digests of the settings file which the evaluation reports quote.

    They change with its text (a moved path, a removed key), whatever it does: `diff` names the
    records concerned, for the text to be compared by a person.
    """
    if isinstance(value, dict):
        own = [value.pop("scenario_sha256")] if "scenario_sha256" in value else []
        return own + [digest for key in sorted(value) for digest in settings_digests(value[key])]
    return [digest for item in value for digest in settings_digests(item)] if isinstance(value, list) else []


def refusals(name: str, record: list) -> list:
    """The commands ppokit-run refused, on both sides: shown, since equal errors prove nothing.

    Only the plain resumes may be refused: without an option, a finished or truncated curriculum
    does not resume, and its message must stay the same.
    """
    refused = [step for step in record if step["exit"] not in (0, GATES_MISSED)]
    for step in refused:
        print("REFUSED ON BOTH SIDES", name, step["command"][0], step["error"].strip().splitlines()[0][:200])
    return [] if name.startswith("resume_plain_") else refused


def diff(reference: Path, candidate: Path) -> bool:
    names = sorted({path.name for folder in (reference, candidate) for path in folder.glob("*") if path.is_file()})
    differences, decisions, updates, settings = 0, 0, 0, []
    for name in names:
        left, right = reference / name, candidate / name
        if not left.is_file() or not right.is_file():
            found = "recorded on one side only"
        elif name.endswith(".failed"):
            found = "failed on both sides: nothing was compared"
        elif name.endswith(".txt"):
            found = diff_trace(left, right)
            decisions += sum(" end=running" in line or "end=terminated" in line or "end=truncated" in line
                             for line in left.read_text().splitlines())
        else:
            one, two = (stable(json.loads(path.read_text(encoding="utf-8"))) for path in (left, right))
            if settings_digests(one) != settings_digests(two):
                settings.append(name)
            found = first_difference(one, two)
            updates += count_updates(one)
            if not found and refusals(name, one):
                found = "an error on both sides: nothing was compared"
            if found:
                found = "{}\n    {}\n    {}".format(*(str(item)[:300] for item in found))
        if found:
            differences += 1
            print("DIFFERENT", name, found)
    if settings:
        print("The text of the settings file differs (scenario_sha256 of the evaluation report):", ", ".join(settings))
    print(f"{len(names)} records, {decisions} decisions, {updates} updates compared: {differences} different")
    return differences == 0 and bool(names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record")
    record.add_argument("tree", type=Path)
    record.add_argument("out", type=Path)
    record.add_argument("--trace", type=Path, required=True, help="the project_trace program")
    record.add_argument("--jobs", type=int, default=4)
    record.add_argument("--only", default="", help="only the jobs whose name holds this text")
    compare = commands.add_parser("diff")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    options = parser.parse_args()
    if options.command == "diff":
        return 0 if diff(options.reference, options.candidate) else 1
    recorder = Recorder(options.tree.resolve(), options.out.resolve(), options.trace.resolve(), options.jobs)
    return 0 if recorder.record(options.only) else 1


if __name__ == "__main__":
    sys.exit(main())
