#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Write the curriculum of one BluePatrol training on GitHub: the project's own, with the options of the run.

`ppokit-run train --curriculum <file>` executes it: nothing here trains, evaluates or promotes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import rehearsal_profiles

CURRICULUM = Path(__file__).resolve().parents[3] / "Examples/BlueDefense/projects/BluePatrol/curriculum.json"


def build_plan(max_team_size: int, profile: str, threshold_percent: float | None, hostile_zones: bool,
               objective_layout: str) -> dict:
    """Return the project's curriculum up to `max_team_size` Blues, with the options of the run."""
    effective = rehearsal_profiles.effective_profile(profile, max_team_size)
    plan = json.loads(CURRICULUM.read_text(encoding="utf-8"))
    plan["id"] = f"{plan['id']}-{max_team_size}-{effective}"
    plan["stages"] = [stage for stage in plan["stages"] if stage["payload"]["blue"] <= max_team_size]
    for index, stage in enumerate(plan["stages"]):
        stage["payload"].update(hostileZones=hostile_zones, objectiveLayout=objective_layout)
        if threshold_percent is not None:
            stage["promotion"]["threshold"] = threshold_percent / 100.0
        if effective != "legacy":
            stage["rehearsal_weights"] = rehearsal_profiles.rehearsal_weights(plan["stages"][:index + 1], effective)
    if effective != "legacy":
        del plan["rehearsal_every_blocks"]  # The weights of each stage replace this period.
    return plan


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-team-size", type=int, choices=(2, 3, 4), required=True)
    parser.add_argument("--profile", choices=rehearsal_profiles.PROFILES, default="legacy")
    parser.add_argument("--threshold-percent", type=float)
    parser.add_argument("--hostile-zones", action="store_true")
    parser.add_argument("--objective-layout", choices=("fixed", "randomized"), default="fixed")
    args = parser.parse_args()
    if args.threshold_percent is not None and not 0 <= args.threshold_percent <= 100:
        parser.error("--threshold-percent must be in [0,100]")
    plan = build_plan(args.max_team_size, args.profile, args.threshold_percent, args.hostile_zones,
                      args.objective_layout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
