#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""The canonical gate schedule of the BlueDefense MAPPO curriculum (gates.json).

validate_gates checks the schedule; select_curriculum takes the prefix a team size trains.
common_plan.py turns that selection into the curriculum ppokit-run executes: nothing here
runs a training, chooses an action or promotes a model.
"""
from __future__ import annotations

import re
from pathlib import Path

GATES_FILE = Path("tools/ci/adaptive_curriculum/gates.json")
STAGE_NAMES = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def validate_gates(document: dict) -> list[dict]:
    version = document.get("formatVersion")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unexpected adaptive gate schema")
    if version == 2 and (
            document.get("contractId") != "triangular-v1"
            or document.get("maxTeamSize") != 4):
        raise ValueError("Unknown triangular curriculum contract")
    period = document.get("rehearsalEveryBlocks")
    if type(period) is not int or not 2 <= period <= 100:
        raise ValueError("rehearsalEveryBlocks must be in [2,100]")
    stages = document.get("gates")
    if not isinstance(stages, list) or not stages:
        raise ValueError("Missing gate sequence")
    names: set[str] = set()
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) != {
            "id", "blue", "red", "hostileZones",
            "thresholdPercent", "maxSeconds", "autoAdvance"
        }:
            raise ValueError("Invalid gate fields")
        name = stage["id"]
        if (not isinstance(name, str)
                or not STAGE_NAMES.fullmatch(name) or name in names):
            raise ValueError("Invalid or repeated gate name")
        names.add(name)
        if (type(stage["blue"]) is not int or not 1 <= stage["blue"] <= 9
                or type(stage["red"]) is not int or not 0 <= stage["red"] <= 10
                or type(stage["hostileZones"]) is not bool
                or type(stage["thresholdPercent"]) not in (int, float)
                or not 0 < stage["thresholdPercent"] <= 100
                or type(stage["maxSeconds"]) is not int
                or not 1 <= stage["maxSeconds"] <= 18000
                or type(stage["autoAdvance"]) is not bool):
            raise ValueError("Invalid gate dimensions")
    if (stages[0]["blue"], stages[0]["red"]) != (1, 0):
        raise ValueError("First gate must be 1v0")
    if version == 2:
        expected = ["1v0", "2v0", "1v1", "2v1", "2v2"]
        for blue in (3, 4):
            expected.extend(f"{blue}v{red}" for red in range(blue + 1))
        if ([stage["id"] for stage in stages] != expected
                or any(stage["red"] > stage["blue"]
                       or stage["id"] != f"{stage['blue']}v{stage['red']}"
                       for stage in stages)):
            raise ValueError("Invalid triangular gate sequence or dimensions")
        return stages
    final = (stages[-1]["blue"], stages[-1]["red"])
    if final == (2, 2):
        # Enforce the reduced live curriculum while keeping historical 4v4
        # contracts readable for provenance-verified checkpoint bootstraps.
        if any(stage["blue"] > 2 or stage["red"] > 2
               or (stage["blue"], stage["red"]) == (1, 2)
               for stage in stages):
            raise ValueError("Reduced curriculum allows at most 2v2, excluding 1v2")
    elif final != (4, 4):
        raise ValueError("Final gate must be 2v2 or historical 4v4")
    return stages


def select_curriculum(document: dict, max_team_size: int) -> list[dict]:
    """Select the 2v2, 3v3 or 4v4 prefix from the single canonical schedule.

    Historical formatVersion=1 inputs remain readable as provenance during
    imports; they never create a second contract or training file.
    """
    if type(max_team_size) is not int or max_team_size not in (2, 3, 4):
        raise ValueError("max_team_size must be 2, 3 or 4")
    stages = validate_gates(document)
    if document["formatVersion"] == 1:
        if max_team_size != 2:
            raise ValueError("Historical gate configuration has no 3v3/4v4 selection")
        return stages
    counts = {2: 5, 3: 9, 4: 14}
    return stages[:counts[max_team_size]]
