# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""How a BluePatrol training on GitHub replays the stages it has already passed.

legacy, the default, replays one of them every `rehearsal_every_blocks` blocks. The other profiles give each
stage its share of the blocks. Teams of 3 and 4 always use balanced_v1.
"""
from __future__ import annotations

PROFILES = ("legacy", "balanced_v1", "patrol_focus_v1", "combat_focus_v1")


def effective_profile(requested: str, max_team_size: int) -> str:
    """Return the profile that the run uses: legacy means balanced_v1 for teams of 3 and 4."""
    if requested not in PROFILES or max_team_size not in (2, 3, 4):
        raise ValueError("Invalid curriculum rehearsal profile or team size")
    if max_team_size >= 3:
        if requested == "legacy":
            return "balanced_v1"
        if requested != "balanced_v1":
            raise ValueError("3vX/4vX require balanced_v1 rehearsal")
    return requested


# Blocks of each stage up to 2v2, whose cycle has 20 blocks.
WEIGHTS = {
    "balanced_v1": {
        "1v0": 3, "2v0": 4, "1v1": 2, "2v1": 3, "2v2": 8,
    },
    "patrol_focus_v1": {
        "1v0": 5, "2v0": 6, "1v1": 2, "2v1": 2, "2v2": 5,
    },
    "combat_focus_v1": {
        "1v0": 2, "2v0": 3, "1v1": 3, "2v1": 4, "2v2": 8,
    },
}


def rehearsal_weights(stages: list[dict], profile: str) -> dict[str, int]:
    """Return the blocks of each stage in one cycle of the last one, which replays all the others."""
    current = stages[-1]
    if current["payload"]["blue"] <= 2:
        return {stage["name"]: WEIGHTS[profile][stage["name"]] for stage in stages}
    weights = {}
    for stage in stages[:-1]:
        blue, red = stage["payload"]["blue"], stage["payload"]["red"]
        # One more block for the patrol and the even fight of each team size; one more for the current size and
        # the one below.
        weights[stage["name"]] = 1 + (red in (0, blue)) + (blue >= current["payload"]["blue"] - 1)
    weights[current["name"]] = sum(weights.values()) + 1  # More than half of the cycle.
    return weights
