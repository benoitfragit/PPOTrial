# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""How often each profile replays the earlier stages, and the profiles that the workflows offer."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import common_plan
import rehearsal_profiles as profiles


STAGES = json.loads(common_plan.CURRICULUM.read_text(encoding="utf-8"))["stages"]


class RehearsalProfileTests(unittest.TestCase):
    def test_legacy_is_automatically_balanced_for_three_and_four(self):
        for size in (3, 4):
            self.assertEqual(profiles.effective_profile("legacy", size),
                             "balanced_v1")
            self.assertEqual(profiles.effective_profile("balanced_v1", size),
                             "balanced_v1")
            with self.assertRaisesRegex(ValueError, "require balanced_v1"):
                profiles.effective_profile("combat_focus_v1", size)
        self.assertEqual(profiles.effective_profile("legacy", 2), "legacy")
        self.assertEqual(profiles.effective_profile("patrol_focus_v1", 2),
                         "patrol_focus_v1")
        with self.assertRaises(ValueError):
            profiles.effective_profile("balanced_v1", 5)

    def test_every_profile_shares_twenty_blocks_at_2v2(self):
        for name, weights in profiles.WEIGHTS.items():
            with self.subTest(profile=name):
                self.assertEqual(profiles.rehearsal_weights(STAGES[:5], name), weights)
                self.assertEqual(sum(weights.values()), 20)

    def test_a_stage_replays_all_the_earlier_ones(self):
        for name in profiles.WEIGHTS:
            for count in range(1, 15 if name == "balanced_v1" else 6):
                with self.subTest(profile=name, stage=STAGES[count - 1]["name"]):
                    weights = profiles.rehearsal_weights(STAGES[:count], name)
                    self.assertEqual(list(weights), [stage["name"] for stage in STAGES[:count]])
                    self.assertGreater(min(weights.values()), 0)

    def test_a_stage_of_three_or_four_blues_has_the_majority_of_the_blocks(self):
        for count in range(6, 15):
            with self.subTest(stage=STAGES[count - 1]["name"]):
                weights = profiles.rehearsal_weights(STAGES[:count], "balanced_v1")
                self.assertGreater(weights[STAGES[count - 1]["name"]], sum(weights.values()) / 2)
        self.assertEqual(weights, {"1v0": 2, "2v0": 2, "1v1": 2, "2v1": 1, "2v2": 2, "3v0": 3, "3v1": 2, "3v2": 2,
                                   "3v3": 3, "4v0": 3, "4v1": 2, "4v2": 2, "4v3": 2, "4v4": 29})

    def test_workflow_choices_are_opt_in_and_legacy_defaults(self):
        root = Path(__file__).resolve().parents[3]
        progressive = (root / ".github/workflows/mappo-training-windows.yml"
                       ).read_text(encoding="utf-8")
        restart = (root / ".github/workflows/mappo-restart-progressive.yml"
                   ).read_text(encoding="utf-8")
        for workflow in (progressive, restart):
            self.assertIn("      rehearsal_profile:", workflow)
            self.assertIn("        default: legacy", workflow)
            for profile in profiles.PROFILES:
                self.assertIn("          - " + profile, workflow)
        self.assertIn('"--profile", $env:REHEARSAL_PROFILE', progressive)
        self.assertIn(
            'inputs[rehearsal_profile]=${REHEARSAL_PROFILE}', restart)


if __name__ == "__main__":
    unittest.main()
