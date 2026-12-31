# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""The stages of the BluePatrol curriculum, and the size that the GitHub workflows give to a run."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import common_plan


ROOT = Path(__file__).resolve().parents[3]
STAGES = json.loads(common_plan.CURRICULUM.read_text(encoding="utf-8"))["stages"]


class CurriculumSelectionTests(unittest.TestCase):
    def test_curriculum_has_the_fourteen_stages_from_1v0_to_4v4(self):
        expected = ["1v0", "2v0", "1v1", "2v1", "2v2"]
        for blue in (3, 4):
            expected.extend(f"{blue}v{red}" for red in range(blue + 1))
        self.assertEqual([stage["name"] for stage in STAGES], expected)
        for stage in STAGES:
            payload = stage["payload"]
            self.assertEqual(stage["name"], f"{payload['blue']}v{payload['red']}")
            self.assertIs(payload["hostileZones"], False)

    def test_team_size_selects_the_first_stages(self):
        names = [stage["name"] for stage in STAGES]
        for size, count in ((2, 5), (3, 9), (4, 14)):
            with self.subTest(max_team_size=size):
                plan = common_plan.build_plan(size, "balanced_v1", None, False, "fixed")
                self.assertEqual([stage["name"] for stage in plan["stages"]], names[:count])
                self.assertEqual(names[count - 1], f"{size}v{size}")

    def test_ci_workflows_offer_one_size_control(self):
        for workflow in ("mappo-training-windows.yml",
                         "mappo-restart-progressive.yml"):
            content = (ROOT / ".github/workflows" / workflow).read_text(
                encoding="utf-8")
            self.assertEqual(content.count("      max_team_size:"), 1)
            self.assertEqual(content.count("      scenario_variant:"), 1)
            for selection in ("fixed_no_zones", "fixed_zones",
                              "randomized_no_zones", "randomized_zones"):
                self.assertIn("          - " + selection, content)
            for label in ('        default: "2"',
                          '          - "2"', '          - "3"', '          - "4"'):
                self.assertIn(label, content)
            self.assertNotIn("balanced_3v3", content)
            self.assertNotIn("balanced_4v4", content)

    def test_workflow_clients_default_to_two_teams_and_fixed_zones_off(self):
        training = (ROOT / ".github/workflows/mappo-training-windows.yml"
                   ).read_text(encoding="utf-8")
        restart = (ROOT / ".github/workflows/mappo-restart-progressive.yml"
                  ).read_text(encoding="utf-8")
        self.assertIn(
            'if ([string]::IsNullOrWhiteSpace($teamSize)) { $teamSize = "2" }',
            training)
        self.assertIn('"--max-team-size", $teamSize', training)
        size = restart.split("      max_team_size:\n", 1)[1].split(
            "      scenario_variant:\n", 1)[0]
        variant = restart.split("      scenario_variant:\n", 1)[1].split(
            "      rehearsal_profile:\n", 1)[0]
        self.assertIn('default: "2"', size)
        self.assertIn("default: fixed_no_zones", variant)
        self.assertIn('inputs[max_team_size]=${MAX_TEAM_SIZE}', restart)
        self.assertIn('inputs[scenario_variant]=${SCENARIO_VARIANT}', restart)


if __name__ == "__main__":
    unittest.main()
