# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Tests for one canonical MAPPO schedule and CI max_team_size selection."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import gate_schedule as gate


ROOT = Path(__file__).resolve().parents[3]
GATES = ROOT / "tools/ci/adaptive_curriculum/gates.json"


class CurriculumSelectionTests(unittest.TestCase):
    def test_single_schedule_includes_exact_fourteen_gates(self):
        source = GATES.read_bytes()
        document = json.loads(source)
        self.assertEqual(document["formatVersion"], 2)
        self.assertEqual(document["contractId"], "triangular-v1")
        expected = ["1v0", "2v0", "1v1", "2v1", "2v2"]
        for blue in (3, 4):
            expected.extend(f"{blue}v{red}" for red in range(blue + 1))
        self.assertEqual([s["id"] for s in gate.validate_gates(document)], expected)
        self.assertEqual(len(document["gates"]), 14)
        self.assertTrue(all(s["red"] <= s["blue"] for s in document["gates"]))
        self.assertTrue(all(not s["hostileZones"] for s in document["gates"]))

    def test_only_team_size_selects_two_three_four(self):
        document = json.loads(GATES.read_bytes())
        for size, count in ((2, 5), (3, 9), (4, 14)):
            with self.subTest(max_team_size=size):
                selected = gate.select_curriculum(document, size)
                self.assertEqual(len(selected), count)
                self.assertEqual(selected[-1]["id"], f"{size}v{size}")
                self.assertEqual(selected, document["gates"][:count])
        for invalid in (1, 5, "4", True, None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                gate.select_curriculum(document, invalid)

    def test_invalid_gate_order_and_red_majority_are_rejected(self):
        document = json.loads(GATES.read_bytes())
        for blue, red in ((1, 2), (2, 3), (3, 4)):
            copy = json.loads(json.dumps(document))
            copy["gates"][-1] = dict(copy["gates"][-1],
                                      id=f"{blue}v{red}", blue=blue, red=red)
            with self.assertRaisesRegex(ValueError, "triangular"):
                gate.select_curriculum(copy, 4)
        copy = json.loads(json.dumps(document))
        copy["contractId"] = "unknown"
        with self.assertRaises(ValueError):
            gate.select_curriculum(copy, 4)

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
