# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""The plans that common_plan.py makes from the curriculum of BluePatrol."""

from __future__ import annotations

import json
import unittest

import common_plan


class CommonPlanTests(unittest.TestCase):
    def test_legacy_plan_is_the_curriculum_of_the_project_up_to_2v2(self) -> None:
        curriculum = json.loads(common_plan.CURRICULUM.read_text(encoding="utf-8"))
        stages = [dict(stage, payload=dict(stage["payload"], objectiveLayout="fixed"))
                  for stage in curriculum["stages"][:5]]
        self.assertEqual(common_plan.build_plan(2, "legacy", None, False, "fixed"),
                         dict(curriculum, id="triangular-v1-2-legacy", stages=stages))

    def test_options_of_the_run_apply_to_every_stage(self) -> None:
        plan = common_plan.build_plan(3, "balanced_v1", 87.5, True, "randomized")
        self.assertEqual(plan["id"], "triangular-v1-3-balanced_v1")
        self.assertNotIn("rehearsal_every_blocks", plan)
        for stage in plan["stages"]:
            self.assertEqual(stage["promotion"]["threshold"], 0.875)
            self.assertIs(stage["payload"]["hostileZones"], True)
            self.assertEqual(stage["payload"]["objectiveLayout"], "randomized")
        self.assertEqual(plan["stages"][0]["rehearsal_weights"], {"1v0": 3})
        self.assertEqual(plan["stages"][-1]["rehearsal_weights"], {
            "1v0": 2, "2v0": 3, "1v1": 2, "2v1": 2, "2v2": 3, "3v0": 3, "3v1": 2, "3v2": 2, "3v3": 20})


if __name__ == "__main__":
    unittest.main()
