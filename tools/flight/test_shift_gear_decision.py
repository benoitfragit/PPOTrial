# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Check that the shift of the gear decision changes one value, on the versioned model."""

from pathlib import Path
import unittest

from shift_gear_decision import shift_gear

BEST = Path(__file__).resolve().parents[2] / "Examples" / "MultiAircraft" / "projects" / "Fleet" / "checkpoints" / "best"


class ShiftGearDecision(unittest.TestCase):
    def test_changes_the_gear_bias_alone(self):
        for kind in ("policy", "training"):
            before = (BEST / f"{kind}.ppokit").read_text(encoding="utf-8")
            after = shift_gear(before, 2.0)
            changed = [(old, new) for old, new in zip(before.split("\n"), after.split("\n")) if old != new]
            self.assertEqual(len(changed), 1)
            old, new = (float(line.split(" ")[1]) for line in changed[0])
            self.assertAlmostEqual(new, old + 2.0)

    def test_refuses_another_file(self):
        with self.assertRaises(ValueError):
            shift_gear("{}\nactor 2\n3 1 2 3\n2 1 2\n", 2.0)


if __name__ == "__main__":
    unittest.main()
