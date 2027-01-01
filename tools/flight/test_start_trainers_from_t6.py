# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Check the start of the Trainers network from the T-6 one, on the versioned models."""

from pathlib import Path
import unittest

from start_trainers_from_t6 import INPUTS, WIDTH, start_from

PROJECTS = Path(__file__).resolve().parents[2] / "Examples" / "FlightControl3D" / "projects"


def best(project: str, kind: str) -> str:
    return (PROJECTS / project / "checkpoints" / "best" / f"{kind}.ppokit").read_text(encoding="utf-8")


class StartFromT6(unittest.TestCase):
    def test_keeps_the_t6_weights_and_ignores_the_new_input(self):
        for kind in ("policy", "training"):
            t6, trainers = best("T6", kind), best("Trainers", kind)
            started = start_from(t6, trainers).split("\n")
            self.assertEqual(started[0], trainers.split("\n")[0])
            before, after = t6.split("\n")[2].split(" ")[1:], started[2].split(" ")[1:]
            for row in range(WIDTH):
                self.assertEqual(after[row * (INPUTS + 1):(row + 1) * (INPUTS + 1)],
                                 before[row * INPUTS:(row + 1) * INPUTS] + ["0"])
            self.assertEqual(started[3], t6.split("\n")[3])

    def test_refuses_checkpoints_of_two_kinds(self):
        with self.assertRaises(ValueError):
            start_from(best("T6", "policy"), best("Trainers", "training"))


if __name__ == "__main__":
    unittest.main()
