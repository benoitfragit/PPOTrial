# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""The code of Simulation/ never includes a file of RL/, in any example (docs/projets.md)."""

import re
import unittest
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "Examples"
NAMES = ("Airspace", "BlueDefense", "FlightControl3D", "Cloudbreak")
INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def sources(folder):
    return [path for path in folder.rglob("*") if path.suffix in (".hpp", ".cpp")]


class SimulationLayoutTests(unittest.TestCase):
    def test_simulation_does_not_include_learning_code(self):
        for name in NAMES:
            simulation = sources(EXAMPLES / name / "Simulation")
            learning = {path.name for path in sources(EXAMPLES / name / "RL")}
            self.assertTrue(simulation and learning, name)
            for path in simulation:
                for entry in INCLUDE.findall(path.read_text(encoding="utf-8")):
                    where = f"{path.relative_to(EXAMPLES)} includes {entry}"
                    self.assertNotIn(Path(entry).name, learning, where)
                    self.assertFalse(entry.startswith(("ppo/", "ppokit")), where)


if __name__ == "__main__":
    unittest.main()
