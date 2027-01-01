# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Check the start of the Fleet network from the T-6 one, on the versioned models."""

from pathlib import Path
import unittest

from start_fleet_from_t6 import AIRSPEED_ERROR, INPUTS, MAXIMUM, ROLLOUT, STALL, WIDTH, start_from

EXAMPLES = Path(__file__).resolve().parents[2] / "Examples"
OWNERS = {"T6": "FlightControl3D", "Fleet": "MultiAircraft"}


def best(project: str, kind: str) -> str:
    return (EXAMPLES / OWNERS[project] / "projects" / project / "checkpoints" / "best" / f"{kind}.ppokit").read_text(encoding="utf-8")


def first_layer(checkpoint: str):
    """Weights and biases of the first layer of the actor."""
    lines = checkpoint.split("\n")
    return [[float(value) for value in line.split(" ")[1:]] for line in lines[2:4]]


def neurons(layer, inputs):
    weights, biases = layer
    return [sum(w * x for w, x in zip(weights[row * INPUTS:(row + 1) * INPUTS], inputs)) + biases[row] for row in range(WIDTH)]


class StartFromT6(unittest.TestCase):
    def test_does_on_the_t6_what_the_t6_network_does(self):
        for kind in ("policy", "training"):
            fleet = best("Fleet", kind)
            started = start_from(best("T6", kind), fleet)
            self.assertEqual(started.split("\n")[0], fleet.split("\n")[0])
            others = [0.01 * index for index in range(INPUTS)]
            others[ROLLOUT] = 0.0
            for airspeed in (48.0, 53.0, 60.0):
                before = list(others)
                before[AIRSPEED_ERROR] = (airspeed - 53.0) / 10
                after = others[:AIRSPEED_ERROR] + others[AIRSPEED_ERROR + 1:]
                after.append(2 * (airspeed - STALL) / (MAXIMUM - STALL) - 1)
                for old, new in zip(neurons(first_layer(best("T6", kind)), before), neurons(first_layer(started), after)):
                    self.assertAlmostEqual(old, new, places=6)

    def test_refuses_checkpoints_of_two_kinds(self):
        with self.assertRaises(ValueError):
            start_from(best("T6", "policy"), best("Fleet", "training"))


if __name__ == "__main__":
    unittest.main()
