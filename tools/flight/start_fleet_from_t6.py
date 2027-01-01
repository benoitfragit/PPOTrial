# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Start the network of the Fleet project from the T-6 one.

The T-6 network reads its airspeed error, (airspeed - 53) / 10 in approach. The Fleet network reads instead where the
airspeed stands between its two limits (the block speed_range, its last input). On the T-6 with its approach flaps and its
gear down, one is a gain and an offset of the other: this script rewrites the first layer with them, so that on that aircraft
the new network does what the T-6 one does. On another aircraft it then holds the same place between the limits.

On the ground speed_range is constant at -1: the weight of the input "rollout" makes up for it.

usage: start_fleet_from_t6.py T6_CHECKPOINT FLEET_CHECKPOINT OUTPUT   (policy.ppokit or training.ppokit)
FLEET_CHECKPOINT gives the header alone: a first update of the Fleet project.
"""

from pathlib import Path
import sys

INPUTS = 35
WIDTH = 128
AIRSPEED_ERROR = 8
ROLLOUT = 25
STALL, MAXIMUM, APPROACH = 38.27, 77.17, 53.0  # T-6 with its approach flaps and its gear down, m/s
GAIN = (MAXIMUM - STALL) / 2 / 10
OFFSET = ((STALL + MAXIMUM) / 2 - APPROACH) / 10
ON_THE_GROUND = 1 + GAIN - OFFSET  # the airspeed error is then 1: too fast, until the aircraft stops


def split_rows(values):
    return [values[row * INPUTS:(row + 1) * INPUTS] for row in range(WIDTH)]


def rewrite(rows, network):
    """The first layer without the airspeed error and with speed_range; the Adam moments of the new input are 0."""
    result = []
    for row in rows:
        error = float(row[AIRSPEED_ERROR])
        row = list(row)
        if network:
            row[ROLLOUT] = repr(float(row[ROLLOUT]) + error * ON_THE_GROUND)
        del row[AIRSPEED_ERROR]
        result += row + [repr(error * GAIN) if network else "0"]
    return result


def start_from(t6: str, fleet: str) -> str:
    """The text of the T-6 checkpoint for the Fleet network."""
    source, target = t6.split("\n"), fleet.split("\n")
    lines, network, errors = [target[0]], False, None
    for line in source[1:]:
        fields = line.split(" ")
        if fields[0] in ("actor", "critic"):
            network = True
        elif fields[0].isalpha() or fields[0].endswith("_adam"):
            network = False
        if fields[0] == str(INPUTS * WIDTH):
            rows = split_rows(fields[1:])
            errors = [float(row[AIRSPEED_ERROR]) for row in rows] if network else None
            fields = [fields[0], *rewrite(rows, network)]
        elif errors and fields[0] == str(WIDTH):  # the biases that follow the weights
            fields = [fields[0], *(repr(float(bias) + error * OFFSET) for bias, error in zip(fields[1:], errors))]
            errors = None
        lines.append(" ".join(fields))
    if [len(line.split(" ")) for line in lines[1:]] != [len(line.split(" ")) for line in target[1:]]:
        raise ValueError("the two checkpoints are not of the T6 and Fleet networks, or not of the same kind")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    t6, fleet, output = map(Path, sys.argv[1:])
    output.write_text(start_from(t6.read_text(encoding="utf-8"), fleet.read_text(encoding="utf-8")),
                      encoding="utf-8", newline="\n")
