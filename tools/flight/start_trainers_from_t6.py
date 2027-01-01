# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Start the network of the Trainers project from the T-6 one.

The two networks differ by one input, speed_range, the last of the first layer. It is added with a weight of 0, so
that the new network first does what the T-6 one does. The header of the file, which says what network it is for,
comes from a checkpoint of the Trainers project.

usage: start_trainers_from_t6.py T6_CHECKPOINT TRAINERS_CHECKPOINT OUTPUT   (policy.ppokit or training.ppokit)
"""

from pathlib import Path
import sys

INPUTS = 35
WIDTH = 128


def widen(line: str) -> str:
    """Add a last input of weight 0 to a first layer (weights or Adam moments); other lines do not change."""
    count, *values = line.split(" ")
    if count != str(INPUTS * WIDTH):
        return line
    rows = [values[row * INPUTS:(row + 1) * INPUTS] + ["0"] for row in range(WIDTH)]
    return " ".join([str((INPUTS + 1) * WIDTH), *(value for row in rows for value in row), *values[INPUTS * WIDTH:]])


def start_from(t6: str, trainers: str) -> str:
    """The text of the T-6 checkpoint for the Trainers network."""
    source, target = t6.split("\n"), trainers.split("\n")
    lines = [target[0], *map(widen, source[1:])]
    if [len(line.split(" ")) for line in lines[1:]] != [len(line.split(" ")) for line in target[1:]]:
        raise ValueError("the two checkpoints are not of the T6 and Trainers networks, or not of the same kind")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    t6, trainers, output = map(Path, sys.argv[1:])
    output.write_text(start_from(t6.read_text(encoding="utf-8"), trainers.read_text(encoding="utf-8")),
                      encoding="utf-8", newline="\n")
