# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
"""Shift the gear decision of a checkpoint of the Fleet project.

In training the gear is drawn at every decision, ten times per second, until it is commanded down. With a probability of 0.3
it is down within a second or two: nothing pushes the network to go above 0.5. In an evaluation the gear comes down only
above 0.5, and it may stay up until the landing. This script adds SHIFT to the bias of the gear output, before the sigmoid:
with 2, a probability of 0.3 becomes 0.76. No other value changes.

usage: shift_gear_decision.py CHECKPOINT OUTPUT [SHIFT]   (policy.ppokit or training.ppokit; SHIFT is 2 by default)
"""

from pathlib import Path
import sys


def shift_gear(checkpoint: str, shift: float) -> str:
    """The checkpoint with the last parameter of the actor, the bias of the gear output, moved by `shift`."""
    lines = checkpoint.split("\n")
    name, _, tensors = lines[1].rpartition(" ")
    bias = 1 + int(tensors)
    fields = lines[bias].split(" ")
    if not name.endswith("actor") or len(fields) != 2 or fields[0] != "1":
        raise ValueError("the last parameter of the actor is not the bias of one gear output")
    lines[bias] = f"1 {float(fields[1]) + shift!r}"
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    SHIFT = float(sys.argv[3]) if len(sys.argv) == 4 else 2.0
    Path(sys.argv[2]).write_text(shift_gear(Path(sys.argv[1]).read_text(encoding="utf-8"), SHIFT), encoding="utf-8", newline="\n")
