#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AllRightsReserved
# Verification of PPOTrial on Linux (no desktop), against the PPOStudio source selected by
# PPO_PPOSTUDIO_SOURCE_REF (pinned release by default), its binary fallback, or PPO_PPOSTUDIO_DIR.
#
#   tools/ppokit/verify.sh            build Debug and Release, run all guards
#   tools/ppokit/verify.sh release    one configuration only
#
# CTest includes the BlueDefense actor and attention tests with PPO_BUILD_WORLD enabled.
# The studio's own tests run in PPOStudio's CI.
#
# The first configuration builds JSBSim (about 15 minutes on two cores).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
if [[ $# -eq 0 ]]; then
    configurations=(debug release)
else
    configurations=("$@")
fi

configure_and_test() {
    local name="$1" type
    type="$(tr '[:lower:]' '[:upper:]' <<< "${name:0:1}")${name:1}"
    local build="build/$name"
    local -a options=(-DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_WORLD=ON)
    if [[ ! -f "$build/CMakeCache.txt" ]]; then
        options+=(-G Ninja -DCMAKE_BUILD_TYPE="$type" -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_FLIGHT_CONTROL=ON)
    fi
    cmake -S . -B "$build" "${options[@]}"
    cmake --build "$build" -j"$(nproc)"
    ctest --test-dir "$build" --output-on-failure --no-tests=error
}

for configuration in "${configurations[@]}"; do
    configure_and_test "$configuration"
done
echo "All PPOTrial guards passed"
