#!/usr/bin/env bash
# Verification of PPOTrial on Linux (no desktop), against the PPOStudio source selected by
# PPO_PPOSTUDIO_SOURCE_REF (HEAD by default), its binary fallback, or PPO_PPOSTUDIO_DIR.
#
#   tools/ppokit/verify.sh            build Debug and Release, run all guards
#   tools/ppokit/verify.sh release    one configuration only
#
# Guards:
#   1. CTest in each configuration.
#   2. BlueDefense tests that only the Windows desktop build compiles
#      (checkpoints, attention, MAPPO learner), built by hand in build/release
#      as AGENTS.md allows only build/debug and build/release.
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
    if [[ ! -f "build/$name/CMakeCache.txt" ]]; then
        cmake -S . -B "build/$name" -G Ninja -DCMAKE_BUILD_TYPE="$type" \
            -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_FLIGHT_CONTROL=ON
    fi
    cmake --build "build/$name" -j"$(nproc)"
    (cd "build/$name" && ctest --output-on-failure)
}

blue_manual_checks() {
    local backend=Examples/BlueDefense/Agents/BluePatrol out=build/release/manual_checks
    # Locate PPOStudio's headers, code generator and libraries for either source or package mode.
    local ppostudio source_ref codegen
    local -a dependency_includes libraries
    ppostudio="$(sed -n 's/^PPO_PPOSTUDIO_DIR:PATH=//p' build/release/CMakeCache.txt)"
    source_ref="$(sed -n 's/^PPO_PPOSTUDIO_SOURCE_REF:STRING=//p' build/release/CMakeCache.txt)"
    if [[ -n "$source_ref" ]]; then
        ppostudio=build/release/_deps/ppostudio_source-src
        codegen=build/release/_deps/ppostudio_source-build/ppokit-codegen
        dependency_includes=(-Ibuild/release/_deps/rltools-src/include -Ibuild/release/_deps/json-src/include)
        libraries=(build/release/_deps/ppostudio_source-build/libppokit_schema.a
            build/release/_deps/ppostudio_source-build/libppokit_component.a
            build/release/_deps/ppostudio_source-build/libppokit_artifacts.a)
    else
        [[ -n "$ppostudio" ]] || ppostudio=build/release/_deps/ppostudio-src
        codegen="$ppostudio/bin/ppokit-codegen"
        libraries=("$ppostudio/lib/libppokit_schema.a" "$ppostudio/lib/libppokit_component.a"
            "$ppostudio/lib/libppokit_artifacts.a")
    fi
    # The Blue task contract has one source: the task.json of the BluePatrol project.
    local task=Examples/BlueDefense/projects/BluePatrol/task.json
    mkdir -p "$out"
    # The actor embeds task.json and graph_blocks.json, as the desktop build does.
    mkdir -p "$out/generated"
    "$codegen" embed ppo::examples::bluedefense::defenders::embedded \
        "BlueTaskJson=$task" "BlueGraphBlocksJson=$backend/graph_blocks.json" \
        "$out/generated/blue_actor_graph_files.hpp" || { echo "FAILED: Blue actor graph embedding"; exit 1; }
    # PPOStudio's include/ holds the SDK headers, rl_tools and nlohmann/json.
    local include=(-I"$ppostudio/include" "${dependency_includes[@]}"
        -I"$backend/Core" -I"$backend/Runtime" -I"$backend/Training"
        -IExamples/BlueDefense/Evaluation -I"$out/generated"
        -Ibuild/release/BlueDefenseCoreTests/ppokit_generated/BlueDefenseNetworkTypeTests)
    for test in generalized_actor_tests attention_tests; do
        # rl_tools prints informational #pragma messages: keep them in a log.
        g++ -std=c++17 -O2 -w "${include[@]}" "Examples/BlueDefense/tests/$test.cpp" \
            "${libraries[@]}" -ldl \
            -o "$out/$test" 2> "$out/$test.build.log" \
            || { cat "$out/$test.build.log"; echo "FAILED: Blue $test does not build"; exit 1; }
        (cd /tmp && "$root/$out/$test") > "$out/$test.log" 2>&1 \
            || { echo "FAILED: Blue $test (see $out/$test.log)"; exit 1; }
        echo "Blue $test passed"
    done
}

for configuration in "${configurations[@]}"; do
    configure_and_test "$configuration"
done
if [[ -f build/release/CMakeCache.txt ]]; then
    blue_manual_checks
else
    echo "Blue manual checks skipped: configure build/release first"
fi
echo "All PPOTrial guards passed"
