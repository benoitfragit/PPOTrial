#!/usr/bin/env bash
# Verification of PPOKit on Linux (no desktop).
#
#   tools/ppokit/verify.sh            build Debug and Release, run all guards
#   tools/ppokit/verify.sh release    one configuration only
#
# Guards:
#   1. CTest in each configuration.
#   2. BlueDefense tests that only the Windows desktop build compiles
#      (checkpoints, attention, MAPPO learner), built by hand in build/release
#      as AGENTS.md allows only build/debug and build/release.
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
    local backend=Examples/BlueDefense/Agents/BluePatrol deps=build/release/_deps out=build/release/manual_checks
    # The Blue task contract has one source: the task.json of the BluePatrol project.
    local task=Examples/BlueDefense/projects/BluePatrol/task.json
    mkdir -p "$out"
    # The actor embeds task.json and graph_blocks.json, as the desktop build does.
    mkdir -p "$out/generated"
    build/release/PPOKit/ppokit-codegen embed ppo::examples::bluedefense::defenders::embedded \
        "BlueTaskJson=$task" "BlueGraphBlocksJson=$backend/graph_blocks.json" \
        "$out/generated/blue_actor_graph_files.hpp" || { echo "FAILED: Blue actor graph embedding"; exit 1; }
    local include=(-IPPOKit/include -I"$backend/Core" -I"$backend/Runtime" -I"$backend/Training"
        -IExamples/BlueDefense/Evaluation
        -I"$deps/rltools-src/include" -I"$deps/json-src/include" -I"$out/generated"
        -Ibuild/release/BlueDefenseCoreTests/ppokit_generated/BlueDefenseNetworkTypeTests)
    for test in generalized_actor_tests attention_tests; do
        # rl_tools prints informational #pragma messages: keep them in a log.
        g++ -std=c++17 -O2 -w "${include[@]}" "Examples/BlueDefense/tests/$test.cpp" \
            PPOKit/src/artifacts/atomic_file.cpp build/release/PPOKit/libppokit_schema.a \
            build/release/PPOKit/libppokit_component.a -ldl \
            -o "$out/$test" 2> "$out/$test.build.log" \
            || { cat "$out/$test.build.log"; echo "FAILED: Blue $test does not build"; exit 1; }
        (cd /tmp && "$root/$out/$test") > "$out/$test.log" 2>&1 \
            || { echo "FAILED: Blue $test (see $out/$test.log)"; exit 1; }
        echo "Blue $test passed"
    done
}

# The studio views need Dear ImGui 1.92.1, imnodes and ImPlot, fetched only by the desktop
# build. PPOKIT_STUDIO_DEPS may point to a folder with imgui/, imnodes/ and implot/
# checkouts to run their headless tests here: git clone --branch v1.92.1-docking
# ocornut/imgui, Nelarius/imnodes at 2d0c280, --branch v0.17 epezent/implot.
# Everything is built under build/release/manual_checks/studio, with the libraries of the
# Release build: every view of PPOKit/studio (but main.cpp) and every test of its tests/.
studio_manual_checks() {
    local deps="$PPOKIT_STUDIO_DEPS" out=build/release/manual_checks/studio
    local blue="$root/Examples/BlueDefense/Agents/BluePatrol" binary="$root/build/release"
    mkdir -p "$out"
    local include=(-IPPOKit/include -IPPOKit/studio -I"$deps/imgui" -I"$deps/imnodes" -I"$deps/implot"
        -Ibuild/release/_deps/json-src/include)
    # Third-party sources without warning flags; ours with -Wall -Wextra and no warning allowed.
    local objects=() source object
    for source in "$deps"/imgui/imgui.cpp "$deps"/imgui/imgui_draw.cpp "$deps"/imgui/imgui_tables.cpp \
        "$deps"/imgui/imgui_widgets.cpp "$deps"/imnodes/imnodes.cpp "$deps"/implot/implot.cpp \
        "$deps"/implot/implot_items.cpp; do
        object="$out/$(basename "$source" .cpp).o"
        [[ -f "$object" ]] || g++ -std=c++17 -O1 -c -I"$deps/imgui" "$source" -o "$object" \
            || { echo "FAILED: $source does not build"; exit 1; }
        objects+=("$object")
    done
    for source in PPOKit/studio/*.cpp; do
        [[ "$(basename "$source")" == main.cpp ]] && continue
        object="$out/$(basename "$source" .cpp).o"
        g++ -std=c++17 -O1 -Wall -Wextra -c "${include[@]}" "$source" -o "$object" 2> "$object.log" \
            || { cat "$object.log"; echo "FAILED: $source does not build"; exit 1; }
        if grep -q "warning" "$object.log"; then
            cat "$object.log"; echo "FAILED: $source raises warnings"; exit 1
        fi
        objects+=("$object")
    done
    local definitions=(
        -DPPOKIT_REPOSITORY_ROOT="\"$root\"" -DPPOKIT_STUDIO_REGISTRY="\"$binary/ppokit_programs_Release.txt\""
        -DPPOKIT_BLUE_TASK="\"$root/Examples/BlueDefense/projects/BluePatrol/task.json\""
        -DPPOKIT_BLUE_GRAPH_BLOCKS="\"$blue/graph_blocks.json\""
        -DPPOKIT_SAMPLE_TASK="\"$root/PPOKit/tests/fixtures/sample_task.json\""
        -DPPOKIT_SAMPLE_TRAIN="\"$root/PPOKit/tests/fixtures/sample_train.json\""
        -DPPOKIT_CORRIDOR_TASK="\"$root/PPOKit/tests/fixtures/corridor/task.json\""
        -DPPOKIT_TEST_COMPONENTS="\"$binary/PPOKit/libppokit_test_components.so\""
        -DPPOKIT_REACH_PROJECT="\"$root/PPOKit/examples/reach\""
        -DPPOKIT_FLIGHT_PC7_PROJECT="\"$root/Examples/FlightControl3D/projects/PC7\""
        -DPPOKIT_REACH_ENVIRONMENT="\"$binary/PPOKit/examples/reach/reach_environment.so\""
        -DPPOKIT_REACH_NETWORK="\"$binary/PPOKit/reach_network.so\""
        -DPPOKIT_RUN_PROGRAM="\"$binary/PPOKit/ppokit-run\""
        -DPPOKIT_REACH_PROGRAM="\"$binary/PPOKit/ppokit-run\"")
    # The Blue and flight environments are tested when this build has them.
    if [[ -f "$binary/Examples/BlueDefense/blue_environment.so" ]]; then
        definitions+=(-DPPOKIT_BLUE_ENVIRONMENT="\"$binary/Examples/BlueDefense/blue_environment.so\""
            -DPPOKIT_BLUE_VISUALISER="\"$binary/Examples/BlueDefense/blue_visualiser.so\"")
    fi
    local flight="$binary/Examples/FlightControl3D/flight_environment.so"
    if [[ -f "$flight" ]]; then
        definitions+=(-DPPOKIT_FLIGHT_ENVIRONMENT="\"$flight\"")
    fi
    local test name
    for test in PPOKit/studio/tests/*_tests.cpp; do
        name="$(basename "$test" .cpp)"
        g++ -std=c++17 -O1 -Wall -Wextra "${include[@]}" "${definitions[@]}" "$test" "${objects[@]}" \
            -Wl,--start-group build/release/PPOKit/*.a -Wl,--end-group -ldl -lpthread \
            -o "$out/$name" 2> "$out/$name.build.log" \
            || { cat "$out/$name.build.log"; echo "FAILED: studio $name does not build"; exit 1; }
        if grep -q "warning" "$out/$name.build.log"; then
            cat "$out/$name.build.log"; echo "FAILED: studio $name raises warnings"; exit 1
        fi
        "$out/$name" > "$out/$name.log" 2>&1 || { tail -30 "$out/$name.log"; echo "FAILED: studio $name"; exit 1; }
        echo "Studio $name passed"
    done
}

for configuration in "${configurations[@]}"; do
    configure_and_test "$configuration"
done
if [[ -d build/release/_deps/rltools-src ]]; then
    blue_manual_checks
else
    echo "Blue manual checks skipped: configure build/release first"
fi
if [[ -n "${PPOKIT_STUDIO_DEPS:-}" ]]; then
    studio_manual_checks
else
    echo "Studio view checks skipped: set PPOKIT_STUDIO_DEPS (desktop CI runs them)"
fi
echo "All PPOKit guards passed"
