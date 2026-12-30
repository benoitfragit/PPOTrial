# Generic RL core

`Framework/RL/Core` (CMake target `GenericRLCore`) is a header-only C++17 library
with no dependency. It holds the few contracts the ECS simulation world and its
agents share. It has no learner, no runner and no checkpoint format: training,
evaluation and inference belong to PPOKit (`ppokit-run`), shipped by the PPOStudio
release `cmake/PPOStudio.cmake` names (its documentation is in `share/doc/PPOStudio/html`).

## What it contains

| Header (`ppo/core/`) | Content |
| --- | --- |
| `environment.hpp` | `Observation`, `Action` and `IPolicy`: a policy maps an observation to an action (`ChooseAction`). |
| `buffers.hpp` | `CopyObservation` and `CopyAction`: copies between the fixed-width arrays of a domain model and the `Observation` / `Action` values, element order kept, action width checked. |
| `multi_agent.hpp` | `ResetAgents` and `StepAgents`: the order of one shared-world step for any collection of agents. |
| `agent_contract.hpp` | `AgentContract`: the semantic identity and the widths of an agent's observation and action. See [agent-contracts.md](agent-contracts.md). |

`Framework/RL/Runtime` adds `IAgent` (`ppo/runtime/iagent.hpp`): `Init`,
`ChooseAction` and `SetNewState`, the three calls the world makes on an agent.

None of these headers refers to EnTT, to a learner backend, to network
dimensions or to a graphics library.

## One world step

`StepAgents` runs every decision, advances the world once, resolves the outcomes
once, then gives its feedback to every agent. A rollout-reset request from one
agent does not skip the feedback of the following ones. `ResetAgents` keeps the
caller's order.

Two callers use it:

- `Environment::EndStep` (`Framework/Simulation/Env`): the live world. It has no
  worker thread and no snapshot; the environment DLL of a project steps it
  (`BeginStep` / `EndStep`) under `ppokit-run`.
- the Airspace `EvaluationCampaign` (`Examples/Airspace/RL/Evaluation`): the
  evaluation cases played by the suites of the environment DLLs.

Physics, destruction rules, scores and scenario definitions stay with the
domain. The scheduling contracts own no model state, observation layout, entity
list, score or checkpoint file.

## Policies of the Airspace agents

The production agents implement `IPolicy` with `NetworkPolicy`
(`Examples/Airspace/RL/Agents/Bindings/data/network_policy.hpp`), a client of the
network library `ppokit_graph_network` through the public SDK of PPOStudio. It
opens the agent's project (`projects/RLMission`, `projects/RLSNA`) and reads its
`policy.ppokit`: `checkpoints/best/` for the production agents,
`checkpoints/latest/` for the entity under evaluation. The DLLs of
these projects must be installed in their `runtime/` (`cmake --install <build>
--component projects`), also to play BlueDefense, whose Reds use RLMission. The training
agents have no learner of their own: the environment DLL drives them from
outside the world and the network DLL of the project learns.

`Examples/Airspace/tests/policy_checkpoint_tests.cpp` loads the versioned
policies of RLSNA (6 inputs, 2 outputs) and RLMission (152 inputs, 3 outputs)
read-only and checks the shape, the finiteness and the repeatability of their
actions. It trains nothing and writes nothing.

## Build and tests

The core tests need no desktop dependency:

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_WORLD=ON
cmake --build build/release --config Release
ctest --test-dir build/release -C Release --output-on-failure
```

`GenericRLCoreTests` exercises the reset, advance and feedback order. The
workflow `core-tests.yml` runs it on Linux and Windows.

## History

This page used to describe the first extraction of the core from the desktop
application (October 2026): the `IEnvironment` / `ILearner` / `EpisodeRunner`
contracts, the learner bridge of the former PPO backend and the evaluator
thread. All of them were removed when PPOKit took over training, evaluation and
promotion. That text is in the git history of this file.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
