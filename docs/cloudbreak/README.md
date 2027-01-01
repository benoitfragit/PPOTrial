# Cloudbreak

[![One 3v3 episode of Cloudbreak](../images/cloudbreak/copilot-3v3.gif)](../videos/cloudbreak-3v3.mp4)

One 3v3 episode (three Blues against three Reds) played by the copilot versioned before this one (update 1259): look at how the Blues leave the racetrack, close in, launch and turn towards the next Red. The pictures of this page are drawn from recorded evaluation episodes; the aircraft are drawn much larger than they are. Click one for the video.

Cloudbreak is a 3D arcade air-combat video game. A team of Blue aircraft learns to patrol and to fight Red aircraft.
It runs on the flight models of JSBSim and is driven only by the PPOKit programs of PPOStudio (`ppokit-run`,
`ppokit-studio`, `ppokit-viewer`). It is a game made to learn PPO (Proximal Policy Optimization, a way to learn by trial and
error) and MAPPO (the same for a team): no real hardware, no real data.

| Page | What is in it |
|---|---|
| This page | The game, one step of it, the opponents, the code map, the tools, the tests, how to run it |
| [pilot.md](pilot.md) | The pilot: PPO, one aircraft, follows a flight goal |
| [copilot.md](copilot.md) | The copilot: MAPPO, a team, chooses the goals and when to fire |
| [build-the-network.md](build-the-network.md) | Redraw the copilot's network in Studio, block by block |
| [training.md](training.md) | Curriculum, recall and retention rules, the CI workflow, reference measurements |
| [Decision journal](journal.md) | The history of the choices, in French |

## The game

The arena is a square seen from above, with a floor and a ceiling. In the simplest stages the two camps start in
opposite halves.
A stage of the curriculum says how many aircraft fly and what the mission is.

| Mission | The Blues succeed when |
|---|---|
| `fly` | no aircraft is lost (no stage of the copilot's curriculum uses it; the pilot's course does) |
| `patrol` | each patrol has flown the laps required around its racetrack |
| `combat` | no Red is left alive or still to arrive |

The outcome is checked after each step, in this order: defeat (all Blues lost), victory or mission success, time limit.
A loss on the last step therefore beats a win. The time limit is a draw.

### Rules in numbers

The values come from [arena.json](../../Examples/Cloudbreak/projects/Cloudbreak/config/arena.json),
[jet.json](../../Examples/Cloudbreak/projects/Cloudbreak/config/aircraft/jet.json), the weapons
[dart.json](../../Examples/Cloudbreak/projects/Cloudbreak/config/weapons/dart.json) and
[dart_red.json](../../Examples/Cloudbreak/projects/Cloudbreak/config/weapons/dart_red.json), and the
[stages](../../Examples/Cloudbreak/projects/Cloudbreak/curriculum.json).

| Rule | Value in the Cloudbreak project |
|---|---|
| Arena | 70 km side (`arena_km` of each stage), floor 600 m, ceiling 8000 m above sea level |
| Leaving the arena | the aircraft is lost |
| Aircraft | one fast JSBSim model named `jet` for both camps (the build copies JSBSim's `f16` model under that name) |
| Hit points | 3, hit radius 40 m |
| Weapon | one homing missile, the only weapon of both camps |
| Blue missile | 700 m/s, turns 30 degrees per second, flies 25.7 s, locks within 18 km and 45 degrees, 8 per aircraft |
| Red missile | 650 m/s, 27 degrees per second, 23.1 s, 15 km, 2 per aircraft |
| Missile rules | one in flight per aircraft; it harms only the target it locked and destroys it; proximity radius 80 m |
| Losing a target | once the target leaves the 45 degree cone of the seeker, the missile never finds it again |
| Collision | two aircraft closer than 25 m are both lost, whatever their camps |
| Hostile zones | from stage `3v3-zones`: radius 7 km, one hit point per 5 s inside; against scripted Reds they harm Blues only |
| Time limit | 400 s (`max_seconds` of each stage) |

The missile is an arcade rule, not a model of anything real. It is deliberately simple so that the result of a shot can
be learned: a shot from close behind tends to hit, a far or crossing target can turn out of the cone.

The engine also has guns (bullets with drag) and ground objectives to defend or strike. The project arms nobody with a
gun since decision 145, and no stage of the current curriculum turns an objective on. The code and tests remain.

### Patrols

[![A 3v0 patrol on its racetrack](../images/cloudbreak/copilot-patrol.gif)](../videos/cloudbreak-patrol.mp4)

A 3v0 patrol: the three aircraft join the racetrack, then the two wingmen follow together, well behind the leader.

The Blues form one patrol: one leader drawn at random and wingmen in rows of two behind it (a wedge). Scripted Reds
form patrols of three. Only the leader's laps count. If the leader is lost, the living wingman of the smallest slot
takes over and starts a new lap.

A racetrack is two straight legs joined by two half circles. A lap is validated by 26 gates crossed in order, forward,
inside a corridor of 2800 m around the track. Leaving the corridor, going back or jumping a gate breaks the lap.
This way a shortcut or a circle around one gate earns nothing (decision 124).

In a patrol mission each episode draws the racetrack's place, heading and size (decision 146). With a fixed circuit the
team had learned that circuit only, and failed on the others.

## Two models and how they fit

| | Copilot | Pilot |
|---|---|---|
| Question | Where should we fly, and do I fire? | Which stick and throttle reach that goal? |
| Algorithm | MAPPO: shared actor, centralised critic | PPO, single agent |
| Decides | 2 times per second | 10 times per second |
| Reads | 373 values per aircraft | 31 values |
| Writes | heading, climb angle, airspeed, missile launch | pitch, roll, yaw, power |
| Discount per decision | 0.999 to the power 5 | 0.999 |
| Project | [projects/Cloudbreak](../../Examples/Cloudbreak/projects/Cloudbreak/project.json) | [projects/CloudbreakPilot](../../Examples/Cloudbreak/projects/CloudbreakPilot/project.json) |
| Contract | `cloudbreak@9` | `cloudbreak-pilot@3` |

The only thing passed between them is a `FlightGoal`: heading, climb angle and airspeed
([state.hpp](../../Examples/Cloudbreak/Simulation/Game/state.hpp)).

Why two models: with one network, the team had to learn tactics and the flying of a JSBSim aircraft from one signal,
and a fault of one hid the other (decision 120). Apart, each is trained and tested alone.

Why the pilot is frozen while the copilot learns: a copilot learns what its pilot does with a goal. A copilot trained
with the hand-written reference pilot passed none of 26 episodes when the trained pilot flew instead (decision 144). No gradient goes
from one network to the other, and a checkpoint records the SHA-256 of its pilot. Another pilot is refused unless
[mission_control.json](../../Examples/Cloudbreak/projects/Cloudbreak/config/mission_control.json) says `replaces`. One exception: the
versioned LATEST does not say which pilot it had. `eval` and `train`, which start from it, accept any pilot without a word; `play` and
`eval --best` check.

### Versioned models

A project keeps two models: BEST, the best one in the validation exams, and LATEST, the last one trained. In the
repository they are the same file, for the pilot and for the copilot.

| Model | Update | Policy SHA-256 (start) | State when saved |
|---|---:|---|---|
| Copilot | 1177 | `df83d887a659` | stage `3v3-consolidation`, 87 updates after its first complete pass |
| Pilot | 1080 | `da1f760adec3` | all 16 stages of its course completed |

The copilot's curriculum therefore goes on beyond what this model has learned.

## One step, from decision to reward

The diagram says the same as the list below it.

```mermaid
flowchart LR
    O[Observation] --> C[Copilot]
    C --> G[FlightGoal and launch]
    G --> P[Pilot]
    subgraph steps [five game steps]
    P --> S[Game step]
    S --> R[Reward channels]
    R --> P
    end
    R --> N[Summed reward and next observation]
    N --> O
```

1. The [environment](../../Examples/Cloudbreak/RL/Environment/environment.cpp) copies the game state. All copilots decide
   on this same copy.
2. Each Blue action becomes a goal and a launch request
   ([mission_control.hpp](../../Examples/Cloudbreak/RL/MissionControl/mission_control.hpp)). The heading is an offset of
   up to 60 degrees from the current one, the airspeed lies between 245 and 450 m/s.
3. The goal is held for 5 game steps of 0.1 s. At each step:
   - the Reds give their commands and the pilot turns the Blue goals into controls;
   - [Game::Step](../../Examples/Cloudbreak/Simulation/Game/game.cpp) launches the missiles asked for, then runs 12 physics steps
     at 120 Hz (control filter, JSBSim, missiles, collisions, arena limits);
   - it then applies zone wear, leader succession, laps, the arrival of late Reds and the outcome;
   - each of the 18 reward channels compares the state before with the state after
     ([rewards.hpp](../../Examples/Cloudbreak/RL/Rewards/rewards.hpp)).
4. The rewards of the 5 steps are added with the discount of one game step (0.999).
5. The environment writes the next observations, whether a launch is possible, and the scene for the viewer.
6. A defeat, a victory, an accomplished mission or the time limit ends the episode.

Why goals are held: a goal lasts long enough for the pilot to start flying it, and the copilot learns over fewer
decisions for the same seconds of play.

Why the sum is discounted: the copilot discounts each decision by 0.999 to the power 5. With the same rate inside the
step, a shaping reward cancels exactly over the 5 steps and does not change what the best behaviour is. The
environment refuses to load if the two values disagree (decision 133).

Why the time limit is a real end and not a cut: the copilot sees the clock and pays for reaching it. If PPO were told
the episode goes on, the critic would value a state it never learns on, and training collapsed (decision 142).

## Scripted opponents

[![One duel against a rookie fighter](../images/cloudbreak/copilot-1v1.gif)](../videos/cloudbreak-1v1.mp4)

One 1v1 duel against a fighter: look at the Blue turning towards the Red, then launching.

The Reds are scripted before the self-play stages. Their rules are fixed, so a success rate means the same from one
run to the next. A type is a file in [config/red_types](../../Examples/Cloudbreak/projects/Cloudbreak/config/red_types/drone.json):
a tactic, sometimes a coordination, a cruise speed and a pursuit range.

| Type | Behaviour | Cruise speed | Pursuit range |
|---|---|---:|---:|
| `drone` | passive: holds its course, never fires, never evades | 245 m/s | none |
| `sentinel` | flies its patrol, never attacks, evades | 300 m/s | none |
| `rookie` | fighter that banks at most 0.25 rad while attacking, so it turns wide | 350 m/s | 23.3 km |
| `fighter` | attacks what comes within range, else patrols | 350 m/s | 23.3 km |
| `slow_fighter` | a fighter that flies slower | 280 m/s | 23.3 km |
| `escort` | fighter whose wingmen attack what nears the leader (`cover`) | 350 m/s | 18.7 km |
| `wolf` | fighter whose wingmen take the leader's target and come from both sides (`pincer`) | 368 m/s | 37.3 km |
| `striker` | attacks the ground objective when one stands, else acts as a fighter | 350 m/s | 14 km |

At each step a scripted pilot applies its rules in this order, each able to overrule the ones before
([scripted_pilot.cpp](../../Examples/Cloudbreak/Simulation/ScriptedPilot/scripted_pilot.cpp)):

1. The tactic gives a goal: strike, attack, hold a course or patrol.
2. A missile chasing it replaces the goal: turn square to the missile, the fastest way out of its cone.
3. A teammate too close changes the climb: one goes up, the other down.
4. The limits of the arena have the last word.

A fighter launches as soon as its missile locks an enemy, the one nearest to its nose, within the reference distance
and cone. The goal is
flown by simple flight laws ([flight_laws.hpp](../../Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.hpp)): heading by
bank, climb by pitch, speed by power.

From `1v1-free` on, the scripted combat stages also vary the start: each Red starts
in its own half or 25 to 40 km from a Blue, the whole layout turns by 0 to 3 quarter turns, and in
half of the episodes Reds arrive between 13 and 80 s. The team must then find opponents from every side, not only straight ahead.

### Self-play

In the `sp-*` stages the Reds are a frozen copy of the learned team: the project's BEST, else its LATEST at the moment
the stage is applied. It only changes when a stage is applied, so that all environments meet the same opponent
(decisions 63 and 65). See
[frozen_policy_pilot.hpp](../../Examples/Cloudbreak/RL/FrozenPilot/frozen_policy_pilot.hpp).

The game is then the same for both camps, turned by half a turn: a Red observes exactly what a Blue would observe.

## Shared 3D bricks

[Examples/Shared](../../Examples/Shared) holds small libraries with no reinforcement learning and no
PPOKit. Each has its own tests.

| Brick | What it does |
|---|---|
| [Math3D](../../Examples/Shared/Math3D/src/math3d.hpp) | vectors, attitudes, frame changes, the half turn between camps |
| [ObsNorm](../../Examples/Shared/ObsNorm/src/obsnorm.hpp) | scales a value to [-1, 1] and bends it softly outside, never clamps |
| [World3D](../../Examples/Shared/World3D/src/world3d.hpp) | camps, arena, zones, ground objectives, ray queries |
| [Aircraft3D](../../Examples/Shared/Aircraft3D/src/aircraft3d.hpp) | one JSBSim aircraft; the only code that talks to JSBSim |
| [Sensors3D](../../Examples/Shared/Sensors3D/src/lidar3d.hpp) | a 3D lidar, a grid of distance rays |
| [Ballistics](../../Examples/Shared/Ballistics/src/ballistics.hpp) | bullets, the gun and its range table |
| [Combat](../../Examples/Shared/Combat/src/combat.hpp) | what a bullet hits, what a hostile zone costs |

## Code map

All paths are under [Examples/Cloudbreak](../../Examples/Cloudbreak/CMakeLists.txt). Dependencies go one way: shared
bricks, then the game, then observation, rewards and pilots, then the environment. The game knows no learner.

### Game: the rules

| File | Role |
|---|---|
| [capacities.hpp](../../Examples/Cloudbreak/Simulation/Game/capacities.hpp) | fixed sizes (1 to 9 Blues, 0 to 10 Reds), so no allocation per step |
| [state.hpp](../../Examples/Cloudbreak/Simulation/Game/state.hpp) | the whole game state as plain data, `FlightGoal` included |
| [game.hpp](../../Examples/Cloudbreak/Simulation/Game/game.hpp), [game.cpp](../../Examples/Cloudbreak/Simulation/Game/game.cpp) | owns the aircraft, places the start, runs one step |
| [rules.hpp](../../Examples/Cloudbreak/Simulation/Game/rules.hpp), [rules.cpp](../../Examples/Cloudbreak/Simulation/Game/rules.cpp) | patrols, leader, wedge, collisions, limits, laps, outcome |
| [racetrack.hpp](../../Examples/Cloudbreak/Simulation/Game/racetrack.hpp), [racetrack.cpp](../../Examples/Cloudbreak/Simulation/Game/racetrack.cpp) | racetrack geometry and lap validation by gates |
| [missile_rules.hpp](../../Examples/Cloudbreak/Simulation/Game/missile_rules.hpp), [missile_rules.cpp](../../Examples/Cloudbreak/Simulation/Game/missile_rules.cpp) | lock, flight and hit of a missile |
| [combat_rules.hpp](../../Examples/Cloudbreak/Simulation/Game/combat_rules.hpp), [combat_rules.cpp](../../Examples/Cloudbreak/Simulation/Game/combat_rules.cpp) | gun rules, loadouts, hostile zone wear |
| [threat.hpp](../../Examples/Cloudbreak/Simulation/Game/threat.hpp), [threat.cpp](../../Examples/Cloudbreak/Simulation/Game/threat.cpp) | danger to an objective, closeness of a fight |
| [stage.hpp](../../Examples/Cloudbreak/Simulation/Game/stage.hpp), [stage.cpp](../../Examples/Cloudbreak/Simulation/Game/stage.cpp) | reads the payload of a curriculum stage |
| [settings.hpp](../../Examples/Cloudbreak/Simulation/Game/settings.hpp), [settings.cpp](../../Examples/Cloudbreak/Simulation/Game/settings.cpp) | loads and checks arena, aircraft, weapon and red type files |
| [config_reader.hpp](../../Examples/Cloudbreak/Simulation/Game/config_reader.hpp), [config_reader.cpp](../../Examples/Cloudbreak/Simulation/Game/config_reader.cpp) | JSON reading with errors that name the faulty field |

### Flying: pilot and copilot interface

| File | Role |
|---|---|
| [flight_laws.hpp](../../Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.hpp), [flight_laws.cpp](../../Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.cpp) | the reference pilot: goal to controls with simple laws |
| [goal_pilot.hpp](../../Examples/Cloudbreak/RL/Pilot/goal_pilot.hpp), [goal_pilot.cpp](../../Examples/Cloudbreak/RL/Pilot/goal_pilot.cpp) | the pilot of a match: reference laws or the frozen network |
| [pilot_course.hpp](../../Examples/Cloudbreak/RL/Pilot/pilot_course.hpp), [pilot_course.cpp](../../Examples/Cloudbreak/RL/Pilot/pilot_course.cpp) | the pilot's training course: goals, measures, rewards |
| [pilot_observation.hpp](../../Examples/Cloudbreak/RL/Pilot/pilot_observation.hpp), [pilot_observation.cpp](../../Examples/Cloudbreak/RL/Pilot/pilot_observation.cpp) | the 31 values the pilot reads |
| [pilot_environment.cpp](../../Examples/Cloudbreak/RL/Environment/pilot_environment.cpp) | the pilot's environment library for `ppokit-run` |
| [mission_control.hpp](../../Examples/Cloudbreak/RL/MissionControl/mission_control.hpp), [mission_control.cpp](../../Examples/Cloudbreak/RL/MissionControl/mission_control.cpp) | copilot action to goal, and the 5-step macro step |

### Copilot side: what it sees, what it is paid, who it meets

| File | Role |
|---|---|
| [observation.hpp](../../Examples/Cloudbreak/RL/Observation/observation.hpp), [observation.cpp](../../Examples/Cloudbreak/RL/Observation/observation.cpp) | the groups of `task.json` seen from one camp |
| [rewards.hpp](../../Examples/Cloudbreak/RL/Rewards/rewards.hpp), [rewards.cpp](../../Examples/Cloudbreak/RL/Rewards/rewards.cpp) | one function per reward channel |
| [scripted_pilot.hpp](../../Examples/Cloudbreak/Simulation/ScriptedPilot/scripted_pilot.hpp), [scripted_pilot.cpp](../../Examples/Cloudbreak/Simulation/ScriptedPilot/scripted_pilot.cpp) | the scripted Reds |
| [frozen_policy_pilot.hpp](../../Examples/Cloudbreak/RL/FrozenPilot/frozen_policy_pilot.hpp), [frozen_policy_pilot.cpp](../../Examples/Cloudbreak/RL/FrozenPilot/frozen_policy_pilot.cpp) | self-play: a frozen policy flies the Reds |
| [environment.cpp](../../Examples/Cloudbreak/RL/Environment/environment.cpp) | the copilot's environment library: reset, step, ends, metrics, saved state |
| [world_writer.hpp](../../Examples/Cloudbreak/RL/Environment/world_writer.hpp), [world_writer.cpp](../../Examples/Cloudbreak/RL/Environment/world_writer.cpp) | writes the scene rows for observers |
| [world_ports.hpp](../../Examples/Cloudbreak/RL/Environment/world_ports.hpp) | layout of those rows, shared with the Visualiser |
| [cloudbreak_visualiser.cpp](../../Examples/Cloudbreak/RL/Visualiser/cloudbreak_visualiser.cpp) | the 3D view of `ppokit-viewer` |

### Settings, tools, CI

| Path | Role |
|---|---|
| [projects/Cloudbreak](../../Examples/Cloudbreak/projects/Cloudbreak/project.json) | copilot: task, network, training, curriculum, evaluation suites, settings, models |
| [projects/CloudbreakPilot](../../Examples/Cloudbreak/projects/CloudbreakPilot/project.json) | pilot: the same for its course |
| [Tools](../../Examples/Cloudbreak/Tools/cloudbreak_benchmark.cpp) | five command-line tools, below |
| [tests](../../Examples/Cloudbreak/tests/rules_tests.cpp) | unit tests and smoke scripts, below |
| [train_segment.sh](../../tools/cloudbreak/train_segment.sh), [package_runtime.sh](../../tools/cloudbreak/package_runtime.sh) | one resumable training segment; the Linux runtime archive |
| [cloudbreak-training.yml](../../.github/workflows/cloudbreak-training.yml) | the CI training workflow |

## Tools: what each one measures

`cmake --build build/release` compiles them in `build/release/Examples/Cloudbreak/`; the target `project_dlls` leaves them out. All
take `--project <project folder>`: a project of `install/release`, because the pilot flies with its libraries.

| Tool | What it measures | Why |
|---|---|---|
| [cloudbreak_reward_audit](../../Examples/Cloudbreak/Tools/cloudbreak_reward_audit.cpp) `--stage S` | success, losses and every reward channel of scripted behaviours on a copilot stage; `--observations` checks saturation | before training: the gate can be reached and good flying earns more than bad |
| [cloudbreak_pilot_audit](../../Examples/Cloudbreak/Tools/cloudbreak_pilot_audit.cpp) `--stage S` | the same on a pilot stage, for the reference laws and four faulty pilots | same reason; it draws the same episodes as `ppokit-run` |
| [cloudbreak_start_audit](../../Examples/Cloudbreak/Tools/cloudbreak_start_audit.cpp) `--stage S` | where the Reds appear seen from the Blues, over many draws | every direction and height must occur |
| [cloudbreak_benchmark](../../Examples/Cloudbreak/Tools/cloudbreak_benchmark.cpp) `--blue N --red N` | game decision steps per second, per thread, compared with real time | cost of the game, not of a training run |
| [cloudbreak_trim](../../Examples/Cloudbreak/Tools/cloudbreak_trim.cpp) `--aircraft NAME` | the level-flight trim at several altitudes, to record in the aircraft file | a zero action must mean level flight (decision 52) |

The reward audit does not number its episodes as `ppokit-run` does, so beyond the first seed its scenarios differ from
those of an evaluation.

## Tests and what they prove

They are compiled only with `-DPPO_BUILD_CORE_TESTS=ON`: see [Tests](../../README.md#tests) in the README of the repository.

```bash
ctest --test-dir build/release -R "Shared|Cloudbreak" --output-on-failure
```

| Tests | What they check |
|---|---|
| `Shared*Tests` | the bricks: frames and signs, normalisation, ray queries, ballistics, the JSBSim aircraft |
| `CloudbreakSettingsTests` | the settings load; a faulty file is refused with the field named; recorded trims hold level flight |
| `CloudbreakRulesTests`, `CloudbreakRacetrackTests` | patrols, succession, wedge, collisions, limits; a shortcut or reversed lap does not count |
| `CloudbreakGameTests` | on the real flight model: start, level flight at zero action, same seed gives the same episode |
| `CloudbreakCombatTests`, `CloudbreakMissileTests` | gun rules; lock, escape, warning and hits of missiles |
| `CloudbreakScriptedPilotTests` | the flight laws stay in the flight domain; the tactics |
| `CloudbreakObservationTests`, `CloudbreakArrivalTests` | values, masks, camp symmetry; late Reds are invisible until they arrive |
| `CloudbreakRewardsTests`, `CloudbreakMissionControlTests` | one test per channel, coherence of the whole; goals, macro step, discount |
| `CloudbreakPilotCourseTests` | the course is fair and reachable, and identical from one evaluation to the next |
| `CloudbreakQualificationTests` | a qualified stage asks no more than its reference achieves; discounts and pilot are consistent |
| `CloudbreakEnvironmentTests` | the time limit ends the episode as `ppokit-run` sees it |
| `CloudbreakVisualiserTests` | the view receives frames and plays a replay |
| `CloudbreakSelfplayTests` | choice, freezing and change of the frozen opponent; refusal of a wrong file |
| `Cloudbreak_train_smoke` | training runs, resumes, evaluates and plays; 1 or 2 threads give the same checkpoints |
| `Cloudbreak_stage_smoke_*`, `CloudbreakPilot_stage_smoke_*` | every stage of both curriculums trains a little and resumes |
| `PPOKitPublishedModels_Cloudbreak*` | the versioned BEST and LATEST load, decide and resume |

None of these tests shows that a policy learns. That takes evaluations on seeds the training did not use.

## Run it

First compile and install the projects, as the [README](../../README.md#compiler-et-lancer) of the repository says. Then, from
`install/release` (Linux shown):

```bash
export PATH="$PWD/bin:$PATH"
P=Examples/Cloudbreak/projects/Cloudbreak
ppokit-run play --project $P --curriculum-stage 3v3
ppokit-run eval --project $P --curriculum-stage 3v3 --suite validation
ppokit-run eval --project ${P}Pilot --curriculum-stage cadence --suite validation
```

Always name the stage when you evaluate. Without `--curriculum-stage`, `play` and `eval --best` of the copilot take the stage of its
BEST. A plain `eval`, which is also what the **Evaluate** button of the Studio runs, plays something else: one Blue that flies alone for the
copilot (`default_stage` of `arena.json`), the `speed` exercise for the pilot (the one of its last update). Its result does not say what the
agent can do. Without `--suite`, `eval` plays every suite of `eval/`, one after the other.

### Watch and record a replay

The view is installed with the project. On Linux, replace `.dll` with `.so`; the two programs are in `bin`.

```powershell
ppokit-run play --project Examples/Cloudbreak/projects/Cloudbreak --curriculum-stage 3v3 --realtime
ppokit-viewer --view Examples/Cloudbreak/projects/Cloudbreak/runtime/cloudbreak_visualiser.dll --port 47002
```

The viewer listens on the port of the `watch` observer of
[network.json](../../Examples/Cloudbreak/projects/Cloudbreak/network.json) while `play` or `train` runs.
A replay is recorded during an evaluation and played with nothing else running:

```powershell
ppokit-run eval --project Examples/Cloudbreak/projects/Cloudbreak --curriculum-stage 3v3 --replay
ppokit-viewer --view Examples/Cloudbreak/projects/Cloudbreak/runtime/cloudbreak_visualiser.dll --replay Examples/Cloudbreak/projects/Cloudbreak/checkpoints/evaluation_validation.ppkr
```

| In the view | Effect |
|---|---|
| Right button | next camera: overview, chase, free |
| Left click on an aircraft | follow it; the chase camera shows a Blue's lidar |
| Drag, wheel | turn, zoom |
| In a replay: Space, Left and Right, Up and Down, Home | pause, frame by frame, speed, restart |

### Train and resume

`train` writes into the `checkpoints/` of the installed project, never into the repository. To get the versioned models back,
delete that folder and install again.

```bash
ppokit-run train --project $P --resume  # continue the LATEST network, from the first stage
ppokit-run train --project $P --fresh   # start from nothing
```

The versioned copilot has no `generation.json`, so `--resume` starts its curriculum again at `1v0`; add
`--curriculum-stage 3v3-consolidation` to go on from its stage.

A copied copilot project must still find its pilot: `pilot.project` in `mission_control.json` is a relative path.

The script of the CI trains one segment on a copy, in `build/cloudbreak-training/`. From the root of the repository:

```bash
export RUN=install/release/bin/ppokit-run PROJECT=install/release/Examples/Cloudbreak/projects/Cloudbreak
MAX_MINUTES=30 tools/cloudbreak/train_segment.sh
```

### CI

Start the workflow "Cloudbreak Training" from the Actions tab. It builds, tests, trains in resumable jobs and publishes
the checkpoints as an artifact. It never pushes to the repository. Inputs, resuming and the retention rule are in
[training.md](training.md).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
