# FlightControl3D reference

Tables and procedures for people who read or change the code. The [guide](README.md) explains the ideas first.

Speeds and trims are those of the T-6
([config/t6texan2.json](../../Examples/FlightControl3D/projects/Fleet/config/t6texan2.json)) unless stated otherwise. When this page and the code
disagree, the code is right.

## Module map

The chain is: JSBSim, mission, reward, observation, environment library, `ppokit-run`. The example supplies the simulation. PPOStudio
supplies the network (`network.json`), PPO (`training.json`), the curriculum (`curriculum.json`), the evaluations (`eval/`) and the
checkpoints. The boxes below are source modules, each folder builds its own CMake library, the
two frames separate what does without JSBSim from what needs it, and an arrow means "is used by" (only the main dependencies are drawn).

```mermaid
flowchart LR
    subgraph Core["Without JSBSim"]
        types[flight_types] --> config[flight_config]
        perf[flight_aircraft_performance] --> config
        config --> geometry[runway_geometry]
        geometry --> guidance[flight_guidance]
        geometry --> landing[flight_landing]
        guidance --> reward[flight_reward]
        guidance --> observation[flight_observation]
        guidance --> spawn[flight_spawn]
        landing --> mission[flight_mission]
        reward --> mission
        config --> policy[flight_policy]
        types --> world[flight_world]
    end
    subgraph Simulator["With JSBSim"]
        jsbsim[jsbsim_aircraft] --> environment[flight_environment]
        jsbsim --> trim[flight_trim]
    end
    JSBSimLib[(JSBSim 1.3.3)] --> jsbsim
    mission --> environment
    observation --> environment
    spawn --> environment
    environment --> library[fleet and aircraft environments]
    policy --> library
    world --> library
    trim --> trimtool[flight_trim tool]
    library --> run[(ppokit-run)]
    library -. world row, UDP .-> view[flight_visualiser]
```

| Folder | Files | Does | Does not |
|---|---|---|---|
| [Simulation](../../Examples/FlightControl3D/Simulation) | `flight_types` | plain data types shared by all stages | hold behaviour |
| | `flight_config` | reads and validates the scenario of an aircraft, builds the contract | hold the learner's settings (it only reads `ppo.gamma` of `training.json`, for the shaping) |
| | `runway_geometry` | runway, deck and aircraft axes; landable surface; moving deck pose | |
| | `flight_aircraft_performance` | the six aircraft: name, mass, wing and lift data, speed limits | |
| | `flight_guidance` | commanded direction, slope and speed | command a control |
| | `flight_spawn` | runway pose, airborne and rolling starts, evaluation plan | decide a promotion |
| | `flight_landing` | contact detection, touchdown limits, crash reasons | pay a reward |
| | `jsbsim_aircraft` | the only code that calls JSBSim: units, axes, reset, trim, contacts | |
| | `flight_trim` | trim by simulated flight | run during training |
| | `flight_display` | display helpers of the viewer | |
| [RL/Environment](../../Examples/FlightControl3D/RL/Environment) | `flight_environment_library` | the C functions that `ppokit-run` loads | hold a rule |
| | `fleet_environment` | who flies, one metric for each aircraft, saved state of the whole fleet | change a flight rule |
| | `aircraft_environment` | one aircraft: steps, metrics, world row, curriculum level, saved state | contain PPO |
| | `flight_environment` | control filter, action loop, resets, moving deck | contain a policy |
| | `flight_mission` | episode state machine, one physics step at a time | filter controls |
| | `flight_world` | layout of the row sent to the viewer | |
| [RL/Observation](../../Examples/FlightControl3D/RL/Observation) | `flight_observation` | the 35 normalized inputs common to all aircraft | |
| | `flight_airspeed_range` | airspeed, stall speed and maximum speed with the present flaps and gear | |
| | `flight_policy` | raw action to physical controls | sample or learn |
| [RL/Rewards](../../Examples/FlightControl3D/RL/Rewards) | `flight_reward` | potentials, direction cost, touchdown quality | decide when an event happens |
| [Tools](../../Examples/FlightControl3D/Tools) | `flight_trim_tool` | prints the trim of a scenario | train |
| [RL/Visualiser](../../Examples/FlightControl3D/RL/Visualiser) | `flight_visualiser` | 3D view, approach profile and panels | change the simulation |
| [tests](../../Examples/FlightControl3D/tests) | `core`, `reward`, `simulator`, `task_layout`, `visualiser`, `trim_tool`, `fleet`, `evaluation_smoke` | deterministic checks | prove that a policy learned |

### Files of a project

| File | Role |
|---|---|
| `project.json` | entry point: names the libraries, the commands of Train, Evaluate and Play, and the other files |
| `task.json` | the contract of the task: names and order of inputs, outputs, rewards, metrics and world row |
| `config/scenario.json` | the list of the aircraft: one file each, in the order of the code. |
| `config/<aircraft>.json` | the game of this aircraft: runway, limits, trim, starts, reward weights |
| `curriculum.json` | 13 stages and their promotion rule |
| `training.json` | PPO settings |
| `network.json` | actor, critic, and the wiring of the viewer |
| `eval/validation.json` | 120 flights, 20 for each aircraft, chooses the BEST |
| `eval/confirmation.json` | 600 other flights, 100 for each aircraft |
| `checkpoints/latest/` | what the next training resumes: `policy.ppokit` and `training.ppokit` |
| `checkpoints/best/` | the best validated policy and its report `validation.json` |
| `checkpoints/best/stages/<stage>/` | BEST of each curriculum stage already left |
| `checkpoints/generation.json`, `checkpoints/environment_state/` | curriculum progress, reward weights and start generator of the same update |
| `checkpoints/curriculum-status.json` | what the Studio displays |
| `runtime/` | the compiled libraries and the data of JSBSim, in the copy of `install/release` only |

In the file of an aircraft, the loader refuses missing, unknown or non-finite fields. Two parts are optional: `runtime.centrelineInterceptMeters` (missing means the archived
2 km guidance) and the `deckMotion` of a stage (missing means a fixed deck). Settings of older projects
that no program reads any more (PPO values of `training`, `evaluation.everyUpdates`, `runtime.maxSpeed`...) are accepted and ignored.

## One action, step by step

An action lasts `actionSubsteps` x `physicsDt` = 10 x 0.01 s = 0.1 s.

```mermaid
sequenceDiagram
    participant S as ppokit-run
    participant N as network
    participant E as flight_environment
    participant J as JsbsimAircraft
    participant M as AdvanceMission
    E-->>S: observation
    S->>N: observation
    N-->>S: action (random draw in training, mean in evaluation)
    S->>E: Step(action)
    E->>E: map to controls, latch a held gear request, flaps and brake of the phase, bounds
    loop 10 physics steps, stop at the end of the episode
        E->>E: potentials before, move the deck, filter the controls
        E->>J: advance 0.01 s
        E->>M: aircraft before and after
        M-->>E: rewards, terminated or truncated
    end
    E->>E: correct the potential if a timeout cut the action
    E-->>S: new observation, 7 rewards, end of episode
```

In words:

1. The raw action becomes physical controls around the trim ([flight_policy.hpp](../../Examples/FlightControl3D/RL/Observation/flight_policy.hpp)). A gear request held for 6 decisions is kept until the
   end of the episode. Flaps and brake follow the phase. The rudder is multiplied by 0.4 in flight.
2. The phase is read once, at the start of the action. After a touchdown in the middle of an action, the brake is available at the next action.
3. For each physics step: compute the potentials of the present state, move the deck, filter the controls with
   `alpha = 1 - exp(-0.01 / 0.3)`, advance JSBSim, then apply the mission rules.
4. Potential rewards are discounted by `gamma_sub^k`, `k` being the number of the physics step; the other rewards are simply added.

The mission rules of one physics step ([flight_mission.cpp](../../Examples/FlightControl3D/RL/Environment/flight_mission.cpp)) always run in this order:

1. potentials `Phi(s)` of the state before the step, with the deck where it was;
2. guidance and contact detection on the state after the step; the first contact is recorded;
3. crash; if not, distance and altitude limits; if not, direction cost, gates, touchdown, roll and stop, time limit;
4. potentials `Phi(s')`, zero after a stop, `Path` alone after a crash, then `gamma_sub * Phi(s') - Phi(s)` is added to each channel.

The order matters. `Phi(s)` must be taken before the phase or the gate changes and `Phi(s')` after, otherwise the shaping terms would no longer cancel.

Contacts are checked at each physics step, not at each action, because a hard contact can hit and bounce between two actions. Sink rate, speed and attitude are
taken as the worst of the values before and after the contact: JSBSim may already have stopped the descent in the "after" state.

## One episode

```mermaid
stateDiagram-v2
    [*] --> Approach: airborne start
    [*] --> Rollout: rolling start
    Approach --> Rollout: first safe contact (Touchdown)
    Rollout --> Stopped: all wheels down, 1 m/s or less, for 2 s (Stop)
    Approach --> Crash: unsafe contact, lost or invalid state
    Rollout --> Crash: leaves the surface or breaks a touchdown limit
    Approach --> Timeout: time, distance or altitude limit
    Rollout --> Timeout: time, distance or altitude limit
    Stopped --> [*]: terminated
    Crash --> [*]: terminated
    Timeout --> [*]: truncated
```

`terminated` means that nothing follows: the future is worth zero. `truncated` means that the flight was cut from outside: the critic estimates what would have come next. Mixing the two would teach the agent
that 18 km away is as final as a crash.

The touchdown limits stay active while rolling, because a loaded wheel is a contact in every physics step.

There are two ways to start an episode:

- **Training** uses one continuous random stream. A rolling start is drawn with probability 0.15. Otherwise the side alternates left and right, and the difficulty is
  `level * sqrt(u)`, or `u` for the preview flights (`previewStartShare`, 0.2), which are drawn from the whole scale and do not feed `airborne_stopped`.
- **Evaluation and inference** give a seed and an explicit start. The episode is then fully determined by them, whatever was flown before.

### Crash reasons

A crash report keeps *every* limit that was broken, not only the first one. The viewer shows them in the `Crash` tab.

| Reason | Limit |
|---|---|
| `InvalidState` | JSBSim failed or gave a non-finite value |
| `LandingArea`, `WheelsOutside` | aircraft or a wheel outside the runway plus its 50 m margin, on contact or while rolling |
| `Gear` | gear extension below 0.99 on contact |
| `StructuralContact`, `NoWheelContact` | contact by something else than a wheel |
| `Sink` | more than 4.5 m/s |
| `Speed` | more than 60 m/s relative to the deck |
| `Roll` | more than 12 degrees |
| `PitchLow`, `PitchHigh` | below -5 or above 15 degrees |
| `Heading` | more than 20 degrees from the runway |
| `RouteIncomplete` | contact while gates remain |
| `Lost` | 10 s flown the wrong way in total: the sum of `(1 - cos(angle)) / 2` per second, `angle` being the distance to the commanded direction; or 2 km of the way to the runway lost again, for example beyond a gate or the runway end. The value shown is the larger share of the two limits |
| `Distance`, `Altitude` | beyond 18 km or 5 km; alone they give a timeout, here they only accompany a crash |

The JSBSim models have contact points only at the wheels and apply no ground force through a gear that is not locked. An aircraft without gear would sink through the deck unnoticed. The code therefore reports a
belly contact when the place where a wheel would be reaches the surface.

## Guidance and routes

| Case | Horizontal command | Vertical command |
|---|---|---|
| Far from the runway | join the axis 1200 m ahead, at most 30 degrees from it | line to the aim point, at most 6 degrees up or down |
| Short final | toward the aim point | same |
| Within 300 m of the aim point, and after it | a point of the axis 300 m ahead | line to a point 300 m ahead |
| Below 9 m | unchanged | smooth blend toward a 0.5 m/s contact |
| Circuit gates | toward the gate, at most 20 degrees ahead of the present track | toward the gate height, at most 6 degrees |
| Holding lap | tangent of the straight leg or half circle, plus position error / 500 m | toward the leg height, at most 6 degrees |
| Rolling | axis, 300 m ahead | level |

The look-ahead distance is `clamp(aim - along, 300 m, 1200 m)`.

A gate is passed within 300 m of it, or once its plane is crossed less than 600 m to the side. The second rule avoids a complete turn for a gate missed by little. Height is not checked.

- **Circuit (`downwind`)**: 3 gates at -3 km, -6 km (at 60 % of the side offset) and -7 km on the axis.
- **Holding**: fix at -10 km, two straight legs of 3400 m, 1100 m apart, joined by two half circles of 550 m radius. 11 gates: the fix, 4 per half circle, the end of the outbound leg and the fix again.

The `Path` distance along a route is: distance to the next gate, plus the remaining legs, plus the approach from the last gate. By the triangle inequality, passing a gate can only reduce it. Missing a gate is never rewarded.

## Observations

All values are in [-1, 1]. `SL(r, M)` is `sign(x) * log(1 + |x| / r) / log(1 + M / r)`, limited to [-1, 1]. Source:
[flight_observation.cpp](../../Examples/FlightControl3D/RL/Observation/flight_observation.cpp).

| # | Name | Quantity | Scale |
|---:|---|---|---|
| 0 | `along` | distance after the threshold (negative before it) | SL(100 m, 20 km) |
| 1 | `cross` | offset from the axis, positive right | SL(10 m, 5 km) |
| 2 | `height` | height above the deck | SL(5 m, 2 km) |
| 3 | `glide_path_error` | height minus glide plane | SL(5 m, 500 m) |
| 4 | `runway_remaining` | (length - along) / length | limited; 1 before the threshold |
| 5 | `velocity_forward` | speed along the runway, relative to the deck | / 80 m/s |
| 6 | `velocity_right` | speed to the right | / 20 m/s |
| 7 | `velocity_up` | vertical speed | / 10 m/s |
| 8 | `airspeed_error` | calibrated airspeed minus target | / 10 m/s |
| 9 | `vertical_speed_error` | vertical speed minus target | / 5 m/s |
| 10, 11 | `roll_sin`, `roll_cos` | bank | sine, cosine |
| 12 | `pitch_sin` | pitch | sine |
| 13, 14 | `heading_sin`, `heading_cos` | heading relative to the runway | sine, cosine |
| 15 to 17 | `roll_rate`, `pitch_rate`, `yaw_rate` | rotation rates | / 0.5 rad/s |
| 18 to 20 | `target_direction_body_forward`, `_right`, `_up` | commanded direction in aircraft axes | unit vector |
| 21 to 23 | `velocity_direction_body_forward`, `_right`, `_up` | real direction in aircraft axes, relative to the deck | unit vector |
| 24 | `weight_on_wheels` | a wheel carries weight | 0 or 1 |
| 25 | `rollout` | rolling phase; enables the brake | 0 or 1 |
| 26 | `stop_progress` | time stopped / 2 s | 0 to 1 |
| 27 | `elapsed` | time / 900 s | 0 to 1 |
| 28 | `gear_position` | gear extension, 1 is down and locked | 0 to 1 |
| 29 | `gear_commanded` | gear already requested; disables the gear output | 0 or 1 |
| 30 to 34 | `filtered_elevator`, `_aileron`, `_rudder`, `_throttle`, `_brake` | controls applied after the filter | physical range |

The environment adds a group `airspeed` of three values in m/s: `calibrated_airspeed`, `minimum_airspeed` and `maximum_airspeed`. The critic reads the 37 values other than
`airspeed_error`. The actor also leaves out `cross`, `glide_path_error`, `velocity_right`, `heading_sin` and `heading_cos`, and reads 32. In both, the block `speed_range` (`dynamic_range`, mode `centered`) turns the three airspeed values into one.

The scale of the vertical speed error (5 m/s) is wider than the one of the reward (2 m/s): the network can still see how large an error is after the reward has stopped changing.

## Rewards

Weights come from `reward.weights`. Source: [flight_reward.cpp](../../Examples/FlightControl3D/RL/Rewards/flight_reward.cpp).

| Channel | Weight | Kind | When | Formula before the weight | Range |
|---|---:|---|---|---|---|
| `Path` | 4 | potential | air and ground | air: `1500 / (1500 + d)`; ground: 1 | 0 to 1 |
| `Direction` | 2.012 | running cost | air | `-dt * (1 - cos(angle)) / 2`; at a crash `-max(0, 20 - right)`, `right` being the seconds flown the right way | -dt to 0 per physics step, -20 to 0 at a crash |
| `VerticalSpeed` | 2 | potential | air | `-min(abs(error) / 2 m/s, 1)`; ground: 0 | -1 to 0 |
| `Speed` | 2 | potential | air and ground | air: `-min(abs(error) / 10 m/s, 1)`; ground: `1 - min(v / 52, 1)` | -1 to 0, then 0 to 1 |
| `Touchdown` | 5 | event | first safe contact | area x zone x sink x speed | 0 to 1 |
| `Stop` | 10 | event | confirmed stop | area factor of the touchdown point | 0 to 1 |
| `Crash` | -5 | event | crash | 1 | 1 |

A crash keeps its `Path` potential, and a stop keeps none: see the [guide](README.md#potential-based-shaping-and-why-it-is-safe).

`d` is the distance to the aim point; after the aim point only the side offset and the height count.

| Touchdown factor | Value |
|---|---|
| area | 1 on the 3600 x 120 m runway, falling to 0 at the end of the 50 m margin |
| zone | 1 up to 900 m after the threshold, falling to 0 at 1800 m |
| sink | `1 - (sink / 4.5)^2`: a firm contact keeps most of the reward, one near the limit almost nothing |
| speed | 1 up to 52 m/s, falling to 0.5 at 60 m/s |

A potential channel contributes `gamma_sub * Phi(s') - Phi(s)` per physics step, with `gamma_sub = gamma^(1/10)`. If a timeout cuts an action after `n` physics steps, `(gamma - gamma_sub^n) * Phi(s_end)` is added, because PPO
always discounts a full action by `gamma`.

A weight can be changed in the Studio during a run. All seven weights are checked first and applied together, or not at all.

## Starts and curriculum

The scale has 13 levels, 0 to 12, and difficulty = level / 12. Levels 0 to 5 interpolate the approach. From 5 to 12, each unit interval is one stage of
`training.startScale.stages`.

| Approach | Level 0 | Level 5 |
|---|---|---|
| Distance | 1.5 to 3 km | 7 to 14 km |
| Bearing from the axis | 0 | 2.5 to 12 degrees |
| Heading from the runway heading | 0 | -20 to 20 degrees |
| Height from the glide plane | 0 | -60 to 60 m |

Every airborne start also has small random differences, at all levels: 2 m/s in speed, 5 degrees in bank and 3 degrees in pitch. Approaches add 1.5 degrees in slope.

| Stage | Kind | Start | Route | Gear up |
|---|---|---|---|---:|
| `offset` | approach | 7 to 9 km, bearing 8 to 12 degrees, heading -30 to 60 degrees (positive turns toward the axis), -40 to 60 m from the plane | none | 0 % |
| `high-far` | approach | 12 to 17 km, bearing 0 to 12, heading -45 to 45, 150 to 500 m above the plane | none | 50 % |
| `downwind` | pattern | -1.5 to 1.5 km along, 2 to 3 km to the side, opposite heading within 15, height 250 to 350 m | 3 gates | 50 % |
| `holding` | holding | -14.5 to -12.5 km along, 0 to 1.5 km to the side, heading within 30, height 550 to 650 m | 11 gates | 50 % |
| `swell` | approach | 7 to 9 km, bearing 0 to 12, heading within 30, -30 to 60 m from the plane; heave 0.6 m, period 9 s | none | 50 % |
| `moving-deck` | approach | same as `swell`, and the deck advances at 6 m/s | none | 50 % |
| `runway-heading-offset` | approach | 3 to 7 km, on the axis and the plane, heading 0 to 10 degrees off, both sides | none | 0 % |

**Moving deck.** The deck stays level. It moves along its heading (15 m/s at most) and heaves as a sine wave (amplitude 3 m at most, period 4 to 30 s, never below the sea). Its pose is updated at every physics step in the rules and in the ground seen by
JSBSim, which therefore computes tyres and struts relative to it. The phase of the wave is drawn last, only when there is a wave, so stages without swell keep their random numbers.

**Promotion.** `source: episode`, metric `airborne_stopped`, window of 60, threshold 0.85, all the aircraft together. A rolling start or a preview gives no value. The window restarts empty after each decision. The last stage has
`auto_advance: false`.

**Progress** (stage, window, start generator) is saved with each checkpoint and restored with it. If `curriculum.json` has changed, resuming is refused; `train --restart-curriculum` keeps the trained
agent and starts the changed plan at the stage reached. `train --no-curriculum` trains on the full task.

**Evaluation plan.** The aircraft fly in turn, and each follows the same plan. Its first `round(0.15 * N)` episodes (at most `N - 1`) start on the runway. Airborne episode `k` of `n` uses `difficulty = maximum * (k + 1) / n`, so the hardest start of the level is always included. `ppokit-run play`
always plays this plan on the full task.

## Metrics

| Metric of `task.json` | Meaning |
|---|---|
| `stopped` | the success |
| `touched_down` | a safe contact happened (also 1 for a rolling start) |
| `crashed` | |
| `timed_out` | cut by the time, distance **or** altitude limit |
| `stop_m`, `touchdown_m` | metres after the threshold; empty when it did not happen; `touchdown_m` is 0 for a rolling start |
| `difficulty` | maximum difficulty of the campaign, not of this episode |
| `airborne_stopped` | `stopped`, only for an airborne start that is not a preview; used by the curriculum |
| `c172_stopped`, `t6_stopped`, `pc7_stopped`, `a4_stopped`, `t37_stopped`, `ov10_stopped` | `stopped`, only for this aircraft |
| `airspeed_error` | mean error to the target speed in flight, 10 m/s at most for one decision |
| `in_limits` | never below the stall speed nor above the maximum speed of the moment |

A suite reads them as `stopped.rate` or `stop_m.mean`. Do not confuse `stopped.rate` with the built-in `success_rate` of PPOStudio, which counts episodes that *terminated*, crashes included.
The mean touchdown distance of a campaign includes the zeros of the rolling starts.

## Constants

Values in the code. The rest is in `config/`.

| Name | Value | File | Why |
|---|---|---|---|
| `ObservationSize` | 35 | `Simulation/flight_types.hpp` | number of inputs, part of the contract |
| `GearRequestDecisions` | 6 | `RL/Observation/flight_policy.hpp` | 0.6 s: a request by chance does not lower the gear |
| `ContinuousActions` | 5 | `Simulation/flight_types.hpp` | elevator, aileron, rudder, throttle, brake |
| `MaximumGates` | 11 | `Simulation/flight_types.hpp` | fixed capacity, no allocation in the step; one holding lap needs 11 |
| `HoldingTurnSegments` | 4 | `Simulation/flight_types.hpp` | gates per half circle, one every 45 degrees |
| `CentrelineLookaheadMeters` | 300 m | `Simulation/flight_guidance.hpp` | gentle correction near the runway |
| `InterceptLookaheadMeters` | 1200 m | `Simulation/flight_guidance.hpp` | aligned well before the threshold; 2000 m in the archived profile |
| `MaximumInterceptAngleDegrees` | 30 | `Simulation/flight_guidance.hpp` | bounded angle toward the axis |
| `MaximumGateLeadDegrees` | 20 | `Simulation/flight_guidance.hpp` | keeps a turn cheaper than a crash, yet tight enough to reach the next gate |
| `GateRadiusMeters`, `GateCorridorMeters` | 300 m, 600 m | `Simulation/flight_guidance.hpp` | when a gate is passed |
| `HoldingCaptureMeters` | 500 m | `Simulation/flight_guidance.cpp` | an error of this size gives a 45-degree correction |
| `MaximumPathAngleDegrees` | 6 | `Simulation/flight_guidance.cpp` | twice the glide slope |
| `MaximumContactSinkMps` | 0.5 m/s | `Simulation/flight_guidance.cpp` | gentle contact, but not zero |
| `ContactSinkFractionOfLimit` | 0.5 | `Simulation/flight_guidance.cpp` | margin if a scenario has a very low sink limit |
| `FlareSpeedReachedAlongMeters` | -2000 m | `Simulation/flight_guidance.cpp` | flare speed is reached 2 km before the threshold |
| `DecelerationLengthMeters` | 700 m | `Simulation/flight_guidance.cpp` | smooth deceleration from -2.7 to -2 km |
| `PatternDownwindEndAlongMeters`, `PatternBaseAlongMeters`, `PatternFinalAlongMeters` | -3, -6, -7 km | `Simulation/flight_config.hpp` | circuit gates; the last is far enough to remove the side offset |
| `ApproachSpeedStallFactor` | 1.3 | `Simulation/flight_aircraft_performance.hpp` | reserve above the stall speed |
| `SupportedAircraft` | 6 aircraft | `Simulation/flight_aircraft_performance.hpp` | mass, wing, lift and speed limits, with their sources |
| `MaximumWrongWaySeconds` | 10 s | `Simulation/flight_landing.hpp` | ends a flight that left its route; a good flight stays near 1 s |
| `MaximumSetbackMeters` | 2000 m | `Simulation/flight_landing.hpp` | ends a flight that leaves its route without turning its back on the command |
| `VerticalSpeedErrorScaleMps` | 2 m/s | `RL/Rewards/flight_reward.hpp` | the potential saturates there |
| `AirspeedErrorScaleMps` | 10 m/s | `RL/Rewards/flight_reward.hpp` | the potential saturates there |
| `TouchdownZoneLengthMeters` | 900 m | `RL/Rewards/flight_reward.hpp` | length of the standard (ICAO) touchdown zone |
| `MaximumSpeedPenaltyFraction` | 0.5 | `RL/Rewards/flight_reward.cpp` | largest loss for a fast touchdown |
| `StrutCompressionMeters` | 0.001 m | `RL/Environment/flight_environment.cpp` | a rolling start really touches; height 0 would be ambiguous |
| `InitialWheelClearanceMeters` | 2.5 m | `Simulation/flight_spawn.cpp` | height of a rolling start before it is lowered onto its wheels |
| `ContractVersion` | 9 | `Simulation/flight_config.cpp` | meaning of inputs, outputs, guidance and rewards |
| `FeetToMeters`, `KnotsToMetersPerSecond` | 0.3048, 1852/3600 | `Simulation/flight_types.hpp`, `Simulation/jsbsim_aircraft.cpp` | JSBSim works in feet and knots |

## I want to change X

After any change, run the tests of the last column (`ctest --test-dir build/release -C Release -R FlightControl --output-on-failure`). They check the rules. Only an evaluation on other seeds
shows whether the agent still flies.

| I want to change | Where | What it implies | Tests |
|---|---|---|---|
| A reward weight | `reward.weights` in `config/<aircraft>.json`, or live in the Studio | the contract string is the same, so checkpoints still load; train more and validate again | `reward`, `core` (`RewardBalance`) |
| A reward formula | `RL/Rewards/flight_reward.cpp` | new meaning: raise `ContractVersion` and update `contract` in `task.json` | `reward`, `simulator` (`ActionLevelPotential`) |
| A reward channel | `Reward` and `RewardNames` in `Simulation/flight_types.hpp`, `task.json`, scenarios, world row, viewer | read the reward rules of [AGENTS.md](../../AGENTS.md) first | `task_layout`, `reward`, `visualiser` |
| An input | `RL/Observation/flight_observation.*`, `task.json` | the network has another shape: train from zero, raise `ContractVersion` | `core` (`ObservationConditioning`), `task_layout` |
| Action to controls | `RL/Observation/flight_policy.hpp` | the same outputs mean something else: raise `ContractVersion` | `simulator`, `task_layout` |
| The guidance | `Simulation/flight_guidance.cpp` | raise `ContractVersion` | `core` (`AimPointOnRunway`, `ApproachDirection`, `FlareTrajectory`, `RouteGuidance`, `HoldingGuidance`) |
| Landing limits | `mission` in `config/<aircraft>.json` | easier or harder game; validate again | `core` (`Landing`, `CrashDiagnostics`) |
| Crash rules | `DiagnoseCrash` in `Simulation/flight_landing.cpp` | the end of the episode and the crash panel both come from it | `core`, `simulator` |
| A start area | `training.startScale` in `config/<aircraft>.json`, the same for all | every corner must be landable | `core` (`Spawns`, `StageStarts`, `StartScaleFeasibility`) |
| A new last stage | the same, plus one stage in `curriculum.json` | one curriculum stage per level; move `auto_advance: false` to the new last one; resume with `--restart-curriculum` | `core`, `visualiser` |
| When a level is passed | `promotion` in `curriculum.json` | resume with `--restart-curriculum` | `visualiser` |
| PPO | `training.json` | the shaping follows `ppo.gamma` | `core` (`LearnerDiscount`) for `gamma`; for the rest, only an evaluation tells |
| The network | `network.json` | old checkpoints no longer fit; train from zero | published models |
| JSBSim access | `Simulation/jsbsim_aircraft.cpp` | units, axes and signs | `simulator` |
| A new aircraft | its data in `Simulation/flight_aircraft_performance.hpp`, its model in [cmake/JSBSim.cmake](../../cmake/JSBSim.cmake), a file in `config/`, a metric in `task.json` and `fleet_environment.hpp` | `flight_trim` gives its neutral controls; check that its model may fly in parallel (see `ParallelInstances`). Train from zero | `simulator`, `fleet`, `task_layout` |
| The display | `RL/Visualiser/flight_visualiser.cpp` | read only | `visualiser` |

The trim of a scenario is printed by `flight_trim`, which `cmake --build build/release` compiles. From the root of the
repository (Linux shown):

```sh
build/release/Examples/FlightControl3D/flight_trim \
  --project Examples/FlightControl3D/projects/Fleet --scenario pc7.json
```

Copy the converged `elevator` and `throttle` of the line at -3 degrees (the descent of the approach) into `initial.elevatorTrim` and `initial.throttle`. For an aircraft where the `jsbsim` line does not converge, use the `flight` line.

**What the contract protects.** `ppokit-run` refuses a policy whose contract string differs. The string contains the six aircraft, `ContractVersion` and the centreline profile. It does *not* contain the limits, the trim or the weights of the scenario: if you change those,
nothing stops an old policy from flying in a game it does not know.

## CI

| Workflow | Starts when | Does |
|---|---|---|
| [flight-control.yml](../../.github/workflows/flight-control.yml) | a pull request touches the example, its build or its dependencies; by hand | builds Debug and Release on Linux and Windows, runs CTest and the Python checks |
| [flight-control-training.yml](../../.github/workflows/flight-control-training.yml) | by hand, or the label `flight-curriculum` on a pull request | trains the network of the six aircraft |

A green test workflow says that the code follows its rules. It says nothing about learning.

### Run a training campaign

1. Open the workflow *FlightControl3D Landing Training* in GitHub Actions and choose the branch.
2. Choose the inputs:

   | Input | Default | Use |
   |---|---|---|
   | `additional_updates` | 10 | updates between two validations |
   | `max_additional_updates` | 1000 | budget of this run |
   | `resume_run_id` | empty | continue the checkpoints of an earlier run |
   | `from_scratch` | off | ignore the checkpoint of the repository and start at update 0; not with `resume_run_id` |
   | `confirm_only` | off | do not train, only play the 600 confirmation flights on the latest policy of `resume_run_id` |
   | `random_seed` | off | draw a new environment seed; off, two runs of the same code can be compared |

3. The job works on a copy of the project. Without `from_scratch` or `resume_run_id`, it starts from the versioned checkpoint. It trains until a validation passes on the full task, the update budget is used, or 16 800 s have passed.
4. If a validation reached the goal, the confirmation suite plays 100 other flights of each aircraft. After a training it only reports; a failure gives a warning. With `confirm_only`, it is the verdict of the job.
5. Read the job summary, then the log. Exit code 3 means that the campaign ran but did not succeed.
6. The artifact `flight-control-training` keeps checkpoints and logs for 30 days. To continue, start again with this run number in `resume_run_id`.

The run does not change the repository. To publish a new model, copy its checkpoints into the project of the repository in a separate pull request and check them with the confirmation suite.

## Glossary

| Term | Meaning |
|---|---|
| Actor | the network that chooses the action |
| Advantage | how much better an action turned out than the critic expected |
| Aim point | where the glide plane meets the runway, about 286 m after the threshold |
| Along, cross, height | position in runway axes: along the runway from the threshold, to the right of the axis, above the deck |
| BEST | policy of the best validation campaign that passed |
| Bootstrap | use the critic to estimate what follows a flight that was cut |
| Contract | name of the aircraft and of the meaning of inputs and outputs a policy was trained with |
| Critic | the network that predicts the reward still to come |
| Difficulty | position on the start ladder, 0 to 1; 1 is the full task |
| Gate (route) | a point to pass before the approach |
| Gate (evaluation) | a condition to pass, for instance `t6_stopped.rate >= 0.95` |
| Glide plane | line descending at 3 degrees toward the aim point |
| Goal | extra condition that ends a training: the campaign was on the full task |
| LATEST | the checkpoint the next training resumes |
| Potential | height `Phi(s)` given to a situation; the reward is its change |
| Rollout | two meanings: the ground roll after the touchdown (in this code), or the actions collected for one update (in PPO) |
| Seed | number that fixes all random draws of an episode or a run |
| Shaping | extra reward that guides without changing the goal |
| Stage | one step of `curriculum.json`: a level and its promotion rule |
| Substep | one physics step of 0.01 s |
| Termination, truncation | the task ended; the flight was cut by a limit |
| Threshold | the beginning of the runway |
| Trim | controls that keep a steady flight without correction |
| Update | one cycle of collecting flights and training on them |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
