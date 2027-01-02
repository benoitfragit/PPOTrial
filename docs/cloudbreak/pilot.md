# The Cloudbreak pilot: PPO that flies a jet

The pilot is a small neural network that holds the stick, the rudder and the throttle of a jet.
Someone else says where to go; the pilot gets the aircraft there and keeps it in the air.

[![The pilot following heading, climb and speed goals](../images/cloudbreak/pilot-goals.gif)](../videos/cloudbreak-pilot-goals.mp4)

*What to look at: each time a goal changes, the aircraft banks, climbs or accelerates, then settles
on the new goal and stays there. Click the picture for the video.*

This page covers the pilot only. The [overview](README.md) shows how the parts fit together, and
[the copilot](copilot.md) is the second network, the one that decides where to go.

## Contents

- [The idea](#the-idea)
- [The goal it receives](#the-goal-it-receives)
- [PPO in simple words](#ppo-in-simple-words)
- [What the pilot sees](#what-the-pilot-sees)
- [Frames: local horizon and mission plane](#frames-local-horizon-and-mission-plane)
- [What the pilot does](#what-the-pilot-does)
- [What the pilot is paid for](#what-the-pilot-is-paid-for)
- [How an episode ends](#how-an-episode-ends)
- [Training settings](#training-settings)
- [The course: 16 stages](#the-course-16-stages)
- [How a flight is judged](#how-a-flight-is-judged)
- [Checking the course before training](#checking-the-course-before-training)
- [Results](#results)
- [How the copilot uses it](#how-the-copilot-uses-it)
- [Limits](#limits)

## The idea

Think of an arcade flight game played by two people. One reads the map and says "turn left, climb a
little, faster". The other has both hands on the controls and does it. The second player does not
need to know why. That player is the pilot.

Cloudbreak did not start that way. A single network had to learn tactics and the flying of a
simulated jet from the same reward. When an episode went wrong, nothing told whether the plan was bad
or the hands were clumsy: a fault in one hid the other (decision 120). So the work was split in two:

| | Pilot | Copilot |
|---|---|---|
| Question it answers | How do I move the controls to reach this goal? | Where should each aircraft go, and when should it launch? |
| Algorithm | PPO, one agent | MAPPO, a team of agents |
| Decisions per second | 10 | 2 |
| Project | [`CloudbreakPilot`](../../Examples/Cloudbreak/projects/CloudbreakPilot/task.json) | [`Cloudbreak`](../../Examples/Cloudbreak/projects/Cloudbreak/task.json) |
| Contract | `cloudbreak-pilot@3` | `cloudbreak@9` |

The two have separate networks, settings and saved models. No training signal passes from one to the
other. The pilot learns first, then it is frozen, and the copilot learns on top of it.

"Decisions 1 to 187" on this page are entries of the project's
[decision journal](journal.md) (in French).

## The goal it receives

A goal is three numbers, the structure `FlightGoal` of
[`state.hpp`](../../Examples/Cloudbreak/Simulation/Game/state.hpp):

```text
heading      the direction to fly, in radians
climbAngle   how steeply to go up or down, in radians
airspeed     how fast to fly, in metres per second
```

A goal says nothing about stick or rudder. It means the same thing for the learned pilot and for the
hand-written one.

## PPO in simple words

PPO (Proximal Policy Optimization) learns by playing, keeping what went better than expected, and
changing a little at a time. Two networks work together.

- The **actor** plays. It reads the situation and gives, for each control, a middle value and a
  spread. During training the real action is drawn at random around the middle, so the pilot tries
  things. When it is judged or used, it plays the middle value.
- The **critic** predicts. It looks at the same situation and guesses how much reward is still to
  come.

One training update then goes like this:

1. **Play.** 16 aircraft fly 2048 decisions each, with the actor as it is now.
2. **Compare.** For each decision, was the outcome better or worse than the critic expected? That
   difference is the *advantage*.
3. **Adjust.** Actions with a positive advantage become more likely, the others less likely.
4. **Hold back.** The change is limited, because the data was collected by the old actor and says
   little about a very different one.
5. **Correct the critic** with the rewards really received, and start again.

In formulas, with `V` the critic's prediction and `r` the reward of a step:

```text
surprise(t)   = r(t) + gamma * V(t+1) - V(t)
advantage(t)  = surprise(t) + gamma * lambda * advantage(t+1)

ratio         = probability of the action now / probability when it was played
gain          = min( ratio * advantage,  clamp(ratio, 1 - clip, 1 + clip) * advantage )
```

`gamma` says how much a later reward counts. `lambda` says how far a surprise is shared with the
decisions before it. `clip` is the "change a little" limit: once an action has become 20 % more
likely (or less likely, if it was a bad one), going further brings no extra gain. Without that limit, one lucky flight could rewrite the whole pilot.

An arcade example: in a racing game you take a corner a little earlier than usual and finish the lap
faster than you expected. You will take it a little earlier next time. You do not decide, from one
lap, to always turn as early as possible.

The PPO engine is PPOKit, from PPOStudio v2.12.0. Cloudbreak uses it as it is and supplies the game,
the observation, the rewards and the course.

## What the pilot sees

The pilot reads 31 numbers, written by
[`pilot_observation.cpp`](../../Examples/Cloudbreak/RL/Pilot/pilot_observation.cpp).

| Group | Count | Content | Why it is there |
|---|---:|---|---|
| Flight | 13 | airspeed, altitude, angle of attack, sideslip, load factor, three turn rates, bank and pitch (sine and cosine), climb angle | the state of the aircraft |
| Controls | 4 | pitch, roll, yaw and throttle as they are now | the controls follow an action with a 0.2 s filter; without them the pilot could not tell a control still moving from one that has arrived |
| Goal | 6 | heading error (sine and cosine), climb error, airspeed error, climb goal, airspeed goal | what is left to do |
| Navigation | 2 | margin above the floor, margin below the ceiling | the only two limits it must respect itself |
| Directions | 6 | direction of the goal and of the velocity, both seen from the cockpit | which way to pull when the aircraft is banked |

Two choices deserve a word.

**The goal is given twice, on purpose.** The errors are the very quantities the rewards measure. The
directions say where the goal is relative to the nose and wings. In a steep bank, "20 degrees to the
right" is reached by pulling, not by rolling further; the directions show that immediately
(decision 136).

**The heading itself is not given, only the heading error.** Flying north or flying east is the same
job, so the pilot does not have to learn it once per compass direction.

### Why everything is local

The pilot does not know where it is on the map. This is the most important lesson of its history
(decision 171).

Positions in the game live on a flat plane that touches the Earth at the centre of the arena. The
flight simulator, JSBSim, measures attitude against the real, curved horizon under the aircraft. An
earlier pilot was given a mix of both. The further it flew from the centre, the more its instruments
disagreed: level flight read as a descent of 0.31° at 35 km, 0.63° at 70 km and 0.95° at 106 km. The
height was wrong too, by up to 880 m at 106 km.

It was also given its distance to the arena walls. It learned to move the throttle according to that
distance: a habit tied to a place on the map, with no use for flying.

So both were removed. Climb, speed and height are now read in the aircraft's own horizon, and no wall
and no position are given. The same flight produces the same 31 numbers at the centre and 500 km away
([`observation_tests.cpp`](../../Examples/Cloudbreak/tests/observation_tests.cpp),
[`pilot_course_tests.cpp`](../../Examples/Cloudbreak/tests/pilot_course_tests.cpp)). Staying inside
the arena is the copilot's job.

## Frames: local horizon and mission plane

This table is the reference for both networks and for the game.

| Quantity | Frame | Field of `AircraftState` |
|---|---|---|
| Place of aircraft, missiles, racetracks, zones, objectives | plane tangent to the Earth at the mission origin (45° N, 2° E); north, east, up; metres | `position` |
| Altitude: floor and ceiling rules, trims, starts, band reward, observations | above sea level, like the atmosphere of JSBSim | `altitude` |
| Attitude: bank, pitch, heading | the aircraft's local horizon | `attitude` |
| Velocity for climb angle, vertical speed and track heading | the aircraft's local horizon (north, east, up) | `localVelocity` |
| Velocity for geometry between objects: relative speeds, missiles | mission plane | `velocity`, which is `localVelocity` turned by the local axes |
| Nose of the aircraft for lock cones and launches | mission plane | `WorldNose(state)` |
| Body axes | forward, right, up | `Rotation(attitude)` |

At a distance `d` from the centre, with `R` the radius of the Earth, the two frames differ by:

| Difference | Formula | 35 km | 70 km | 106 km |
|---|---|---:|---:|---:|
| Vertical direction | `d / R` | 0.31° | 0.63° | 0.95° |
| Height | `d * d / (2 * R)` | 96 m | 385 m | 880 m |

The heading differs too, by up to `d * tan(45°) / R` towards the east or west, and not at all towards
the north or south.

Two rules follow. To reach a *point* of the mission plane (a place in formation, a racetrack), the
flight laws compare heights in that plane (`ClimbTowardsPoint`). To reach an *altitude*, they use the
altitude above sea level (`ClimbTowards`). Both are in
[`flight_laws.cpp`](../../Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.cpp).

## What the pilot does

It gives four numbers between -1 and 1, ten times per second: pitch, roll, yaw and power.

**Zero means "fly level".** The game adds each action to the trim of the aircraft, the control
positions that hold it level at that altitude. A new pilot that outputs about zero therefore flies
straight, and learning starts from an aircraft that is still in the air.

Before an action reaches the aircraft, `PilotControls` in
[`goal_pilot.cpp`](../../Examples/Cloudbreak/RL/Pilot/goal_pilot.cpp) applies two limits:

- **Rudder**: the yaw action is multiplied by 0.4, the same share as the airborne rudder of the
  FlightControl3D example.
- **Bank**: past 78° (1.36 rad), the roll action is forced back towards level, in proportion to the
  excess, with the roll gain of the hand-written pilot. Without it, a tight descending turn could become a spiral the pilot
  did not recover from: 12 % of the aircraft were lost that way on the simplest patrol (decision 168).

The same function runs on the training course and in a match. If it ran in one only, the pilot would
learn on one aircraft and play on another.

## What the pilot is paid for

There are four rewards, computed in
[`pilot_course.cpp`](../../Examples/Cloudbreak/RL/Pilot/pilot_course.cpp).

| Reward | Weight | What it measures | Tolerance |
|---|---:|---|---:|
| `Direction` | 0.05 | heading error | 5° |
| `Climb` | 0.05 | climb angle error | 2° |
| `Speed` | 0.05 | airspeed error | 17.5 m/s |
| `Loss` | 1 | -1, once, when the aircraft is lost | |

The first three share one formula, paid at each 0.1 s step:

```text
reward = weight * tolerance / (tolerance + |error|) * 0.1
```

Exactly on the goal the fraction is 1. At the tolerance it is one half. Far away it is small but never
flat, so getting closer always pays a little more. Take `Direction`:

| Heading error | 0° | 5° | 20° | 90° |
|---|---:|---:|---:|---:|
| Fraction paid | 1.00 | 0.50 | 0.20 | 0.05 |

### Why this shape

- **A cosine of the error** was tried. It is almost flat near zero, so the last degrees earned nothing
  and the pilot was still 40° off after 150 updates.
- **A potential alone**, which pays only for getting closer, gave no reason to *stay* on the goal.
  After 130 updates the pilot was 10° off in climb and 21 m/s off in speed (decision 136).
- **The three are added, not multiplied.** With a product, a large error on one axis would hide any
  progress on the other two.

### Why such small weights

The first weights were 2, which made an episode worth about 250. The pilot project does not normalise
the critic's targets, and its critic could not fit numbers that large: it explained none of the
variation in the returns (the share of the ups and downs of the score that the critic predicts). Its guesses were useless, so the advantages were noise, and the `speed`
stage stayed stuck 12.5 m/s away from the goal.

With 0.05, an episode is worth a few units to a few tens. The critic then explained 88 % of the
variation, and the first stage was passed in 40 updates (decision 136). What matters is the *scale* of the
rewards, not only their proportions.

### Why there is no other reward

There is no price for moving the controls hard or for leaving a comfortable envelope. Those existed
once and were removed (decision 136). A lost aircraft pays `Loss`, and it also gives up everything it
would have earned in the rest of the episode.

## How an episode ends

| End | What the learner is told | Why |
|---|---|---|
| The aircraft is lost (floor, ceiling, invalid flight) | *terminated*: nothing comes after | the flight is really over |
| The time is up | *truncated*: the flight would have gone on | the pilot has no clock in its observation and has done nothing wrong; the critic's guess stands in for the rest |

If the time limit counted as a real end, the critic would see identical situations sometimes followed
by a hundred seconds of reward and sometimes by nothing, with no way to tell which. The copilot does the
opposite, for a good reason explained on [its page](copilot.md#how-an-episode-ends).

## Training settings

From [`training.json`](../../Examples/Cloudbreak/projects/CloudbreakPilot/training.json) and
[`network.json`](../../Examples/Cloudbreak/projects/CloudbreakPilot/network.json).

| Setting | Value | Meaning |
|---|---:|---|
| `gamma` | 0.999 | a reward 100 s later still counts for about a third |
| `lambda` | 0.98 | how far a surprise is shared with earlier decisions |
| `environments` | 16 | aircraft flying at the same time |
| `rollout_steps` | 32768 | decisions per update, 2048 per aircraft (205 s of flight) |
| `minibatch`, `epochs` | 4096, 4 | each decision is studied 4 times, in groups of 4096 |
| learning rates | 0.0003 | for the actor and for the critic |
| `clip` | 0.2 | the "change a little" limit |
| `target_kl` | 0.02 | a second limit: when the actor has already moved too far, its next steps are skipped |
| `entropy_coefficient` | 0.002 | a small bonus for keeping some randomness |
| `initial_log_std` | -2, kept in [-3.5, -1] | the spread of the actions starts at 0.14 |
| `seed` | 42 | |

The actor is 31 inputs, two layers of 128 `tanh` units, then the four controls. The critic is a
separate network of the same shape with one output.

**Why `gamma` is so high.** An earlier value of 0.99 looks about 10 s ahead. The pilot found that
rolling upside down turned it faster, and it hit the floor 9 s later: the crash was almost out of its
sight (decision 129). At 0.999 it looks about 100 s ahead. The network, `gamma`, `lambda` and the
exploration settings come from [FlightControl3D](../flightcontrol3d/README.md), where they had already
worked (decision 136).

The environment refuses to load if `gamma` differs between `training.json` and
[`pilot.json`](../../Examples/Cloudbreak/projects/CloudbreakPilot/config/pilot.json) (decision 133),
so nobody can change one and forget the other.

## The course: 16 stages

A curriculum is what a game does with its levels: first a straight road, then corners, then traffic.
Each stage below is a kind of goal, and the pilot moves on when it passes the exam of the stage.

Every flight starts at the centre of the arena, at an altitude of 2600 to 3800 m, and is free: no side walls,
only a floor at 600 m and a ceiling at 8000 m. The stages are in
[`curriculum.json`](../../Examples/Cloudbreak/projects/CloudbreakPilot/curriculum.json).

| # | Stage | What changes | Goal held for | Heading change up to | Climb up to | Airspeed (m/s) | Episode | Share of time on goal required |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `level` | nothing | 20-30 s | | | 330 | 40 s | 0.90 |
| 2 | `speed` | speed | 10-15 s | | | 262-450 | 150 s | 0.90 |
| 3 | `climb` | climb | 10-15 s | | 6° | 330 | 60 s | 0.85 |
| 4 | `heading-45` | heading | 45-60 s | 45° | | 330 | 150 s | 0.60 |
| 5 | `heading` | heading | 45-60 s | 90° | | 330 | 210 s | 0.60 |
| 6 | `heading-340` | heading at one speed | 45-60 s | 90° | | 340 | 180 s | 0.60 |
| 7 | `heading-350` | same | 45-60 s | 90° | | 350 | 180 s | 0.60 |
| 8 | `heading-360` | same | 45-60 s | 90° | | 360 | 180 s | 0.60 |
| 9 | `heading-380` | same | 45-60 s | 90° | | 380 | 180 s | 0.60 |
| 10 | `heading-400` | same | 45-60 s | 90° | | 400 | 180 s | 0.60 |
| 11 | `heading-420` | same | 45-60 s | 90° | | 420 | 180 s | 0.60 |
| 12 | `heading-fast` | heading and speed | 45-60 s | 90° | | 360-420 | 270 s | 0.60 |
| 13 | `combined` | all three | 8-12 s | 90° | 4° | 298-420 | 330 s | 0.45 |
| 14 | `waypoints` | points to fly to, and speed | 15-25 s | 90° | 6° | 298-420 | 158 s | keep flying |
| 15 | `varied` | all three, wide | 4-10 s | 180° | 8° | 280-438 | 120 s | keep flying |
| 16 | `cadence` | all three, very often | 0.2-2 s | 45° | 8° | 280-438 | 120 s | keep flying |

The stages at 330 m/s ask for no speed of their own: the goal is the speed of the start, the trim speed of the
`jet`.

The steps are the result of failures:

- **Heading goals are held for 45 to 60 s.** With 10 to 15 s, a pilot that ignored the goal and flew
  straight still collected 93 % of what the reference pilot earned. Turning was hardly worth learning,
  and the stage stayed blocked from update 330 to 1222 (decision 169).
- **One stage per speed, from 340 to 420 m/s.** An earlier pilot turned perfectly at its
  starting speed, 330 m/s, but succeeded 85, 77, 58, 46, 31 and 4 % of the time
  at the six speeds. Asking for all the speeds at once
  also made it forget what it knew (decision 170).
- **`cadence` is the copilot's rhythm.** Its goals change long before they are reached, as the
  copilot's do (decision 131). They stay within 45°, because half-turns asked at that rhythm lost 85 %
  of the aircraft and the copilot cannot ask for them (decision 139).
- **The last three stages only ask to keep the aircraft flying.** Even the hand-written pilot cannot
  stay on such goals, so no honest pass mark exists for the time on goal. It is still measured.

If the aircraft goes below 1400 m or above 7200 m, the course replaces the climb goal with one that
brings it back, at the steepest angle the stage asks for. In a stage without climbs the new goal is to fly
level. A pilot that obeys its goals is therefore never led into the floor by them.

### Practising old stages

A network that studies one thing forgets the others. So training runs in blocks of 10 updates, shared
between the current stage and earlier ones (`rehearsal_weights`). From `heading-340` on, 22 blocks out
of 40, or 55 %, go to the current stage. The rest goes to earlier stages: speed, plain turns, level
flight and climb always keep a share.

## How a flight is judged

A jet needs time to turn. It would be unfair to count the turn as an error, so each goal has a
**settling time** during which nothing is measured:

```text
settling = 25 s  +  turn asked / 1.5 degrees per second  +  speed change / 2.1 m/s per second
```

A 90° turn at constant speed is given 25 + 60 = 85 s. After that, a step counts as *on goal* when all
three errors are within their tolerance. In most stages the goal is held for its full time after the
settling; in `cadence` the goals change without waiting.

```text
tracking = steps on goal / steps measured
success  = aircraft not lost  and  tracking >= share required by the stage
```

An episode with nothing measured has a tracking of 0, so it can never pass a stage that requires some.
Only this *judgement* waits: the rewards are paid during the turn as well.

![One episode: the goals asked and the pilot's answer](../images/cloudbreak/pilot-response.png)

*What to look at: the goal is a staircase, the answer a slope that joins it. The slope is what the
settling time allows for. The aircraft then stays inside the tolerance, often a little beside the goal:
the rule asks for no more.*

Three suites of flights use this rule, always with the middle action and no randomness:

| Suite | Flights | Used for |
|---|---:|---|
| `validation` | 26 | every 10 updates: moving to the next stage and choosing the best model |
| `rappel` | 26 | checking that passed stages are not forgotten |
| `confirmation` | 100 | the final word, on flights used neither for training nor for choosing |

To leave a stage, the pilot must keep at least 96 % of the aircraft **and** succeed in at least 92 % of
the flights. The saved BEST model is the one with the best tracking, then the fewest losses.

## Checking the course before training

A stage nobody can pass wastes hours of training. So every stage is first flown by a hand-written
pilot, the **reference** (`FlyTowards`, in
[`flight_laws.cpp`](../../Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.cpp)):

```text
bank wanted = 1.5 * heading error, at most 78 degrees
roll        = 2.0 * (bank wanted - bank) - 0.5 * roll rate
pitch       = 6.0 * climb error - 1.0 * pitch rate, at most 0.6
yaw         = 0
power       = 0.1 * speed error
```

It is simple and has no memory, and it also flies the scripted Reds. The tool
[`cloudbreak_pilot_audit`](../../Examples/Cloudbreak/Tools/cloudbreak_pilot_audit.cpp) flies it on the
course next to four bad pilots: one that does nothing, one that is too soft, one that always pushes the
controls to the end, and one that shakes. Two things are checked:

1. the reference passes the stage, so the stage is possible;
2. the reference earns more than the bad pilots, so the reward points the right way.

From the root of the repository, after a complete build and an installation (Linux shown). The tool runs for a few minutes:

```sh
build/release/Examples/Cloudbreak/cloudbreak_pilot_audit \
  --project install/release/Examples/Cloudbreak/projects/CloudbreakPilot --stage heading --suite confirmation
```

It plays exactly the flights the training exam plays. The reference never loses an aircraft. It earns
the most at the first 13 stages. At the last three, the pilot that pushes the controls to the end earns about
as much, on the 26 flights a little more:

| Stage | Success, 26 flights | Success, 100 flights | Tracking reached by 92 % of flights | Time measured, mean / shortest | Farthest from the centre, 26 / 100 flights |
|---|---:|---:|---:|---:|---:|
| `level` | 100 % | 100 % | 1.00 | 15 / 15 s | 13 / 13 km |
| `speed` | 100 % | 100 % | 1.00 | 24 / 11 s | 61 / 62 km |
| `climb` | 100 % | 100 % | 1.00 | 12 / 10 s | 20 / 20 km |
| `heading-45` | 100 % | 100 % | 0.94 | 73 / 50 s | 49 / 49 km |
| `heading` | 100 % | 100 % | 0.97 | 94 / 54 s | 69 / 69 km |
| `heading-340` | 100 % | 100 % | 0.94 | 66 / 48 s | 61 / 61 km |
| `heading-350` | 100 % | 100 % | 0.90 | 63 / 46 s | 62 / 63 km |
| `heading-360` | 100 % | 100 % | 0.86 | 60 / 46 s | 64 / 64 km |
| `heading-380` | 100 % | 100 % | 0.81 | 57 / 46 s | 67 / 68 km |
| `heading-400` | 100 % | 100 % | 0.90 | 55 / 46 s | 70 / 71 km |
| `heading-420` | 100 % | 100 % | 1.00 | 54 / 46 s | 73 / 74 km |
| `heading-fast` | 100 % | 100 % | 0.73 | 105 / 90 s | 103 / 108 km |
| `combined` | 92.3 % | 97 % | 0.64 | 26 / 0 s | 119 / 121 km |
| `waypoints` | 100 % | 100 % | 0 | not required | 57 / 58 km |
| `varied` | 100 % | 100 % | 0 | not required | 47 / 48 km |
| `cadence` | 100 % | 100 % | 0 | not required | 39 / 37 km |

The shares required by the stages come from the fourth column: they are set below what the reference
reaches. The figures are recorded in
[`qualification.json`](../../Examples/Cloudbreak/projects/CloudbreakPilot/reports/qualification.json), and
[`qualification_tests.cpp`](../../Examples/Cloudbreak/tests/qualification_tests.cpp) fails if a stage
is missing or asks for more than its reference achieved.

## Results

The BEST model, on the 100 flights of the `confirmation` suite, which played no part in training:

| Stage | Success | Aircraft kept | Mean tracking | Mean heading error | Mean climb error | Mean airspeed error |
|---|---:|---:|---:|---:|---:|---:|
| `level` | 100 % | 100 % | 1.00 | 1.1 ° | 0.1 ° | 1.2 m/s |
| `speed` | 91 % | 100 % | 0.94 | 1.5 ° | 0.1 ° | 7.2 m/s |
| `climb` | 95 % | 100 % | 0.95 | 1.0 ° | 1.0 ° | 3.0 m/s |
| `heading-45` | 100 % | 100 % | 1.00 | 1.1 ° | 0.1 ° | 1.1 m/s |
| `heading` | 100 % | 100 % | 1.00 | 1.2 ° | 0.1 ° | 0.9 m/s |
| `heading-340` | 100 % | 100 % | 1.00 | 1.0 ° | 0.1 ° | 1.8 m/s |
| `heading-350` | 100 % | 100 % | 1.00 | 0.9 ° | 0.1 ° | 2.8 m/s |
| `heading-360` | 100 % | 100 % | 1.00 | 0.8 ° | 0.1 ° | 3.8 m/s |
| `heading-380` | 100 % | 100 % | 1.00 | 1.0 ° | 0.1 ° | 7.4 m/s |
| `heading-400` | 100 % | 100 % | 1.00 | 1.2 ° | 0.1 ° | 10.5 m/s |
| `heading-420` | 100 % | 100 % | 1.00 | 1.3 ° | 0.1 ° | 13.8 m/s |
| `heading-fast` | 100 % | 100 % | 1.00 | 1.1 ° | 0.1 ° | 9.0 m/s |
| `combined` | 99 % | 100 % | 0.99 | 1.2 ° | 0.6 ° | 5.8 m/s |
| `waypoints` | 100 % | 100 % | 0.08 | 4.7 ° | 1.5 ° | 8.7 m/s |
| `varied` | 100 % | 100 % | 0.40 | 1.2 ° | 1.2 ° | 6.5 m/s |
| `cadence` | 100 % | 100 % | 0.00 |  |  |  |

How to read it:

- No aircraft was lost in 1,600 flights.
- `speed` is the only stage under the 92 % asked during training. In the flights that fail, heading and climb are held; only the airspeed is outside its tolerance for a part of the time.
- The airspeed error grows from `heading-340` to `heading-420`: the pilot keeps the turn and gives up a little speed, inside the tolerance.
- The last three stages ask only to keep the aircraft. Little or no time is left to measure after the settling: an episode of `varied` often ends first, and in `waypoints` a point reached brings the next goal. An episode with nothing measured counts as a tracking of 0, so these means say little about the flying. In `cadence` nothing is measured at all.

The versioned pilot was trained from zero and saved at update 1080, when it had passed all
16 stages (decision 172). The first three skills took most of the time; the rest followed quickly:

| Passed | Update |
|---|---:|
| `level` | 100 |
| `speed` | 900 |
| `climb` | 910 |
| `heading-45` | 960 |
| `heading` | 970 |
| then one stage every 10 updates, up to `cadence` | 1080 |

The BEST and LATEST models are the same file. Its SHA-256 starts with `da1f760adec3`.

## How the copilot uses it

In a match, [`GoalPilot`](../../Examples/Cloudbreak/RL/Pilot/goal_pilot.hpp) flies the copilot's
goals with this network, ten times per second, without randomness and without learning. Which pilot
flies is a setting of the copilot's project,
[`mission_control.json`](../../Examples/Cloudbreak/projects/Cloudbreak/config/mission_control.json):

```json
"pilot": { "kind": "neural", "project": "../CloudbreakPilot", "policy": "checkpoints/latest/policy.ppokit" }
```

`{ "kind": "reference" }` puts the hand-written pilot in its place. The network only flies the type of
aircraft it was trained on; any other type keeps the hand-written laws.

**A copilot is tied to its pilot.** A saved copilot records the SHA-256 of the pilot it learned
with, and the game refuses to load it with another one. The versioned LATEST is the exception: it has no
such record. The reason of the rule is an experiment: a copilot trained on the reference pilot passed 0
matches out of 26 with the learned pilot, although that pilot could fly the goals of the scripted ace 26
times out of 26 (decision 144). A copilot learns the habits of its pilot, like a rally co-driver who knows
how late the driver brakes. To swap anyway, the setting must name the pilot it replaces (`"replaces"`,
decision 132).

## Limits

- The course covers 262 to 450 m/s, and heading changes of 45° at the copilot's rhythm. The copilot
  may ask for 245 m/s and 60°. Those corners are not trained directly.
- On the 100 confirmation flights of decision 172, `speed` succeeded 91 times, just under the 92 % asked
  during training. Holding a new speed exactly is its weakest skill.
- It knows one aircraft, the `jet`, and climbs or dives of at most 8°.
- It does not know where the walls are, by design.
- The result comes from one training run with one seed. Nothing shows how much another seed would vary.
- Models of the earlier contracts, `cloudbreak-pilot@1` and `@2`, no longer load: they read other
  inputs.

## Where to look in the code

| File | Role |
|---|---|
| [`pilot_course.hpp`](../../Examples/Cloudbreak/RL/Pilot/pilot_course.hpp), [`.cpp`](../../Examples/Cloudbreak/RL/Pilot/pilot_course.cpp) | goals, settling, rewards, success |
| [`pilot_observation.hpp`](../../Examples/Cloudbreak/RL/Pilot/pilot_observation.hpp), [`.cpp`](../../Examples/Cloudbreak/RL/Pilot/pilot_observation.cpp) | the 31 inputs |
| [`goal_pilot.hpp`](../../Examples/Cloudbreak/RL/Pilot/goal_pilot.hpp), [`.cpp`](../../Examples/Cloudbreak/RL/Pilot/goal_pilot.cpp) | the frozen pilot in a match, the limits on the controls |
| [`flight_laws.hpp`](../../Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.hpp), [`.cpp`](../../Examples/Cloudbreak/Simulation/FlightLaws/flight_laws.cpp) | the hand-written reference pilot |
| [`pilot_environment.cpp`](../../Examples/Cloudbreak/RL/Environment/pilot_environment.cpp) | the environment PPOKit trains on |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
