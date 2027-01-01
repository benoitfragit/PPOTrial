# The Cloudbreak copilot: MAPPO that leads a team

In the arcade air-combat video game Cloudbreak, the copilot decides. Twice per second, for each aircraft of the blue team, it says where to fly, how
fast, and whether to launch a missile. The [pilot](pilot.md) does the flying.

[![A 3 against 3 episode](../images/cloudbreak/copilot-3v3.gif)](../videos/cloudbreak-3v3.mp4)

*What to look at: three Blues and three Reds. Nobody gives the Blues a target. Watch them close in,
launch, then turn towards the next enemy. Click the picture for the video.*

The [overview](README.md) shows how the parts fit together. "Decision N" on this page is entry N of the
project's [decision journal](journal.md) (in French).

## Contents

- [The game it plays](#the-game-it-plays)
- [From PPO to MAPPO](#from-ppo-to-mappo)
- [What the copilot decides](#what-the-copilot-decides)
- [One decision, five steps of flight](#one-decision-five-steps-of-flight)
- [What the copilot sees](#what-the-copilot-sees)
- [The network, block by block](#the-network-block-by-block)
- [The critic that sees the whole team](#the-critic-that-sees-the-whole-team)
- [The 18 rewards](#the-18-rewards)
- [How an episode ends](#how-an-episode-ends)
- [Masks: what does not count](#masks-what-does-not-count)
- [Training settings](#training-settings)
- [The course: 30 stages](#the-course-30-stages)
- [Rehearsals: not forgetting](#rehearsals-not-forgetting)
- [BEST and LATEST](#best-and-latest)
- [Self-play](#self-play)
- [Checking a stage before training](#checking-a-stage-before-training)
- [Results](#results)
- [Lessons learned](#lessons-learned)
- [Limits](#limits)

## The game it plays

The arena is a square of 70 km, with a floor at 600 m and a ceiling at 8000 m. An episode lasts at most
400 s. There are two kinds of mission.

[![A 3v0 patrol on its racetrack](../images/cloudbreak/copilot-patrol.gif)](../videos/cloudbreak-patrol.mp4)

*What to look at: the three aircraft join the racetrack, then the two wingmen follow together, well behind the leader.*

**Patrol.** One aircraft, drawn at random, is the leader. It flies one lap of a racetrack marked by 26
gates, staying within 2800 m of the line. The others are wingmen: each has a place in a wedge behind
the leader, rows of two spaced 928 m back and 700 m to the side. In a patrol mission the place, direction and size of the racetrack
change at every episode, so a lap cannot be learned by heart (decision 146). If the leader is lost, a wingman
takes over and starts a new lap.

[![A duel against a rookie fighter](../images/cloudbreak/copilot-1v1.gif)](../videos/cloudbreak-1v1.mp4)

*What to look at: the Blue turns its nose towards the enemy before launching. A missile leaves only when
an enemy is locked.*

**Combat.** Destroy every Red before the time runs out. The only weapon is an arcade missile, the
"dart":

| | Blue dart | Red dart |
|---|---:|---:|
| Speed | 700 m/s | 650 m/s |
| Turn rate | 30°/s | 27°/s |
| Life | 25.7 s | 23.1 s |
| Explodes within | 80 m | 80 m |
| Lock range | 18 km | 15 km |
| Rounds | 8 | 2 |

A missile locks the enemy nearest to the nose, inside a cone of 45° on each side, and each aircraft
has at most one missile in flight. The copilot chooses *when* to launch; the game chooses the target.
From some stages on, hostile zones of 7 km radius wear down any Blue that stays inside.

The rules can also give a team a ground objective to defend. The code, the observation and the rewards
for it are all there, but **no stage of the current curriculum switches it on**. What depends on it is
marked below.

## From PPO to MAPPO

[The pilot's page](pilot.md#ppo-in-simple-words) explains PPO: play, compare with what was expected,
make the better choices more likely, a little at a time.

With a team, a new difficulty appears. Suppose three players share one score in a cooperative arcade
game. The score goes up. Who did well? And if you only see your own screen, a teammate's good move
looks like luck.

MAPPO (Multi-Agent PPO) keeps PPO and answers with two ideas:

1. **One shared actor.** All the aircraft use the same network. Each one feeds it its own view and gets
   its own decision. Three aircraft give three times the experience, and a team of six needs no new
   network. The aircraft still act differently, because each sees something different: one reads
   "leader", another reads "wingman" and where its place is.
2. **A critic that sees the whole team.** The critic's guess is used only during training, so it may
   look at everybody's situation at once. It is like the coach in the stands, who sees the whole pitch
   while each player sees what is in front. With a better guess of what should have happened, each
   aircraft gets a fairer advantage.

This is called *centralised training, decentralised execution*. At play time the coach is gone: only the
actor runs, one aircraft at a time, on its own observation.

```mermaid
flowchart LR
  subgraph play [At play time]
    O1[View of aircraft 1] --> A[Shared actor]
    O2[View of aircraft 2] --> A
    O3[View of aircraft 3] --> A
    A --> G[One goal and one launch choice each]
  end
  subgraph train [Training only]
    A -. summary of each aircraft .-> C[Team critic]
    C --> V[Expected reward of each aircraft]
  end
```

The diagram says the same thing: every view goes through the same actor, which gives one decision per
aircraft; during training only, the summaries of all the aircraft go to the critic, which gives one
expected reward per aircraft.

The formulas are those of the pilot, computed for each aircraft on its own rewards:

```text
surprise(i, t)  = r(i, t) + gamma * V(i, t+1) - V(i, t)
advantage(i, t) = surprise(i, t) + gamma * lambda * advantage(i, t+1)
```

Here `i` is the aircraft, and `V(i, t)` is what the critic expects for aircraft `i`, knowing the whole
team. The advantages are then put on a common scale over all the aircraft able to act.

## What the copilot decides

The network gives four outputs per aircraft. The first three become a flight goal, in `GoalOfAction` of
[`mission_control.cpp`](../../Examples/Cloudbreak/RL/MissionControl/mission_control.cpp):

```text
heading   = present heading + a0 * 60 degrees
climb     = a1 * 8 degrees (0.14 rad), up or down
airspeed  = 245 + (a2 + 1) / 2 * (450 - 245)   in m/s
missile   = launch, yes or no
```

With `a0 = a1 = a2 = 0`, the aircraft keeps its heading, stays level and flies at 347.5 m/s. An
untrained copilot therefore flies straight rather than into the ground.

**The heading is an offset, not a compass direction.** "Turn 20° right" is then the same action
everywhere. The size of the offset matters: with 180°, the random exploration alone moved the goal by
66° five times per second, far more than an aircraft can turn (decision 137). Later, 45° proved too small to follow
the turns of the racetrack, hence 60° (decision 168).

**The goal is a contract between two networks.** The structure is `FlightGoal` in
[`state.hpp`](../../Examples/Cloudbreak/Simulation/Game/state.hpp): heading, climb angle, airspeed. The copilot
writes it, the pilot reads it, nothing corrects it in between, and the copilot sees in its own
observation which goal is being flown. `ActionOfGoal` does the exact reverse, so a hand-written copilot
can be tested through the very same interface.

## One decision, five steps of flight

The pilot acts ten times per second, the copilot twice. So one copilot decision covers five steps of
the game. `FlyMacroStep` runs them:

1. The Blues' goals and launch requests are set, and held for all five steps.
2. At each step, the pilot moves the controls towards the held goals, from the flight as it is now.
3. At each step, the scripted Reds decide again. A Red flown by a frozen copilot decides once, like the
   Blues, and holds its goals.
4. The game advances by 0.1 s, and the rewards of the step are added up.
5. If the episode ends in the middle, the remaining steps are not played.

The copilot used to decide five times per second. It went down to two when the arena grew to 70 km, and it
still looks about 100 s ahead (decision 169).

### Discounting inside a decision

A reward half a second later must count the same whether it falls inside a decision or in the next one.
With `gs = 0.999` the discount of one 0.1 s step and `k = 5`:

```text
reward of a decision   R = r0 + gs*r1 + gs^2*r2 + gs^3*r3 + gs^4*r4
discount between two decisions   gamma = gs^5 = 0.995009990005
```

The second value is the `gamma` of
[`training.json`](../../Examples/Cloudbreak/projects/Cloudbreak/training.json), written with all its
digits. The environment refuses to load if the two do not agree (decision 133).

This agreement is what makes the "potential" rewards below exact. A potential `P` is a number that says
how good a situation looks. Its reward for a step is:

```text
F = gs * P(after) - P(before)
```

Added over the five steps, everything in the middle cancels:

```text
  (gs*P1 - P0)
+ gs   * (gs*P2 - P1)
+ gs^2 * (gs*P3 - P2)
+ gs^3 * (gs*P4 - P3)
+ gs^4 * (gs*P5 - P4)
= gs^5 * P5 - P0
= gamma * P(end of the decision) - P(start of the decision)
```

The same cancelling happens from one decision to the next. Over a whole episode of `T` steps, with the
potential taken as 0 at the end:

```text
total = gs^T * 0 - P(start) = -P(start)
```

The total depends only on where the episode started, not on what was flown. So a potential can show the
way earlier without changing which way of playing is best. With a `gamma` that did not match, a small
remainder would be left at every decision, and the potential would start to change what is best. The cancelling is
checked in [`rewards_tests.cpp`](../../Examples/Cloudbreak/tests/rewards_tests.cpp).

## What the copilot sees

Each aircraft reads 373 numbers, written by
[`observation.cpp`](../../Examples/Cloudbreak/RL/Observation/observation.cpp).

| Group | Count | Content |
|---|---:|---|
| `flight` | 7 | airspeed, altitude, climb angle, heading (sine, cosine), place north and east |
| `self` | 8 | damage, the goal being flown (4), missiles left, *launch possible*, *missile coming at me* |
| `patrol` | 22 | leader or wingman, place in the patrol, the racetrack, progress of the lap, place to hold, point to fly to, other patrols |
| `clock` | 1 | time left |
| `team` | 3 | teammates alive, enemies alive, pressure on the objective |
| `mates` | 8 x 10 | 8 rows of 10 values, one row per teammate |
| `enemies` | 10 x 11 | one row per enemy: relative place and speed, damage, angle, *can be locked*, *my missile is chasing it*, present or not |
| `objectives` | 2 x 7 | one row per ground objective |
| `lidar` | 128 | distances to obstacles: 16 directions around, 8 up and down, up to 14 km |

Some choices and their reasons:

- **Directions follow the heading, not the bank.** Forward is along the heading and up is up. In the
  axes of the body, an aircraft banked at 45° saw 71 % of a sideways offset as "above" (decision 145). The
  copilot does not hold the stick, so it does not need the bank.
- **The direction to an object is exact, only its distance is compressed.** Past 15 km the distance
  grows more and more slowly. Before, each axis was cut off separately, and far enemies in different
  directions looked the same (decision 168).
- **What is paid must be seen.** The point the leader is paid to fly to is in the observation. When it
  was not, two leaders in the same situation could be paid for headings 17° apart, and the network
  could not know why (decision 179).
- **The lidar shows places to avoid**: walls, floor, ceiling, hostile zones and a 700 m bubble around
  each teammate. It does not show enemies, which have their own group, nor missiles: a missile chasing the
  aircraft only sets a flag in `self`.
- **An absent row is all zeros.** An enemy that is destroyed, or has not arrived yet, leaves an empty
  row that the network skips.
- **Both camps see the same game.** Red sees the arena turned by half a turn. One network can therefore
  play either side.

### Pressure on the defended objective

`pressure` is the largest danger any living enemy brings to the team's own objective, from 0 to 1. It is
0 when there is no objective of its own or no enemy, so it is 0 in every stage of the current curriculum.
The function is `ObjectiveThreatRisk` in
[`threat.cpp`](../../Examples/Cloudbreak/Simulation/Game/threat.cpp). With `d` the horizontal distance to the objective, `c` the
closing speed and `R = 14 km`:

```text
d <= R :  risk = 1
d >  R :  risk = the larger of
            distance part  = 0.25 + 0.75 * (1 - (d - R) / (1.5 * R))   if d < 2.5 * R, else 0
                             times 1 if the enemy is closing, times 0.15 if not
            time part      = 1 - (seconds before it reaches R) / 120    if c > 1 m/s, else 0
```

Example: a jet 28 km away closing at 350 m/s reaches the 14 km circle in 40 s. The time part gives
`1 - 40/120 = 0.67`. The time matters because a fast jet far away can be more urgent than a slow one
nearby.

## The network, block by block

The file is [`network.json`](../../Examples/Cloudbreak/projects/Cloudbreak/network.json). A plain network
wants a fixed list of inputs in a fixed order. A dogfight has one to six enemies here, in no particular
order, and they disappear. Most of the blocks below solve that.

```mermaid
flowchart LR
  own["own: flight, self, patrol, clock, team (41)"] --> F
  en["enemies 10 x 11"] --> ee[encoder 16] --> ea["attention + mean + max (48)"] --> F
  own -. question .-> ea
  ma["teammates 8 x 10"] --> me[encoder 16] --> mt["attention + mean + max (48)"] --> F
  own -. question .-> mt
  ob["objectives 2 x 7"] --> oe[encoder 8] --> op["mean + max (16)"] --> F
  li["lidar 8 x 16"] --> cv[2 convolutions] --> ld["dense layer (32)"] --> F
  F["features (185)"] --> T[2 layers of 128] --> H1[3 goals]
  T --> H2[launch]
```

In words: five parts are computed side by side, joined into 185 numbers, and two layers turn those into
the decision.

**Own situation (41).** The groups `flight`, `self`, `patrol`, `clock` and `team`, side by side.

**Encoder.** One small layer turns the 11 numbers of an enemy into 16. The *same* layer reads every
enemy, so what is learned about enemy number 1 holds for number 5. Teammates have their own encoder.

**Attention.** Six enemies are around; which one matters now? The aircraft turns its own situation into
a "question" of 16 numbers (the block `enemy_query`, or `mate_query` for the teammates). Each enemy is compared with that question, and gets a score. The scores
become shares that add up to 1, and the result is the average of the enemies, weighted by the shares:

```text
score(j)  = sum over 16 numbers of question * enemy(j), divided by 4
share(j)  = exp(score(j)) / sum of exp(score) over the enemies present
attention = sum of share(j) * enemy(j)
```

In a shooter, your eyes go to the opponent facing you with a weapon, not to the one running away. That
is what attention can learn, and the answer changes with your own situation. Empty rows are left out
before the shares are computed. With nobody there, the result is zero.

**Mean and maximum.** The attention can look mostly at one enemy. The mean keeps an idea of the group,
and the maximum keeps the strongest value of each feature, wherever it comes from. Like the attention,
they do not depend on the order of the rows.

**Objectives.** An encoder of 8 numbers, then mean and maximum. With two rows at most, there is no
attention.

**Lidar.** The 128 distances form a small picture, 8 high and 16 wide. Two convolutions slide a 3 x 3
window over it, as image recognition does, so a wall is recognised wherever it appears. The left and right
edges are joined, because the last direction around the aircraft is next to the first. A layer of 32
summarises the result.

**Decision.** Two layers of 128 `tanh` units, then two outputs: the middle values of the three goal
actions, and the probability of a launch.

The result has two useful properties. The size of the network does not depend on the size of the teams,
so the same copilot plays 1 against 1 and 6 against 6. And renumbering the enemies changes nothing.

### Build it yourself

[![The branch of the enemies is built with the mouse in Studio](../images/cloudbreak/studio-enemies.gif)](build-the-network.md)

You can draw this whole network with the mouse in `ppokit-studio`, what the critic sees of the team included, then let the
trained copilot fly with your drawing.
**[Build the copilot's network in Studio](build-the-network.md)** goes through it block by block.

## The critic that sees the whole team

For each aircraft, the critic reads 557 numbers built from the 185 features the actor computed:

| Part | Count | Meaning |
|---|---:|---|
| own | 185 | features of the aircraft being judged, all zero once it is destroyed |
| team mean | 185 | average over the living aircraft of the team |
| team maximum | 185 | largest value over the living aircraft |
| living fraction | 1 | aircraft alive, divided by 9 |
| team fraction | 1 | aircraft at the start, divided by 9 |

Then come two layers of 256 `tanh` units and one output, the expected reward of that aircraft.

- Mean and maximum keep the input the same size for one aircraft or nine.
- The two fractions separate "three out of three alive" from "three left out of six", which the mean
  alone cannot do.
- The features are handed to the critic as plain numbers: no gradient goes back from the critic to
  the actor, and each network has its own optimiser.

## The 18 rewards

The code is [`rewards.cpp`](../../Examples/Cloudbreak/RL/Rewards/rewards.cpp); the weights are in
[`task.json`](../../Examples/Cloudbreak/projects/Cloudbreak/task.json) and the scales in
[`rewards.json`](../../Examples/Cloudbreak/projects/Cloudbreak/config/rewards.json). The formulas give the
value for one 0.1 s step, before the weight. "Per second" means the value is multiplied by 0.1.

There are three families:

- **Events** happen once: a hit, a loss, a win. They say what the game is about.
- **Shaping** is the potential difference seen above. It shows the way and its total is fixed.
- **Flow** is paid every second for doing the job now.

### Staying alive

| Reward | Weight | Family | Value |
|---|---:|---|---|
| `OwnLoss` | 10 | event | -1 when the aircraft is lost by collision, missile or hostile zone |
| `OutOfArena` | 10 | event | -1 when it is lost at a limit of the arena |
| `HitTaken` | 1 | event | -1 per hit |
| `SpeedAltitudeBand` | 2 | shaping | potential = -(distance outside the band), at worst -1 |
| `Separation` | 0.1 | flow | -(risk of passing too close to a teammate), per second |
| `RedZoneDepth` | 0.1 | flow | -(depth inside a hostile zone), per second |

- **`OwnLoss` and `OutOfArena`** never fall together: one loss has one cause and one price. Two names
  make it visible in the reports whether aircraft are shot down or fly out.
- **`SpeedAltitudeBand`** asks for 245 to 455 m/s and 2000 to 5200 m. The full penalty comes 105 m/s or
  1400 m outside. It warns before the floor is reached. As a potential, it gives back on return what it took
  on the way out.
- **`Separation`** looks 5 s ahead along straight paths and measures the closest pass with each
  teammate. Without it, the only signal about collisions is the collision itself.

```text
risk = (700 m - closest pass) / 700 m,  between 0 and 1, for the worst teammate
```

### Flying the patrol

| Reward | Weight | Family | Who | Value |
|---|---:|---|---|---|
| `PatrolTracking` | 0.5 | flow | leader | progress along the racetrack, per second |
| `LapCompleted` | 10 | event | leader | (gates passed - gates lost) / 26 |
| `FormationKeeping` | 0.1 | flow | wingmen | flying to the place and being near it, per second |

The first two pay only while no enemy is alive. Once there is somebody to fight, the racetrack is no
longer the goal.

**`PatrolTracking`** measures the metres gained towards a point 4725 m further along the lap:

```text
along  = metres gained on the point ahead / 45.5 m      between -1 and 1
back   = metres gained on the racetrack / 45.5 m        between -1 and 1
gate   = 1 - distance to the racetrack / 2800 m         between 0 and 1
value  = (gate * along + (1 - gate) * back) * 0.1
```

45.5 m is the longest stride in one step, at 455 m/s. The history of this reward is a lesson in two
parts:

- It was first a potential. The critic learned to predict it, nothing was left to earn each second, and
  laps were lost (decisions 82, 137, 152).
- Then leaders were seen flying two or three circuits *beside* or *above* the racetrack, paid for progress
  that validated nothing. The `gate` fixed it: far from the line, only coming back pays (decision 157).

**`LapCompleted`** pays each gate as it is passed, because a whole lap almost never happened by chance
during exploration (decisions 82, 84). A broken lap takes back what its gates had paid. Otherwise,
passing the same gate again and again would be the best way to earn (decision 124).

**`FormationKeeping`** gives a wingman a place and pays for it:

```text
direction = 1 - angle between its velocity and the way to its place / 180 degrees
nearness  = 700 m / (700 m + distance to its place)
value     = 0.5 * (direction + nearness) * 0.1
```

The direction aims at where the place *will be* as the leader flies on, so a wingman already in place flies
like its leader instead of chasing a point behind it. In a fight the reward shrinks, down to a sixteenth when
the enemies are close and spread out. It never vanishes: wingmen are free to leave the formation, with a
slight preference for staying together (decision 179).

### Fighting

| Reward | Weight | Family | Value |
|---|---:|---|---|
| `Engagement` | 2 | flow and shaping | distance closed by the team, plus a good launch position |
| `EnergyAdvantage` | 1 | shaping | potential = more height and speed than the nearest enemy, between -1 and 1 |
| `HitDealt` | 2 | event | +1 per hit |
| `RedNeutralization` | 10 | event | (1 + danger it was to the objective) / number of enemies, to every Blue |

**`Engagement`** has two halves. The first is the pursuit. For each enemy, take the nearest Blue and count
the metres it still has to close to reach launch distance (10.5 km). What the team gained is paid, divided
by 3500 m and averaged over the enemies. Each trap below was closed by a decision:

- Following an enemy at a constant distance pays nothing (decisions 87 to 92).
- Only the team's *own* movement counts. Otherwise, waiting for the enemy, or fleeing one that catches up,
  would pay (decision 116).
- Moving away gives back what closing in had paid.
- No target is assigned. For each enemy, only the nearest Blue counts, and every Blue is paid the same value.

The second half is a potential, the best launch position on any enemy:

```text
proximity = 1 within 10.5 km, else 3500 m / (3500 m + metres beyond)
aim       = 1 - angle off the nose / 180 degrees
potential = largest (proximity * aim) over the enemies, minus 1
```

The "minus 1" looks odd and is important. The potential is 0 when the episode ends. If it were positive
before the last kill, winning would *cost* the good position just lost. At or below zero, a win never costs
anything (decision 123).

**`EnergyAdvantage`** adds height and speed into one reserve, `height + speed^2 / (2 * 9.81)`, because
an aircraft can trade one for the other. Only values inside the speed and altitude band count, so climbing
out of it earns nothing (decision 93).

**`RedNeutralization`** goes to every Blue, whoever fired and whatever the cause (decision 45). An aircraft that
only drew the enemy away is paid like the one that launched; `HitDealt` is the shooter's own part. With one enemy it is worth 10; with six, each is worth a
sixth of that, so an episode keeps the same scale.

### Ground objectives

| Reward | Weight | Family | Value |
|---|---:|---|---|
| `ObjectiveStrike` | 2 | event | +1 per hit on the enemy's objective |
| `ThreatContainment` | 10 | flow | how much the average danger to the own objective fell during the step |
| `ObjectiveSurvival` | 10 | event | -1 to the whole team when the own objective is destroyed |

These three, and the danger part of `RedNeutralization`, are zero in a stage without an objective, which
means in the whole current curriculum. `ThreatContainment` looks like a potential but is not discounted, so
its total is not exactly fixed.

### The end of the mission

| Reward | Weight | Family | Value |
|---|---:|---|---|
| `MissionOutcome` | 10 | event | +1 for a win or a mission accomplished, -1 for a defeat, 0 for a draw |
| `Timeout` | 8 | event | -1 when the time runs out before the mission is done |

**`Timeout`** exists because a fight is a risk. When a draw cost little, attacking only paid for a copilot
that won more than one fight in two; a beginner does not, so it learned to stay away (decision 108). At 8 against
10 for a defeat, waiting is nearly as bad as losing.

The relations between the weights are tested, so that changing one cannot quietly break them:

- shooting down a lone enemy (2 + 10) pays at least what losing an aircraft costs (10 + 1);
- a draw costs at least three quarters of a defeat, but less than a defeat;
- a kill is worth more than everything `Engagement` shaping can give in an episode.

### Rewards that are gone

There were 23 rewards before the pilot and the copilot were split. The comfort of the flight and the price of moving the controls went away
with the split: they are the pilot's business. The price of a shot, near misses and friendly fire went away
with the gun, when the missile became the only weapon (decision 145).

An aircraft earns only for the steps it was alive at the start of (decision 20), and the weighted total of a
step is limited to between -100 and 100.

## How an episode ends

Every end is reported to the learner as *terminated*: win, defeat, mission accomplished **and time limit**
(decision 142).

The pilot treats its time limit the other way, as a flight merely cut short. The difference is what the
network can see. The copilot reads a clock and pays `Timeout` when it runs out: for it, the end of the time is a
real event of the game, like the final whistle.

When the limit was treated as a cut, the learner asked the critic for the value of the moment *after* the
end. That moment is never played, so the answer was never corrected. It was added to the penalty, fed the
next guess, and the error grew from update to update. No lap was flown. After the change, laps appeared
and 26 validation flights out of 26 succeeded by update 500.

## Masks: what does not count

A team shrinks, and some choices are sometimes empty. The masks keep that out of the learning:

| Case | Actor | Critic |
|---|---|---|
| Aircraft alive | learns | learns |
| Aircraft destroyed during the episode | does not learn, it decides nothing | still learns, but nothing is paid after the step of the loss |
| Empty place in the team | skipped | skipped |
| Launch not possible | the launch choice is neither drawn nor counted | |

The last line is worth explaining. A launch is possible only with a round left, an enemy locked and no
missile of its own already flying, and never in `1v1` and `2v1`, where the game launches. The rest of the time the button does nothing. If pressing it still counted,
the network would be praised and blamed for thousands of presses without effect, and the few real ones
would drown among them (decisions 101, 104).

## Training settings

From [`training.json`](../../Examples/Cloudbreak/projects/Cloudbreak/training.json):

| Setting | Value | Why this value |
|---|---:|---|
| `gamma` | 0.995009990005 | 0.999 five times; about 100 s of future |
| `lambda` | 0.98 | 0.95 spread a surprise over about 2 s only, at the decision rate of that time (decision 119) |
| `environments` | 16 | with 4, two seeds out of three had not taken off after several hundred updates (decision 85) |
| `rollout_steps` | 16384 | decisions of a team per update, 1024 per game |
| `minibatch`, `epochs` | 1024, 4 | |
| learning rates | 0.0003 | actor and critic |
| `clip`, `target_kl` | 0.2, 0.02 | the two "change a little" limits, as for the pilot |
| `entropy_coefficient` | 0.002 | at 0.005 the policy grew more and more random, and its results without randomness fell from 88 to 46 % (decision 109) |
| `initial_log_std`, `minimum_log_std` | -2, -2 | the spread may not go under 0.14: it once shrank to 0.03, the copilot tried nothing new and stayed stuck in the first duel (decision 151) |
| `maximum_log_std` | -1 | |
| `value_normalization` | `running` | see below |
| `seed` | 1 | |

**Value normalisation.** Returns here range over about -20 to +20. The critic's `tanh` layers were pushed to their
flat ends to reach such numbers: 35 % of its units were stuck there at update 100 and 75 % at update 810, and
the share of the returns it explained fell from 94 to 60 %. Now the critic learns `(return - mean) / spread`, with a running mean and spread, and its
answer is converted back. At update 60, 3 % of the units were stuck (decision 185). The rewards themselves are
unchanged. The pilot does not need this, because its rewards were scaled down by hand.

## The course: 30 stages

[`curriculum.json`](../../Examples/Cloudbreak/projects/Cloudbreak/curriculum.json) adds one difficulty at a
time. "2v1" means two Blues against one Red, "2v0" a patrol of two.

| Stages | What is new |
|---|---|
| `1v0` | fly one lap alone |
| `1v1` | approach a drone; the game launches the missile when the position is right |
| `2v0`, `3v0` | fly in formation |
| `2v1` | approach together, launches still assisted |
| `1v1-free`, `2v1-free` | the copilot launches by itself; Reds may start around the Blues and arrive late |
| `1v1-fighter`, `2v1-fighter`, `2v2-rookie` | the Red fights back, as a "rookie" that turns gently |
| `2v2`, `3v2`, `3v3` | full fighters, then strikers and escorts |
| `3v3-zones`, `3v3-consolidation` | two hostile zones; then 300 updates of practice on everything |
| `4v0`, `4v0-confirmation`, `4v3`, `4v4`, `4v4-consolidation` | teams of four, more kinds of Reds |
| `5v0`, `5v4`, `5v5`, `5v5-consolidation` | teams of five |
| `6v0`, `6v5`, `6v6`, `6v6-consolidation` | teams of six |
| `sp-3v3`, `sp-6v6` | self-play |

A stage is passed when 75 % of the 26 validation episodes succeed. A consolidation stage lasts a fixed 300
updates. Self-play stages are passed by generations, explained below. **The versioned training stops at
`3v3-consolidation`** (decision 181); the later stages are defined but not trained under the present
contract.

The order comes from what failed:

- **Combat comes second, before formation.** A copilot that already flew perfect patrols stayed at 30 % in
  its first duel, while a new one learned the duel in 100 updates (decision 154). A habit too well set leaves
  no room to try something else.
- **First the approach, then the trigger.** With `missile_assist`, launching is automatic in `1v1` and `2v1`. The
  copilot learns to get into position, and gets the reward of a kill to aim for. Then the help goes away.
- **The first target must be catchable.** In `2v1` the Red is a drone, because the patrolling type stayed out of
  range and there was nothing to learn from (decision 156).
- **Starts are wide.** In the scripted fights from `1v1-free` on, a Red starts either in its own half or around a Blue, the whole map is
  turned by a random quarter turn, and in half of the episodes the Reds arrive 13 to 80 s late. Otherwise the
  copilot learns one opening by heart (decisions 113, 150).

## Rehearsals: not forgetting

A player who practises only boss fights gets worse at jumping. Networks forget much faster. In one run
patrols were not practised during self-play, and the solo lap fell to 8 successes out of 26 in 100
updates; with practice it was kept (decision 162).

So every stage after the first has `rehearsal_weights`: how often older stages are replayed. In `3v3-consolidation`, the stage
itself has weight 5 and the 14 stages before it have weight 1 each, so about three updates in four are practice
of something older. All 14 are there because in an earlier consolidation the stages left out all lost ground,
while most of those practised held (decision 181).

Two details turned out to matter as much as the weights:

- **Short turns.** Stages alternate every 2 updates. With turns of 10 updates, 87 to 101 updates could pass
  without any patrol, and patrol success fell to between 0 and 58 % (decisions 174, 175).
- **A clock for the whole run.** The rotation does not restart when a stage is passed. When it did, the stages at
  the end of the rotation never got their turn (`rehearsal_clock`, decision 174).

The training script [`train_segment.sh`](../../tools/cloudbreak/train_segment.sh) also watches for it
(decision 155). Once the latest model has succeeded in 24 of 26 recall episodes at a passed stage, that stage is protected. If
it later falls to 23 or fewer, it is played again on 100 other episodes, and the run stops if it no longer reaches
the pass mark there. The second exam is needed because 26 episodes can be unlucky.

## BEST and LATEST

- **LATEST** is the model after the last update. Training resumes from it.
- **BEST** is the best model seen in the `validation` exams, run every 10 updates without randomness: the
  furthest stage first, then the self-play generation, the success rate, and the share of Blues that survive.

They answer different needs: a later model has seen more, but may have just had a bad patch.

Choosing on 26 episodes is itself uncertain. For an earlier version, LATEST 810 was judged better than the BEST
chosen by the exam, update 730, and LATEST was kept (decision 183).

[How training runs](training.md) covers the script, the CI and the commands. In short, `--resume` picks up LATEST with its optimiser and its place in the curriculum
(the versioned copilot has no saved place and starts again at `1v0`). It needs the same curriculum. If the curriculum has changed, `ppokit-run transfer` takes the networks and optimisers of a saved
model and starts a new plan at a chosen stage (decisions 159, 174).

## Self-play

Scripted Reds always make the same mistakes. In the two last stages, the Reds are flown by a frozen copy of the
copilot itself, as when you race against your own ghost.

1. Each time the stage comes into play, the BEST model of the moment is copied and becomes the opponent. It does
   not learn and plays without randomness (decision 66).
2. The game is made symmetric: same aircraft, same missiles, mirrored zones.
3. Exams alternate a match against the frozen copy and one against scripted Reds, so the copilot does not become
   good only at beating itself.
4. A win scores 1, a draw 0.5, a defeat 0. A new BEST must score at least 0.56 on average.
5. Each new BEST counts as one generation more than the opponent it beat. `sp-3v3` ends at generation 3 of the
   stage, `sp-6v6` at 8.

The opponent never changes in the middle of an episode, nor between two games of the same update (decision 65). In `sp-6v6` the teams start with wide random places, heights and headings, at least
20 km apart (decisions 166, 169).

Self-play has not been trained under the present contract, `cloudbreak@9`.

## Checking a stage before training

As for the pilot, a stage is tried first by a hand-written copilot: the *sentinel* flies the patrols, the *ace*
fights. They give their orders through the same goal interface, and the same trained pilot flies them. Three
tools make the checks:

| Tool | Question |
|---|---|
| [`cloudbreak_reward_audit`](../../Examples/Cloudbreak/Tools/cloudbreak_reward_audit.cpp) | Can the stage be passed, and do good behaviours earn more than bad ones? It also plays an ace that never launches, one that launches too early, one that flees, one that just cruises. |
| [`cloudbreak_start_audit`](../../Examples/Cloudbreak/Tools/cloudbreak_start_audit.cpp) | Do the Reds really appear from every side, height and distance intended? |
| [`cloudbreak_benchmark`](../../Examples/Cloudbreak/Tools/cloudbreak_benchmark.cpp) | How fast does the game run? |

From the root of the repository, after a complete build and an installation (Linux shown). Each tool runs for a few minutes:

```sh
P=install/release/Examples/Cloudbreak/projects/Cloudbreak
build/release/Examples/Cloudbreak/cloudbreak_reward_audit --project $P --stage 2v2
build/release/Examples/Cloudbreak/cloudbreak_start_audit --project $P --stage 1v1-free --flown 100
```

The success of the reference, over the 26 validation seeds, is kept in
[`qualification.json`](../../Examples/Cloudbreak/projects/Cloudbreak/reports/qualification.json):

| Stage | Reference | Success | Above 75 %, with all stages before it |
|---|---|---:|---|
| `1v0`, `2v0`, `3v0` | sentinel | 100, 96, 100 % | yes |
| `1v1`, `2v1`, `1v1-free`, `2v1-free` | ace | 100 % each | yes |
| `1v1-fighter`, `2v1-fighter`, `2v2-rookie` | ace | 88, 96, 92 % | yes |
| `2v2`, `3v2` | ace | 58, 81 % | no |
| `3v3`, `3v3-zones`, `3v3-consolidation` | ace | 38 % each | no |
| `4v0`, `4v0-confirmation`, `5v0`, `6v0` | sentinel | 100 % each | no: they come after a stage that is not |
| `4v3`, `4v4`, `4v4-consolidation` | ace | 69, 50, 50 % | no |
| `5v4`, `5v5`, `5v5-consolidation` | ace | 81, 62, 62 % | no |
| `6v5`, `6v6`, `6v6-consolidation` | ace | 69, 62, 62 % | no |
| `sp-3v3`, `sp-6v6` | none | | no |

"No" does not mean impossible: the ace is a script, not a ceiling. It means that the hand-written
reference does not reach 75 % on the stage, or on one before it. The file is checked by
[`qualification_tests.cpp`](../../Examples/Cloudbreak/tests/qualification_tests.cpp).

## Results

![Success of the copilot, stage by stage](../images/cloudbreak/copilot-results.png)

*What to look at: how success changes as enemies are added, and whether the early stages are still held.*

The same numbers with their details, on the 100 episodes of the `confirmation` suite, which are never trained on and never choose a BEST:

| Stage | Success | Defeats | Draws | Blues that survive | Launches per episode | Hits per episode |
|---|---:|---:|---:|---:|---:|---:|
| `1v0` | 100 % | 0 % | 0 % | 100 % |  |  |
| `1v1` | 100 % | 0 % | 0 % | 100 % | 1.1 | 1.0 |
| `1v1-free` | 97 % | 1 % | 2 % | 99 % | 1.6 | 1.0 |
| `1v1-fighter` | 95 % | 2 % | 3 % | 98 % | 1.9 | 0.9 |
| `2v0` | 98 % | 0 % | 2 % | 100 % |  |  |
| `2v1` | 100 % | 0 % | 0 % | 100 % | 1.6 | 1.0 |
| `2v1-free` | 98 % | 0 % | 2 % | 100 % | 2.8 | 1.0 |
| `2v1-fighter` | 100 % | 0 % | 0 % | 99 % | 3.2 | 1.0 |
| `2v2-rookie` | 92 % | 1 % | 7 % | 92 % | 5.3 | 1.9 |
| `2v2` | 97 % | 3 % | 0 % | 90 % | 4.5 | 2.0 |
| `3v0` | 87 % | 0 % | 13 % | 100 % |  |  |
| `3v2` | 98 % | 1 % | 1 % | 92 % | 6.3 | 2.0 |
| `3v3` | 96 % | 2 % | 2 % | 83 % | 8.7 | 2.9 |
| `3v3-zones` | 93 % | 5 % | 2 % | 76 % | 8.3 | 2.9 |

How to read it:

- The fights are won: every stage against an enemy is at 92 % or more, a lone Blue against a Red that hunts and fires (`1v1-fighter`) included.
- The weakest stage is `3v0`, a patrol of three: 87 %. No aircraft is lost, but in 13 % of the episodes the team does not finish its lap
  within the 400 s. The previous copilot finished them all.
- At 3 against 3 the Blues win 96 % of the episodes but lose about one aircraft in six on the way.
- One hundred episodes leave an uncertainty of about 7 points around 87 %. A gap of a few points between two stages means nothing.

### Compared with the previous copilot

The copilot versioned before (update 1259) and this one played the same 300 episodes per stage, with the same game:

| Stage | Before | Now | Is the gap real? |
|---|---:|---:|---|
| `1v1-fighter` | 74.7 % | 92.7 % | yes |
| `2v1-free` | 92.0 % | 98.7 % | yes |
| `2v2` | 88.0 % | 95.0 % | yes |
| `3v2` | 95.7 % | 98.3 % | too small to tell |
| `3v3` | 86.3 % | 92.7 % | yes |
| `3v3-zones` | 91.7 % | 91.7 % | no gap |
| `2v0` | 99.0 % | 95.3 % | yes, lower |
| `3v0` | 100 % | 93.0 % | yes, lower |

"Yes" means less than 5 chances in 100 to see such a gap between two equal copilots (McNemar test on the same episodes). The numbers are in
[`latest-1177-reference-300.json`](../../Examples/Cloudbreak/projects/Cloudbreak/reports/latest-1177-reference-300.json).

The versioned copilot is update 1177, contract `cloudbreak@9`; BEST and LATEST are the same file, whose SHA-256
starts with `df83d887a659`. It was trained from nothing with the files of this repository: 1090 updates to go through every stage up to the end of
`3v3-consolidation`, then 87 more updates of that stage (decision 188,
[how to do it again](training.md#retrain-the-versioned-copilot)). It
flies with the pilot `da1f760adec3`: `play` and `eval --best` refuse another one unless `mission_control.json` accepts the
change (`replaces`).

### Earlier results, for comparison

These models were trained under earlier contracts, with other inputs, and no longer load. They were measured on
300 episodes per stage never used in training. The files are in
[`reports/`](../../Examples/Cloudbreak/projects/Cloudbreak/reports/).

| Model | Contract | Stages measured | Mean success |
|---|---|---:|---:|
| BEST 1790 | before `cloudbreak@8` | 18 | 89.2 % |
| BEST 710 | `cloudbreak@8` | 18 | 85.8 % |
| LATEST 810 | `cloudbreak@8` | 15, up to 3 against 3 | 87.1 % |

The means of two lines with different stages cannot be compared directly: on the 15 stages of LATEST 810, BEST 710
made 86.0 %.

## Lessons learned

Each line is supported by the decision journal.

| Lesson | Decisions |
|---|---|
| Separate the hands from the head: two small problems are easier to understand than one mixed one. | 120 |
| A potential shows the way but gives nothing to do each second. A job that lasts needs a reward that lasts. | 82, 137, 152 |
| Pay for what the rules validate, not for something that resembles it. | 124, 157 |
| Credit the team only with its own movement. | 116 |
| If a fight costs more than hiding, the copilot hides. | 108 |
| Whatever is paid must be visible in the observation. | 179 |
| If the clock is seen and paid, the time limit is a real end. | 142 |
| A button that does nothing must not be learned from. | 101, 104 |
| Never let the exploration die out. | 151 |
| The scale of the rewards decides whether the critic can learn. | 136, 185 |
| Practise old stages often and in short turns. | 162, 174, 175, 181 |
| Learn the approach with help first, then the launch. | 96, 145 |
| A first target must be within reach. | 97, 156 |
| Draw the starts widely, or one opening is learned by heart. | 113, 150, 166 |
| Test each stage with a hand-written player before spending hours of training. | 115, 126, 127, 134 |
| 26 episodes choose, 100 to 300 new ones confirm. | 147, 183 |

## Limits

- **Beyond `3v3-consolidation`, nothing is shown** for this contract: neither teams of four to six nor self-play has
  been trained.
- **No reference proves the later stages.** From `2v2` on, the hand-written reference does not reach the pass
  mark on every stage, and it is not known how far a learned copilot can go.
- **The far future weighs little.** At the start of an episode, a `Timeout` 400 s away counts for
  `0.999^4000`, about 2 % of its price. Whether a longer view would help has not been tested.
- **Goals are not a gun sight.** With a heading and a climb twice a second, the nose cannot be placed to a degree.
  That was a problem with the gun of the first versions; the homing missile avoids it (decision 145).
- **Perfect information.** Each Blue knows the exact place and speed of every enemy, at any distance. There is no
  radar to manage.
- **Ground objectives are coded and tested but not practised**, since no stage turns them on.
- **One training seed.** The results do not say how much another run would differ.
- **The patrol comes and goes.** During the last stage, `2v0` and `3v0` lose and regain several points within 50 updates: each gets one
  update in 19. More of the same training did not settle it (decision 188).
- **A change of contract makes old models unusable**, by design. A model that loaded with inputs of another meaning
  would fly badly without any error message.

## Where to look in the code

| File or folder | Role |
|---|---|
| [`mission_control.hpp`](../../Examples/Cloudbreak/RL/MissionControl/mission_control.hpp), [`.cpp`](../../Examples/Cloudbreak/RL/MissionControl/mission_control.cpp) | actions to goals, the five-step decision |
| [`environment.cpp`](../../Examples/Cloudbreak/RL/Environment/environment.cpp) | the environment PPOKit trains on, ends of episodes, self-play |
| [`observation.hpp`](../../Examples/Cloudbreak/RL/Observation/observation.hpp), [`.cpp`](../../Examples/Cloudbreak/RL/Observation/observation.cpp) | the 373 inputs |
| [`rewards.hpp`](../../Examples/Cloudbreak/RL/Rewards/rewards.hpp), [`.cpp`](../../Examples/Cloudbreak/RL/Rewards/rewards.cpp) | the 18 rewards |
| [`Game/`](../../Examples/Cloudbreak/Simulation/Game/) | rules, missiles, racetracks, stages |
| [`scripted_pilot.hpp`](../../Examples/Cloudbreak/Simulation/ScriptedPilot/scripted_pilot.hpp) | the scripted Reds and the references |
| [`frozen_policy_pilot.hpp`](../../Examples/Cloudbreak/RL/FrozenPilot/frozen_policy_pilot.hpp) | the frozen opponent of self-play |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
