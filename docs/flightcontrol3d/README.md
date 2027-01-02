# FlightControl3D: one agent that learns to land six aircraft

FlightControl3D is an arcade landing game played by a neural network. The aircraft starts in the air, up to 17 km
from a runway that changes place and direction in every episode. The network holds the stick, the pedals, the
throttle, the brakes and the gear lever. The same network lands six aircraft, from the Cessna 172 (34 m/s in approach) to
the A-4 (84 m/s). It wins when the aircraft has touched down safely and stands still on the
runway.

[![A T-6 flies the approach, flares, touches down and brakes to a stop](../images/flightcontrol3d/t6-landing.gif)](../videos/t6-landing.mp4)

*Look at the end of the approach: the descent becomes flatter just above the runway, then the aircraft rolls and
brakes. Click the picture for the video.*

No landing rule is written in the controller. The network starts with random weights and learns by trial and error,
with an algorithm called PPO. This guide explains what was built, how the learning works and why each choice was made.
Tables, constants, module map and CI procedure are in the [reference](reference.md).

There is one project, `projects/Fleet`. Unless the text says otherwise, the numbers of speed and trim are those of the T-6.

## The aircraft

| Aircraft | JSBSim model | Approach speed | Touchdown speed |
|---|---|---:|---:|
| Cessna 172 | `c172p` | 34 m/s | 30 m/s |
| PC-7 | `pc7` | 49 m/s | 45 m/s |
| T-37 | `T37` | 54 m/s | 49 m/s |
| T-6 | `t6texan2` | 56 m/s | 52 m/s |
| OV-10 | `OV10` | 75 m/s | 67 m/s |
| A-4 | `A4` | 84 m/s | 78 m/s |

Nothing tells the network which one it flies. Chapter 13 explains what makes this possible.

## 1. The game

| Question | Answer |
|---|---|
| Who moves the aircraft? | JSBSim 1.3.3, an open flight dynamics library, with the models of six aircraft |
| How often does the agent act? | Every 0.1 s. The physics runs 10 steps of 0.01 s inside each action |
| What is the runway? | 3600 m by 120 m, plus a flat margin of 50 m on every side, on a deck 14 to 16 m above the sea |
| What changes in each episode? | Runway position (up to 2 km north and east), runway heading (any), deck height, start of the aircraft |
| What is a success? | A safe first contact, then all wheels down at 1 m/s or less for 2 s. The code calls it `Stopped` |
| What is a failure? | `Crash`: a hard, fast, tilted or badly aligned contact, a contact outside the surface, gear not down, leaving the surface while rolling, or a flight that is lost: 10 s the wrong way in total, or 2 km farther from the runway than it has been, along its route |
| What if nothing happens? | `Timeout`: 900 s, more than 18 km from the threshold, or more than 5000 m high |

Passing over the runway is not a success, and touching it is not enough. This matters: if the threshold were the goal,
the agent could learn to fly fast over it and never land.

The runway moves in every episode because a network that always sees the same runway can learn one trajectory by heart.
All positions and speeds are given to the network relative to the runway, so the same relative situation always looks the
same, whatever the compass heading. A test checks this property.

[![The T-6 lands on a deck that moves forward and heaves in the swell](../images/flightcontrol3d/t6-moving-deck.gif)](../videos/t6-moving-deck.mp4)

*In the `moving-deck` stage the runway advances at 6 m/s and rises and falls by 0.6 m every 9 s. Look at the swell on
the sea and at the HEAVE value.*

## 2. The loop, in one picture

Reinforcement learning repeats a simple loop. The agent looks, acts, receives a reward, and later adjusts its network so
that well rewarded actions become more likely.

```mermaid
flowchart LR
    S[JSBSim state] --> G[Guidance: where should it go now?]
    G --> O[Observation: 38 numbers]
    O --> P[Actor network]
    P --> A[Action: 5 controls and the gear]
    A --> S
    G --> R[Reward: 7 channels]
    R --> T[PPO update of actor and critic]
    T --> P
```

The same thing in words: the simulator gives the state; the guidance computes the ideal direction and speed for this state;
the observation shows the state and the difference from the guidance; the actor chooses the controls; the reward measures
the result; PPO uses many such steps to improve the actor.

There are two separate jobs in this repository:

- **FlightControl3D** supplies the game: physics, guidance, observation, reward and starts. It is a library named
  `flight_environment` and contains no learning code.
- **PPOStudio** (v2.12.0) supplies the learning: the networks, PPO, the curriculum engine, the evaluations and the
  checkpoints. The program is `ppokit-run`.

The split means that the rules can be tested without a network, and that the learner is the same as in the other examples.

## 3. The guidance: a line to follow, not an autopilot

The guidance ([flight_guidance.cpp](../../Examples/FlightControl3D/Simulation/flight_guidance.cpp)) answers one question at every
moment: in which direction, and how fast, should the aircraft be going? It never moves a control. The agent sees the answer
and must discover how to obey it with a stick and a throttle.

Why have it at all? Without it, the agent would have to discover the shape of a landing from the final result alone, after a
flight of one to eight minutes. Rewards and observations use the same guidance value, so the network sees what it is paid for.

The reference is built from these pieces:

1. **The glide plane.** A line descending at 3 degrees that crosses the threshold 15 m high and meets the runway at the
   *aim point*, 15 / tan(3 deg), about 286 m after the threshold. The aim point is on the runway, not at its edge, so an aircraft
   that follows the line touches the runway and not the sea in front of it.
2. **The centreline.** Far away, the aircraft is told to join the runway axis 1.2 km ahead of itself, with an
   angle of at most 30 degrees. Aiming straight at the runway would bring it there at a slant. Joining the axis early gives it time to line up.
   Close to the aim point the target slides 300 m ahead along the axis, so it is never behind the aircraft.
3. **The flare.** Below 9 m, the commanded descent blends smoothly toward a contact at 0.5 m/s. A pure line to a point on the ground
   would become flat near the ground and never touch it; keeping the 3-degree descent would hit at about 2.7 m/s.
4. **The speed.** 56 m/s, falling to 52 m/s between 2.7 km and 2 km before the threshold. The target never goes below 1.3 times the
   stall speed (the slowest the wings can fly) of the model with the present flap position.
5. **The routes.** Two kinds of start must first fly a path: a circuit beside the runway (`downwind`) or one lap of a waiting
   oval (`holding`). The path is a list of up to 11 points called *gates*. Landing before the last gate is a crash, otherwise a
   shortcut would be the best strategy.

During a circuit turn the command stays at most 20 degrees ahead of the present track. An earlier version pointed directly at the next gate,
which could be 90 to 180 degrees away. The cost of a wrong direction was then so high during the turn that diving into the sea
was cheaper, and the agent did exactly that. The holding lap uses another rule: the exact tangent of the oval, plus a correction toward
it.

## 4. What the networks see: up to 37 numbers

| Group | Values | Why |
|---|---|---|
| Position | distance to the threshold, side offset, height, error from the glide plane, runway left | where am I? |
| Speed | three components along the runway axes, vertical speed error | how do I move? |
| Airspeed | airspeed, stall speed and maximum speed with the present flaps and gear | how fast may *this* aircraft fly now? |
| Attitude | bank, pitch, heading relative to the runway, three rotation rates | how is the aircraft turned? |
| Directions | the commanded direction and the real one, seen from the cockpit | which way should I turn? |
| Phase | wheels loaded, rolling, stop progress, elapsed time, gear position, gear commanded | what part of the job is this? |
| Controls | the five controls really applied | what are my hands doing already? |

The actor does not read all of them. Chapter 6 tells what is hidden from it, and why.

Four details make these numbers usable by a network.

**Everything is between -1 and 1.** A network learns badly when one input is 14 000 and another is 0.02. Speeds and rates are
divided by a typical value. Angles that go around are given as sine and cosine, because 359 and 1 degree are close but the
numbers are not.

**Distances use a signed logarithm.**

```text
f(x) = sign(x) * log(1 + |x| / r) / log(1 + max / r)
```

One metre matters during the flare; at 14 km it does not. A plain division by 20 km would hide the last metres. The logarithm gives fine detail
near zero and coarse detail far away. `r` is the size of the detail that still matters.

**The applied controls are inputs.** The commands pass through a filter with a time constant of 0.3 s, as a hand and an actuator
do. The aircraft therefore does not react at once. If the network did not see the filtered controls, two identical observations could
have two different futures, and it could not learn which.

**The airspeed enters as a place between two limits.** The `dynamic_range` block of the network turns the three airspeed values into one: -1 at the stall speed,
+1 at the maximum speed. 50 m/s is fast for a Cessna and below the stall speed of an A-4; the place in the range means the same for both.

No network sees the error to the target speed (the observation of the environment has it, `network.json` leaves it out): with it the code would do
the work of the block. Nor do they see the number of the next gate, the deck speed or the swell. They feel them through the commanded direction
and through speeds measured relative to the deck. The complete list is in the [reference](reference.md#observations).

## 5. What the network does: 6 outputs

| Output | Range | Effect |
|---|---|---|
| Elevator | -1 to 1 | added to the trim; positive pitches the nose **down** (JSBSim sign) |
| Aileron | -1 to 1 | positive rolls right |
| Rudder | -1 to 1 | negative yaws the nose right; 40 % authority in flight, 100 % on the ground, where it also steers the nose wheel |
| Throttle | -1 to 1 | -1 idle, 0 trim, +1 full power |
| Brake | -1 to 1 | -1 released, 0 half, +1 full; only while rolling |
| Gear | yes or no | asks for the gear to go down; held for 6 decisions (0.6 s), the request is kept for the whole episode |

**Zero already flies.** An output of zero means "keep the controls of a steady 3-degree descent". Each aircraft has its own: elevator -0.194 and throttle 0.41
for the T-6, -0.079 and 0.46 for the Cessna.
An untrained network has outputs near zero, so its first flights go down toward the runway and give it something to learn from.
Without this trim, its first flights would simply dive.

**The brake uses its full range.** At first, negative values all meant "released". A random draw below zero
then changed nothing, the network drifted into that zone and stopped discovering braking. Without brakes the T-6 rolls off the end of
the runway. Now every value has a different effect, and the neutral value stops the aircraft; a test checks the latter.

**The gear is a different kind of action.** The five controls are continuous, so the actor gives a mean for each and draws around it
(a *Gaussian* distribution, a bell curve). The gear is a yes or no, so the actor gives a probability (a *Bernoulli* distribution, a biased coin). Half of the starts of
several stages have the gear up, so the agent must learn to lower it. There is no gear reward: landing without wheels is already a crash.

Why must the request be held? Training draws it at every decision, ten times per second; an evaluation takes it when its probability is above 0.5. If one draw were
enough, a probability of 0.3 would lower the gear within a second in training and never in an evaluation, and training would never see the problem.

**An action without effect is not learned from.** The brake in flight and the gear once commanded are masked: they are neither drawn nor
counted in the learning formula. Otherwise the learner would credit or blame a brake value that did nothing.

## 6. The networks

Two networks read the observation ([network.json](../../Examples/FlightControl3D/projects/Fleet/network.json)). Each has two hidden
layers of 128 `tanh` units. They share no weights.

- The **actor** decides. It outputs five means and one number for the gear. The width of each draw (its standard deviation) is a learned value too, the
  same in all situations.
- The **actor sees less than the critic**. It does not read its side offset, its error from the glide plane, its speed to the right and its heading relative to the runway. Its commanded
  direction already says where to go. When it read them, it learned on the first levels that the runway is always straight ahead, and on the first circuit it turned back to the runway
  instead of obeying the command.
- The **critic** only judges. It needs the whole situation, and reads the 37 values. It predicts the total reward still to come from a situation. It is used during training and
  not needed to fly.

Evaluation and inference use the actor *without* random draws: the means, and gear down when its number is zero or more.

## 7. How PPO is applied

PPO stands for Proximal Policy Optimization. One *update* does this:

1. **Fly.** The actor flies 32 768 actions with random draws around its means. That is about 55 minutes of simulated flight, shared between the six aircraft in turn. The draws are how it tries
   new things.
2. **Compare.** For each action, compute the *advantage*: did things go better or worse than the critic expected?

   ```text
   delta_t = r_t + gamma * V(s_t+1) - V(s_t)
   A_t     = delta_t + gamma * lambda * A_t+1
   ```

   `r` is the reward and `V` the critic. This is Generalized Advantage Estimation (GAE).
3. **Adjust the actor, but not too much.** Make actions with a positive advantage more likely, the others less likely. PPO limits the change:

   ```text
   ratio     = new probability of the action / old probability
   objective = min(ratio * A, clip(ratio, 1 - 0.2, 1 + 0.2) * A)
   ```

   Once an action has become 20 % more likely, there is nothing more to gain from it in this update. The data was flown by the old actor and says little about
   a very different one: a big step could destroy a landing that took hours to learn.
4. **Adjust the critic** so that its predictions get closer to what was really obtained.
5. **Throw the flights away** and start again with the new actor.

### Every setting of training.json

The file is [training.json](../../Examples/FlightControl3D/projects/Fleet/training.json).

| Setting | Value | What it does here, and why |
|---|---:|---|
| `gamma` | 0.9997 | How much the future counts. The horizon is about 1 / (1 - 0.9997) = 3300 actions, so 5 to 6 minutes. A circuit lasts from 3 minutes (A-4) to 15 minutes (Cessna): with 0.999, or 100 s, the landing at its end weighed almost nothing. With the common 0.99 the agent would not know that landing is the goal |
| `lambda` | 0.98 | How far a surprise is spread back over earlier actions: about 5 s here. With 0.95 it was about 2 s. A turn far from the ground then looked good because it delayed the crash, before the critic had learned its cost, and the agent learned to turn back |
| `rollout_steps` | 32768 | Actions flown per update. A holding episode takes about 4500 actions; an earlier value of 8192 held only one or two, too few to judge a change |
| `minibatch` | 4096 | Actions per gradient step: 8 steps per pass. Large groups average out the noise of single flights |
| `epochs` | 4 | Passes over the same flights: at most 32 gradient steps per update. More passes use the data better but move further from the actor that flew it |
| `actor_learning_rate` | 0.0003 | Size of one actor step (Adam optimizer) |
| `critic_learning_rate` | 0.0005 | Same for the critic |
| `clip` | 0.2 | The 20 % limit of step 3 |
| `target_kl` | 0.02 | A second safety. If a minibatch shows that the actor has moved too far (a sampled KL distance of 1.5 x 0.02 or more), its actor step is skipped; the critic still learns |
| `entropy_coefficient` | 0.002 | A small bonus for staying random, so that exploration does not vanish too early |
| `initial_log_std` | -2.0 | First width of the draws: exp(-2) = 0.14 on a range of -1 to 1. Small tries around a flight that already descends |
| `minimum_log_std` | -3.5 | The width never goes under 0.03: there is always some exploration |
| `maximum_log_std` | -1.0 | The width never goes over 0.37: the entropy bonus cannot turn the controls into noise |
| `value_normalization` | `"running"` | The critic learns returns scaled by their running mean and spread. They range from about -30 to +20 here: without it, the rare bad flights dominate its learning |
| `seed` | 42 | Start of the random numbers of the learner (weights, draws, shuffling) |

Settings that are not in the file keep the defaults of PPOStudio: one environment at a time, constant learning rates and no gradient clipping.

PPO reads `training.json` only. `config/scenario.json` lists the scenarios, one file per aircraft. The `training` section of each holds the seed, the budget, the checkpoint and
resume settings and `startScale`. The environment takes one setting from `training.json` too, `gamma`, for the shaping of the next
chapter: the rewards always discount as the learner does.

## 8. The reward

### What we want, and what guides

Three *events* say what a good flight is:

| Channel | Weight | Paid |
|---|---:|---|
| `Stop` | +10 | once, when the stop is confirmed; less if the touchdown was on the margin |
| `Touchdown` | +5 | once, at the first safe contact, multiplied by its quality |
| `Crash` | -5 | once |

The quality of a touchdown is a product of four factors between 0 and 1: on the runway and not on its margin; within the first 900 m; soft; not too fast. A
product means that a very hard contact cannot be saved by a perfect position.

The crash costs less than a landing brings. With a perfect touchdown and ignoring everything else, trying to land pays
from one success in four: 15 x 0.25 = 5 x 0.75. With a much larger penalty, an agent that crashes often at first would learn to avoid the runway.

These events are rare. A beginner crashes many times before it sees one. Four other channels speak at every step:

| Channel | Weight | Kind | Says |
|---|---:|---|---|
| `Path` | 4 | potential | you are getting closer (along the route if there is one) |
| `VerticalSpeed` | 2 | potential | your descent rate is the right one |
| `Speed` | 2 | potential | in the air: your speed is right; on the ground: you are slowing down |
| `Direction` | 2.012 | cost per second | you are not flying where the guidance points |

### The danger of a simple bonus

Suppose we pay +1 for each 100 m closer to the runway. The agent could fly 100 m forward, turn back for free, and do it again forever. It would earn more than by landing. This
is called *reward hacking*. The usual cure is a **potential**.

### Potential-based shaping, and why it is safe

Give each situation a height on an imaginary hill, `Phi(s)`. Near the goal the hill is high. The reward is the change of height:

```text
F = gamma * Phi(s') - Phi(s)
```

Going up pays, coming back down costs the same (almost the same: `gamma` makes a loop slightly losing for a positive potential). So a loop brings no profit.

There is a stronger result (Ng, Harada and Russell, 1999): adding `F` does not change which behaviour is the best. The proof is short. Add up all these terms over an
episode, with the usual discount:

```text
  [gamma Phi(s1) - Phi(s0)]
+ gamma   [gamma Phi(s2) - Phi(s1)]
+ gamma^2 [gamma Phi(s3) - Phi(s2)]
+ ...
= -Phi(s0) + gamma^T Phi(s_end)
```

Each term cancels one of the next line. If the potential of the final state is zero, only `-Phi(s0)` remains. It depends on where the episode started and on
nothing the agent did. Every strategy receives the same extra amount, so their ranking stays the same. The potential changes *how fast* the agent learns, not *what* is best.

The code follows the two conditions of this proof:

- `Phi` is zero after a stop, because the episode is really over.
- `Phi` is kept after a timeout. The flight was cut from outside, so PPO asks the critic what would have come next, and the potential must agree with it.

One exception is deliberate: **a crash keeps its `Path` potential**, so it costs less near the runway than far from it. By the proof above, this changes what is best,
and that is the aim. With zero, every crash costs the same wherever it happens, while each second of flight may cost `Direction`. An agent that cannot land yet
then gains by crashing sooner, and it learned exactly that: over 200 updates its flights went from 19 to 11 seconds while its score rose, and it never reached the
runway. A landing remains far better than any crash. This alone does not always start the learning: `Direction` closes the door for good, as explained below.

The physics runs 10 steps inside each action, so the shaping is computed 10 times with `gamma^(1/10)`. The sum over an action is exactly
`gamma * Phi(next) - Phi(now)`, which is what PPO needs. If a timeout falls in the middle of an action, a small correction keeps this true. Tests check
the cancellation, also on real JSBSim flights.

The three potentials are:

```text
Path:           4 * 1500 / (1500 + distance)           on the ground: 4
VerticalSpeed: -2 * min(|error| / 2 m/s, 1)            on the ground: 0
Speed:         -2 * min(|error| / 10 m/s, 1)           on the ground: 2 * (1 - min(speed / 52, 1))
```

`Path` has the shape of a hyperbola so that it still rises a little at 15 km. It stays at its maximum on the ground: a distance signal there could contradict
"stop". `Speed` at the end of a good flight (zero error) equals `Speed` at the start of the roll (52 m/s), so touching down causes no artificial jump.

Together the three potentials stay between -4 and +6, a span of 10, below the 15 points of a perfect landing.

### Why Direction is not a potential

`Direction` is a real cost: every second of flight in the wrong direction costs `2.012 * (1 - cos(angle)) / 2`. It does change what is best, on purpose. It says
"do not wander". It must remain small, or crashing early becomes a way to stop paying. With the 10-degree limit of the circuit command,
the horizontal part stays near 0.015 per second or below, so about 1.5 even over an endless route, against 5 for the crash.

**A crash also pays for the flight it cuts short.** In its first flights the agent rolls over within about ten seconds. Each of these seconds costs
`Direction`, so the cheapest way out is to dive at once, and some trainings stayed there for good: it depended on the seed. A crash in flight therefore pays one
second of `Direction` for each second that is missing to reach 20 s flown the right way. Holding the course one second longer now always pays, and diving
sooner never does. A flight that stops on the runway never meets this rule.

The cost is also bounded. A flight that has flown the wrong way for 10 s in total, or has lost 2 km of its way to the runway again, is *lost*, and ends as a crash. Before this rule, an aircraft that ignored the turn of a holding lap flew
on for up to 15 minutes. One such flight took a quarter of the actions of an update and cost several hundred points, which hid the other flights from the critic.

## 9. The start ladder and the curriculum

A beginner cannot learn from a 14 km approach: it crashes long before the runway and never meets the good rewards. The training therefore begins
near the goal and moves away. This is a *curriculum*.

![Tracks of evaluation flights at several levels of the start ladder](../images/flightcontrol3d/t6-start-ladder.png)

*Tracks of the confirmation flights, seen from above. The first levels are short and nearly aligned; the later ones come from the side, fly a circuit or a holding lap.*

There are 13 levels:

| Level | Name | Start |
|---:|---|---|
| 0 | `approach-1` | 1.5 to 3 km, on the axis and on the glide plane |
| 1 to 4 | `approach-2` to `approach-5` | further, wider, less aligned, step by step |
| 5 | `approach-6` | 7 to 14 km, 2.5 to 12 degrees off the axis, heading within 20 degrees, height within 60 m |
| 6 | `offset` | 7 to 9 km, 8 to 12 degrees off the axis, heading up to 60 degrees |
| 7 | `high-far` | 12 to 17 km, 150 to 500 m above the glide plane |
| 8 | `downwind` | beside the runway, flying the wrong way: a circuit with 3 gates |
| 9 | `holding` | one lap of a waiting oval 10 km away, 11 gates, then the approach |
| 10 | `swell` | 7 to 9 km, the deck heaves |
| 11 | `moving-deck` | 7 to 9 km, the deck heaves and advances at 6 m/s |
| 12 | `runway-heading-offset` | 3 to 7 km on the axis, first heading 0 to 10 degrees off |

The scenario of each aircraft (for the T-6 [config/t6texan2.json](../../Examples/FlightControl3D/projects/Fleet/config/t6texan2.json), `training.startScale`) says what a level *is*. The curriculum
([curriculum.json](../../Examples/FlightControl3D/projects/Fleet/curriculum.json)) says *when* to go to the next one.

**The next level is earned.** The agent is promoted when at least 51 of 60 training flights that started in the air end with a stop (85 %). The count then starts again from zero, passed or not.
Training flights draw their controls at random around the decision, so they fail more often than the same agent in an evaluation: with 92 % required, an agent that stopped 94 % of its
evaluation flights stayed 380 updates at the same level.
Starts on the ground do not count, because they test only the brakes.

**Old levels are kept.** At level `L`, a start is drawn as `L * sqrt(u)` with `u` uniform between 0 and 1. The present level is practised the most, but the
easier ones always come back. With only the new level, the network would forget the old ones.

**One airborne flight in five is a preview.** It is drawn from the whole scale, circuits included, whatever the present level, and it does not count for the promotion.
Without previews the network only sees direct approaches for a long time, and learns to steer by its place beside the runway. On the first circuit it then turns back to the
runway at once instead of flying away first, and more training does not correct it.

**15 % of the episodes start already rolling** on the runway at 12 to 35 m/s. At the beginning almost no flight reaches the runway, so without these starts
the braking part would get no practice.

**The last level is never left**: at level 12 all levels are in the mix, and this is called the *full task* (difficulty 1).

Each corner of each start area is also flown in a test by a simple point that obeys the guidance with a normal bank. If it could not line up in time, no agent could, and the curriculum
would wait there forever.

## 10. Evaluation and BEST

A training score says little: the actor is still drawing at random, and the level changes. Every 10 updates, training pauses and the
`validation` suite plays 20 flights of each of the six aircraft with other seeds, without random draws and without learning.

- For each aircraft, the first 15 % of the flights start on the ground. The others are spread evenly from the easiest start to the present level. The same seeds are used every time, so two
  campaigns can be compared.
- The campaign **passes** when at least 95 % of the flights of each aircraft stop: 19 of 20. With 18 of 20, an agent passed although its Cessna missed the moving deck half of the time.
- It reaches its **goal** when it was also played on the full task. Passing an easy level is not enough to finish the training.

The **BEST** is the best campaign that passed, with its network. A later curriculum stage always wins, since a score at an easy level does not compare with one at a hard level. At the same stage: higher
difficulty, then more stops, then a shorter stop distance. The latest network can be worse than the BEST, because learning is not a straight line. This is why both are kept.

Twenty flights are few: one more or less changes the verdict. A second suite, `confirmation`, plays 100 flights of each aircraft and asks for 90 stops, with seeds that play no part in training or in the choice of the BEST.

## 11. Results

Versioned BEST models, 100 seeds never used in training, full task, no random draws.

**T-6** (update 870)

| Measure, 100 flights | Value |
|---|---:|
| Stopped on the runway | 95 % |
| Crashed | 2 % |
| Cut by a limit | 3 % |
| Stopped, among the 85 flights that start in the air | 94.1 % |
| Mean touchdown after the threshold, airborne starts only | 66 m |
| Mean stop after the threshold | 548 m |

![Touchdown points and descent rates of 100 T-6 flights](../images/flightcontrol3d/t6-touchdowns.png)

*The 80 landings of the T-6 that began in the air and ended with a stop. They are gentle, but all come before the aim point, 286 m after the threshold.*

**PC-7** (update 610)

| Measure, 100 flights | Value |
|---|---:|
| Stopped on the runway | 89 % |
| Crashed | 11 % |
| Cut by a limit | 0 % |
| Stopped, among the 85 flights that start in the air | 87.1 % |
| Mean touchdown after the threshold, airborne starts only | 367 m |
| Mean stop after the threshold | 746 m |

The PC-7 is below the 92 % required, so this campaign **does not pass**. The PC-7 project has no `confirmation` suite: for this
measure, the T-6 suite was copied into a temporary copy of the project, which is not in the repository.

The average hides where the failures are. Splitting the 85 airborne flights of each campaign by level gives:

| Starts | Flights | T-6 stops | PC-7 stops |
|---|---:|---:|---:|
| approach levels | 35 | 35 | 35 |
| `offset` | 7 | 7 | 7 |
| `high-far` | 7 | 7 | 7 |
| `downwind` | 7 | 6 | 3 |
| `holding` | 7 | 7 | 0 |
| `swell` | 7 | 6 | 7 |
| `moving-deck` | 7 | 4 | 7 |
| `runway-heading-offset` | 8 | 8 | 8 |

Seven flights per stage are too few for a precise rate, but two weak points are clear:

- **The T-6 sometimes never lowers the gear.** All five of its failures (two crashes and three cut flights, on a `downwind`, a
  `swell` and three `moving-deck` starts) began with the gear up and never asked for it. The other 12 gear-up starts of the
  100 flights lowered it and stopped. The two crashes are belly contacts on the runway, 1763 m and 1187 m past the threshold.
  The three cut flights never touch: after the first 300 m of runway they fly 3 to 7 m above the deck, at about 45 m/s
  relative to it, and on to the 18 km limit.
- **The PC-7 has not mastered the circuits.** All its holding flights crash, and four of seven downwind ones. See chapter 13.

The T-6 also touches early: about 66 m after the threshold on average over the airborne starts that
touched down, and the PC-7 about 367 m after it. The `Touchdown` reward does not ask for the aim point. Any contact on the runway before 900 m gets the full
position factor, so the short landing is allowed, but it leaves little margin.

## 12. Run it and watch it

### With the Studio (Windows)

`Lancer_FlightControl3D_Curriculum_Release.bat` builds the libraries, updates [`install/release`](../../README.md#le-dossier-installrelease) and opens the project in PPOKit Studio. `build/release` must have been configured before. Then:

- **Play** makes the BEST fly. It does not learn.
- **Evaluate** plays the validation suite.
- **Train** continues the training from the latest checkpoint and overwrites it, in `install/release` only. To get the versioned agent
  back, delete the folder `checkpoints/` of the project there, then start the launcher again.

### With the command line

Build once from the root of the repository (CMake 3.24 or newer):

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --config Release --target project_dlls --parallel 2
cmake --install build/release --config Release
```

The first command downloads PPOStudio, the third one fills `install/release`: the programs in `bin/`, and a copy of each project with its libraries. Type the next
commands there, after `export PATH="$PWD/bin:$PATH"` on Linux.

```sh
# Watch the BEST. 0.1 is about real time, 0.002 is accelerated.
ppokit-run play --project Examples/FlightControl3D/projects/Fleet --realtime --step-seconds 0.1

# Measure it on the 600 confirmation flights. Exit code 3 means "played, but did not pass".
ppokit-run eval --project Examples/FlightControl3D/projects/Fleet --best --suite confirmation

# Record the validation flights to look at them later.
ppokit-run eval --project Examples/FlightControl3D/projects/Fleet --best --suite validation --replay

# Train up to 100 more updates, or stop at the first validation that reaches its goal.
ppokit-run train --project Examples/FlightControl3D/projects/Fleet --updates 100 --until-passed validation
```

To see a live run or a recording, open the viewer with the view of the project (`.dll` on Windows, `.so` on Linux):

```sh
ppokit-viewer --view Examples/FlightControl3D/projects/Fleet/runtime/flight_visualiser.so
ppokit-viewer --view Examples/FlightControl3D/projects/Fleet/runtime/flight_visualiser.so \
  --replay Examples/FlightControl3D/projects/Fleet/checkpoints/evaluation_validation.ppkr
```

### What the viewer shows

The top is the 3D scene, with three cameras: behind the aircraft, a wide view of the runway and the flight, and the runway end. Under it, the approach
profile compares the aircraft with the glide plane. The panel has four tabs: `Flight`, `Controls` (with the reward of each channel in this episode), `Diagnostics` (inputs and outputs that are
stuck at their limits) and `Crash` (every limit that was broken in the last crash). The view only draws: it cannot change the flight.

## 13. Why one network can fly them all

Nothing in the inputs names the aircraft. Three things make the same decision right for a Cessna and for an A-4:

- **The speed is relative.** The block `speed_range` gives the place of the airspeed between the stall speed and the maximum speed of the moment. The limits come from
  [flight_airspeed_range.hpp](../../Examples/FlightControl3D/RL/Observation/flight_airspeed_range.hpp) and the data of each aircraft. They move with the flaps and the gear. On the ground the
  value stays at -1.
- **The controls are relative.** The same output means "no change from the trim" for all, and each aircraft has its own trim, measured by `flight_trim`.
- **The flights are mixed.** The six aircraft fly in turn during the whole training, so none is learned, then forgotten.

An evaluation counts each aircraft apart (`c172_stopped`, `t6_stopped`...): a good one cannot hide a weak one.

**All six are taught.** In a first training from zero, the T-37 and the OV-10 flew only in the evaluations. After 210 updates the four others landed, the T-37 touched down 1 to 4 m/s too
fast, and the OV-10 flew parallel to the runway, 120 to 180 m beside it. Relative speed and trim carry most of the skill to a new aircraft, not all of it.

**Two ways to trim.** JSBSim solves a trim with time stopped. The turboprop of the PC-7 then keeps the power of its present rotation speed: moving the throttle changes nothing and the
solver fails. `flight_trim` also flies the aircraft with simple controllers for 150 s, waits until it is steady and averages the controls for 40 s. On the T-6 both methods agree within 0.005.

**The F-16 was tried and left out.** Its flight control system filters the controls and moves the flaps alone: never taught, it crashed on almost every approach.

**Speed limits of the A-4 and the OV-10** are orders of magnitude, no published source was found. Those of the Cessna and the T-37 come from study cards of pilots. See
[flight_aircraft_performance.hpp](../../Examples/FlightControl3D/Simulation/flight_aircraft_performance.hpp).

## 14. Limits

- **It is a game.** The flight models come from JSBSim, but the runway, the limits and the scoring are simple rules of this project. Nothing here applies to a real aircraft.
- **There is no wind, turbulence or failure**, and the agent sees exact values without sensor noise.
- **The guidance is part of the skill.** The agent follows a reference; it does not plan a circuit alone. Another circuit needs another route in the code.
- **The deck stays level.** It advances and heaves but does not roll or pitch. The network is not told the swell.
- **The gear is never raised**, and the flaps are chosen by the phase, not by the agent.
- **A result belongs to its seeds and its starts.** The success rate is for this mix of starts, not for any landing. A unit test proves that the rules work, never that an agent has learned.
- **One seed.** The training was done from zero with one seed of the learner and of the environment. The CI uses that seed by default, so that two runs of the same code can be compared.

## Read next

- [Reference](reference.md): modules, sequence of a step, all tables, "I want to change X", CI.
- [flight_mission.cpp](../../Examples/FlightControl3D/RL/Environment/flight_mission.cpp): the rules of the game in one file.
- [flight_reward.cpp](../../Examples/FlightControl3D/RL/Rewards/flight_reward.cpp): the reward formulas.
- [Who owns which project and model](../models-and-projects.md).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
