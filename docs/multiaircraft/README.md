# MultiAircraft: one network for several aircraft

One neural network lands six different aircraft, from the Cessna 172 (30 m/s in approach) to the A-4 (78 m/s). Two of them, the T-37 and the
OV-10, never flew in its training.

The flights, the rewards, the curriculum and the view are those of [FlightControl3D](../flightcontrol3d/README.md): read its guide first. The T6
and PC7 projects do not depend on this example.

## Results

600 new flights, 100 per aircraft, seeds never used in training nor to choose the model. Stopped on the runway:

| | Approach speed | Taught | Stopped |
|---|---:|---|---:|
| Cessna 172 | 30 m/s | yes | 100 % |
| PC-7 | 45 m/s | yes | 98 % |
| T-37 | 49 m/s | **never** | 100 % |
| T-6 | 52 m/s | yes | 98 % |
| OV-10 | 67 m/s | **never** | 95 % |
| A-4 | 78 m/s | yes | 100 % |

The 9 failures: 7 circuits never finished (2 of the T-6, 2 of the PC-7, 3 of the OV-10) and 2 crashes of the OV-10 in the holding laps. A first
campaign of 100 other flights per aircraft, on the same weights to within the rounding of one last update at a learning rate of 1e-7, gave 94 to 100 %.

## How it works

- **The network is not told which aircraft it flies.** It receives the inputs of FlightControl3D without the airspeed error. Instead, the
  `dynamic_range` block `speed_range` gives the place of the airspeed between two limits that the environment gives at each decision: -1 at
  the stall speed with the present flaps, +1 at the maximum speed with the present flaps and gear.
- **On the ground** that input is constant, at -1.
- **Each aircraft has its own trim**, measured by `flight_trim`: the same output means "no change from the trim" for all. With the trim of the
  T-6 for everyone, the network had to fight it all the time (see below).
- **Training** flies the C172, the T-6, the PC-7 and the A-4 in turn. An evaluation flies the six aircraft, with one metric for each, and
  the gate counts the four taught aircraft separately.

## What the block changes

These two comparisons were made before the last settings: all the aircraft had the trim of the T-6, so that the network had no other hint
of its aircraft, and the gear decision was not corrected. The same network, the same start and the same training, with the block or with the three raw speeds in its place, scaled by a running
normalization. 40 updates of short flights, then 20 new short flights per aircraft:

| Stopped, of 20 | C172 | T-6 | PC-7 | A-4 | T-37 (new) | OV-10 (new) |
|---|---:|---:|---:|---:|---:|---:|
| with the block | 20 | 20 | 3 | 20 | 20 | 19 |
| with the raw speeds | 0 | 20 | 20 | 3 | 20 | 3 |

81 updates, the last 40 on all the flights, then 30 new flights per aircraft:

| Stopped, of 30 | C172 | T-6 | PC-7 | A-4 | T-37 (new) | OV-10 (new) |
|---|---:|---:|---:|---:|---:|---:|
| with the block | 28 | 25 | 11 | 27 | 11 | 26 |
| with the raw speeds | 2 | 27 | 7 | 5 | 22 | 5 |

The block carries what was learned at one speed to aircraft much slower or faster. It is not better everywhere: the PC-7 learned later with it,
and the T-37, as fast as the T-6, did better without it in the second table. These are runs of one training seed; a second seed gave the same picture on the
short flights.

A hand-written rule (airspeed minus 1.385 times the stall speed) holds the speed about as well as the block before any training. The block gives it without writing it.

## Three traps, and what they cost

Stopped, 100 new flights per aircraft at each line:

| | C172 | T-6 | PC-7 | A-4 | T-37 | OV-10 |
|---|---:|---:|---:|---:|---:|---:|
| first model | 93 % | 78 % | 80 % | 78 % | 77 % | 76 % |
| gear decision corrected | 93 % | 94 % | 93 % | 99 % | 93 % | 92 % |
| own trims, longer horizon | 100 % | 99 % | 99 % | 100 % | 99 % | 94 % |

**The gear.** In training the gear is drawn at every decision, ten times per second, until it is commanded down. With a probability of 0.3 it
is down within a second or two, so nothing pushes the network above 0.5. In an evaluation the gear comes down only above 0.5: some flights
that start with the gear up kept it up until the landing. More training does not correct that, because training never sees the problem.
`tools/flight/shift_gear_decision.py` adds 2 to the bias of that output: 0.3 becomes 0.76.

**The trim.** The T-6 network, before any other training, stopped 23 of 30 flights of the C172 with the trim of the C172, and 5 of 30 with the
trim of the T-6. For the A-4: 21 and 7.

**The horizon.** A circuit lasts from 3 minutes (A-4) to 15 minutes (C172). With a `gamma` of 0.999 and ten decisions per second, a reward
counts for about 100 seconds: the landing at the end of a circuit weighed almost nothing. Training lost the circuits that the T-6 network knew, whatever
the share of circuits. With a `gamma` of 0.9997 (about 5 minutes) and a `lambda` of 0.995, the same training learned them: of 7 circuits, the PC-7 and the
T-37 went from 1 to 6 and 7. The two values were changed together: which one matters most was not measured.

## Train it again

The block needs a PPOStudio version that has `dynamic_range`. The version pinned in this repository does not have it yet: build with
`-DPPO_PPOSTUDIO_DIR=<installed SDK>`.

```sh
# 1. a first checkpoint of the Fleet project gives the header; then the weights of the T-6 replace its own
ppokit-run train --project <Fleet> --fresh --updates 1
python3 tools/flight/start_fleet_from_t6.py <T6>/checkpoints/best/training.ppokit \
    <Fleet>/checkpoints/latest/training.ppokit training.ppokit     # the same for policy.ppokit
# put the two files alone in <Fleet>/checkpoints/latest, without the other files of checkpoints/
# 2. short flights, then all of them
ppokit-run train --project <Fleet> --resume --curriculum-stage approach-2 --updates 40
ppokit-run train --project <Fleet> --resume --curriculum-stage runway-heading-offset --updates 150 --evaluate-every 10
# 3. the gear decision, on training.ppokit and policy.ppokit of the model kept
python3 tools/flight/shift_gear_decision.py policy.ppokit shifted-policy.ppokit
# 4. the circuits, then a validation
ppokit-run train --project <Fleet> --resume --curriculum-stage holding --updates 70
```

The versioned model did not follow exactly these lines. What differs:

- its steps 1 to 3 used the trim of the T-6 for all, `gamma` 0.999 and `lambda` 0.98;
- between steps 3 and 4, its weights were mixed: 70 % of that model and 30 % of the T-6 start, which still knew the circuits;
- in step 4, the stages `offset` and `high-far` were replaced by circuits, so that about half of the flights in the air were circuits. The first 10 updates
  trained the critic almost alone (`actor_learning_rate` 1e-6), because the horizon had changed.

The whole sequence with the present settings, from the start, was not tried.

## Limits

- **The F-16 was tried and removed.** Never taught, it crashed on almost every approach: 16 stops of 100 with its own trim, 15 of them from flights that start on the runway. Its
  flight control system filters the controls and moves the flaps alone.
- **Speed limits of the A-4 and the OV-10:** orders of magnitude, no published source found. Those of the C172 and the T-37 come from
  pilots' study cards. See `flight_aircraft_performance.hpp`.
- **One lineage of training.** The recipe was not repeated with another seed. In earlier runs the PC-7 was learned, then lost.

## Where the code is

| File | What it holds |
|---|---|
| [fleet_environment_library.cpp](../../Examples/MultiAircraft/RL/Environment/fleet_environment_library.cpp) | the list of the aircraft, and how many are taught |
| [mixed_environment_library.hpp](../../Examples/MultiAircraft/RL/Environment/mixed_environment_library.hpp) | who flies, the speed limits given to the network, one metric per aircraft |
| [flight_aircraft_performance.hpp](../../Examples/FlightControl3D/Simulation/flight_aircraft_performance.hpp) | mass, lift and speed limits of each aircraft, with their sources |
| `Examples/MultiAircraft/projects/Fleet/config/` | one scenario per aircraft |
