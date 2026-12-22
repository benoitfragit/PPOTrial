# T6 exploration study

Protocol written before the first run. It changes no repository setting.

**Question.** From scratch, the T6 sometimes stays at the first curriculum stage for a long time
(update 1098 in run 50746518314, 184 in run 50762745646). Does keeping more exploration make it
leave that stage sooner?

| Arm | Single change in `training.json` | Meaning |
|---|---|---|
| `base` | none | `minimum_log_std` -3.5, `entropy_coefficient` 0.002 |
| `floor` | `minimum_log_std` -2.0 | the action deviation cannot fall below its initial value |
| `entropy` | `entropy_coefficient` 0.01 | five times the bonus for exploring |

**Runs.** 18 seeds (2001 to 2018), the three arms on each, 500 updates, stopped earlier only if the
validation suite passes. The seed changes the environment alone; the network seed stays 42. The
arms of one seed share the build, the machine and the environment seed.

**Main measure.** Take-off: first update that is no longer at stage `approach-1`. A run still there
at update 500 counts as 501.

**Decision.** Each arm is compared with `base` seed by seed (exact signed-rank test, two-sided,
Holm correction for the two comparisons). An arm goes to a confirmation on new seeds if its
adjusted p is below 0.05, its median take-off is at least 10 % sooner and it leaves no more runs at
the first stage than `base`. Otherwise it is not retained. No setting changes before that confirmation.
Without the 54 runs, there is no decision.

**Descriptive only.** Noise-free landing: first evaluation whose `airborne_stopped.rate` reaches 0.92
(promotion is judged on noisy training episodes, which can delay `floor` at equal skill). Last stage, validation, final `stopped.rate`, entropy at update 100.

**Limits.** One task and one network seed. About one start in five is expected to be slow, so
18 seeds cannot prove that slow starts disappear; the test is about the delay.
`floor` changes little before a usual take-off, because the deviation has fallen little by then. Small
gains can be missed: "not retained" does not mean that exploration has no effect.
