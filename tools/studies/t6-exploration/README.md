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

## Result, 22 December 2026 (run 51057803499, 54 runs, none failed)

| Arm | Median take-off | Still at the first stage at 500 | Median noise-free landing | Validated by 500 |
|---|---|---|---|---|
| `base` | 212 | 7 of 18 | 355.5 | 1 of 18 |
| `floor` | 147 | 5 of 18 | 150 | 4 of 18 |
| `entropy` | 194 | 2 of 18 | 200 | 3 of 18 |

- `floor`: sooner on 10 seeds, later on 3, equal on 5; median 31 % sooner; adjusted p 0.0337. **To confirm.**
- `entropy`: sooner on 14 seeds, later on 2, equal on 2; median 8 % sooner; adjusted p 0.0374.
  **Not retained**: the rule asks for 10 %. It left the fewest runs at the first stage, which
  the rule does not reward; that is an observation, not a proof (5 seeds rescued, 0 lost).

The figures were recomputed from the raw journals by a separate script.

## Confirmation, written before its first run

Same build, budget, arms and measure, on 20 new seeds (3001 to 3020). One decision, on `floor`:
confirmed if its two-sided exact signed-rank p is below 0.05, its median take-off is at least 10 %
sooner and it leaves no more runs at the first stage than `base`. `entropy` is run again for
description only. The two campaigns are not pooled for the decision.
