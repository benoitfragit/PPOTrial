# Cloudbreak: training, CI and reference measurements

This page holds the operating details: the curriculum, the rules that protect what was learned, the CI workflow and
what scripted references achieve. The models themselves are in [pilot.md](pilot.md) and [copilot.md](copilot.md).

## Curriculum of the copilot

A curriculum is a list of stages, from easy to hard. A stage is passed when its criterion is met, then the next one
starts. The list is [curriculum.json](../../Examples/Cloudbreak/projects/Cloudbreak/curriculum.json); it has 30 stages.

| Order | Stages | What is new |
|---|---|---|
| 1 | `1v0`, `1v1`, `2v0`, `3v0`, `2v1` | patrol and first fights, mixed early; `1v1` and `2v1` launch for the team |
| 2 | `1v1-free`, `2v1-free` | the copilot decides when to launch; varied and delayed starts |
| 3 | `1v1-fighter`, `2v1-fighter`, `2v2-rookie`, `2v2` | Reds that attack |
| 4 | `3v2`, `3v3`, `3v3-zones`, `3v3-consolidation` | three aircraft, then hostile zones |
| 5 | `4v0`, `4v0-confirmation`, `4v3`, `4v4`, `4v4-consolidation` | four aircraft |
| 6 | `5v0` to `5v5-consolidation`, `6v0` to `6v6-consolidation` | five and six aircraft |
| 7 | `sp-3v3`, `sp-6v6` | self-play against a frozen copy |

| Criterion | Stages |
|---|---|
| `success.rate` of the `validation` suite at least 0.75 (26 episodes) | most stages |
| 300 updates | the `*-consolidation` stages |
| 3 generations (`sp-3v3`), 8 generations (`sp-6v6`) | self-play: each new BEST that beats the opponent is one generation |

Why the early mix of patrol and combat: a copilot that had mastered patrol alone stayed near 30 percent at `1v1`,
while a new copilot learned it quickly (decision 154).

### Rehearsals

Stages already passed are played again, by weights (`rehearsal_weights`). Updates go to one stage at a time, in blocks
of 2 updates (`block_updates`), counted from the start of the run (`rehearsal_clock: run`).

Why: without them the team forgets. Patrol collapsed when it was not replayed often enough during larger fights
(decisions 162 and 164). Why blocks counted from the start of the run: when the count restarted at each promotion,
low-weight rehearsals were never reached (decision 174). Why blocks of 2: the same shares, five times more often
(decision 175).

### Smoke of a stage

A smoke checks that a stage trains, saves and resumes, not what it learns. CTest runs one for every stage of both
curriculums:

```bash
ctest --test-dir build/release -R "stage_smoke|Cloudbreak_train_smoke" --output-on-failure
```

By hand: copy the installed project, lower `rollout_steps` and `epochs` in its `training.json`, then run
`ppokit-run train --project <copy> --fresh --curriculum-stage <stage> --one-curriculum-stage --updates 2` followed by
`ppokit-run train --project <copy> --resume --updates 1`.

## Curriculum of the pilot

16 stages: level flight, speed, climb, turns of 45 then 90 degrees, 90 degree turns at set speeds from 340 to 420 m/s,
then mixed goals and waypoints. Each is promoted when the two gates of its `validation` suite pass:
`flight_held.rate` at least 0.96 and `success.rate` at least 0.92. See [pilot.md](pilot.md).

## CI workflow

[cloudbreak-training.yml](../../.github/workflows/cloudbreak-training.yml) is started by hand ("Run workflow"). A
`prepare` job builds and tests the sources once, then up to ten training jobs follow each other, each resuming the
artifact of the previous one. It works on a copy of the project and pushes nothing.

| Input | Role |
|---|---|
| `mode` | `train`: the curriculum, resumable; `smoke`: 3 updates at one stage, then 1 resumed update |
| `project` | `Cloudbreak` (copilot, default) or `CloudbreakPilot` |
| `max_minutes` | training budget of the whole run: 900 at most, and at most ten jobs of `segment_minutes` |
| `segment_minutes` | training minutes of one job, 30 to 300 (default 300) |
| `from_scratch` | start from nothing instead of the repository's checkpoint |
| `resume_run_id` | resume the artifact of an earlier run of the same project |
| `start_stage` | `train`: move a checkpoint's network and optimiser to this stage, even if the curriculum changed |
| `start_model` | with `start_stage`: `BEST` (default) or `LATEST` |
| `confirm_only` | no training: play the `validation` suite on the LATEST, then the recalls, and the copilot's final suite |
| `stage` | `train`: last stage to pass (empty: all); `smoke`: the stage (empty: the last one) |
| `environments` | collection environments (0: those of `training.json`) |
| `curriculum` | `complet` (default), or `strategique`: `1v0` to `6v6-consolidation` with a new copilot |
| `threshold` | copilot only: promotion threshold of every `success.rate` stage, in percent (default 75) |

Adding the label `cloudbreak-smoke` to a pull request runs a smoke of the last stage.

Why short jobs: a job's log is readable only at its end. Why `start_stage` exists: the training state records the
curriculum plan, and `train` refuses to resume another plan. A changed curriculum therefore needs a transfer of the
weights (decision 159). A changed `threshold` changes the plan too. A checkpoint of an older task contract does not load
at all: that model is trained again from scratch.

The job summary gives the policy SHA-256, the stage really evaluated, the pilot, the seeds, each gate, each aggregate
(the causes of failure included) and each reward channel of the last update.

### Artifact and resuming

The artifact `cloudbreak-training-<project>` holds `<project>/checkpoints/` (LATEST, BEST, reports, `metrics.jsonl`,
`curriculum-status.json`, replay, recall reports) and the logs.

| From | To | How |
|---|---|---|
| CI | CI | run again with `resume_run_id` set to the previous run number |
| CI | local | replace the `checkpoints/` of the project of `install/release` with the artifact's, then `ppokit-run train --project <p> --resume --until-curriculum` |
| local | CI | copy `checkpoints/latest/`, `generation.json`, `environment_state/`, `curriculum-status.json` into the repository and commit them; run without `from_scratch` or `resume_run_id` |

Two examples of inputs:

```text
project=Cloudbreak mode=train from_scratch=true stage=3v3-consolidation segment_minutes=30 max_minutes=300
project=Cloudbreak mode=train curriculum=strategique threshold=75 segment_minutes=90 max_minutes=900
```

The first trains a new copilot up to the three against three consolidation. Only its first job starts from nothing.

The same segment runs in a Linux shell:

```bash
export RUN=install/release/bin/ppokit-run PROJECT=install/release/Examples/Cloudbreak/projects/Cloudbreak
MAX_MINUTES=30 tools/cloudbreak/train_segment.sh
MODE=smoke STAGE=2v0 tools/cloudbreak/train_segment.sh
```

Its variables are described at the top of [train_segment.sh](../../tools/cloudbreak/train_segment.sh). The `prepare`
job also publishes `cloudbreak-runtime-linux-release` (kept 30 days): programs, libraries, projects with their models,
audit tools and the C++ runtime libraries, to evaluate or train without the CI.

### Retrain the versioned copilot

Two runs gave the versioned copilot (update 1177), on January 1st, 2027:

```text
project=Cloudbreak mode=train from_scratch=true stage=3v3-consolidation threshold=75 segment_minutes=90 max_minutes=900
project=Cloudbreak mode=train resume_run_id=<first run> start_stage=3v3-consolidation start_model=LATEST stage=3v3-consolidation threshold=75 segment_minutes=30 max_minutes=60
```

The first passes the 15 stages in 1090 updates, a little more than 5 hours of training jobs. The second consolidates for one hour. Keep the
LATEST, not the BEST of the run: the BEST is chosen on 26 episodes of the last stage only, and it patrolled less well (87.7 % at `2v0`).

### Exit codes

| Code | Meaning |
|---|---|
| 0 | done, or budget left for the next job |
| 3 | the run ended without passing the gates of the `validation` suite |
| 4 | stopped by the retention rule |
| other | a failure, a non-finite value included |

Do not confuse two things. A copilot *stage* is passed when `success.rate` reaches the threshold of `curriculum.json`,
0.75. The gate of the *suite*, behind exit code 3, is only `duel.mean` at least 0.56. A budget spent before the
end of the curriculum is written as such in the job summary: it is not a convergence.

## Recalls and the retention rule

Each `train` or `confirm_only` segment ends with recalls: the LATEST, and the BEST when it is
another policy, play the `rappel` suite (26 seeds).
The copilot plays every patrol stage from `1v0` to `6v0` and every combat stage passed; the pilot plays every stage
passed.

| Rule | Value |
|---|---|
| A passed stage becomes protected | the first time the LATEST reaches 24 of 26 there |
| A protected stage at 23 or less | played again on the 100 seeds of the `confirmation` suite |
| The run stops (exit 4) | only if it fails its threshold there too (`threshold`, else 92 percent for the pilot, else 75) |
| Passed but never protected | listed in the summary, does not stop the run |

Protected stages are kept in `checkpoints/rappel/protected.json`, across jobs, resumed runs and `start_stage`.

Why two levels: 26 episodes are noisy, so a fall is confirmed on 100 before stopping. Why protect only after 24 of 26:
an earlier, harder rule stopped a new copilot that had not learned the stage yet (decision 155). The run never corrects
anything by itself.

| Suite | Seeds | Used for |
|---|---|---|
| `validation` | 26 | promotion and choice of the BEST |
| `rappel` | 26 from 940001 | recalls |
| `confirmation` | 100 from 960001 | confirming a fall |
| `final` | 100 from 950001 | qualification of the copilot, never used to promote |

The `final` suite is played when the strategic curriculum is completed, and by every `confirm_only` of the copilot.

## What the scripted references achieve

A gate is only useful if it can be passed. Each curriculum has a
[qualification.json](../../Examples/Cloudbreak/projects/Cloudbreak/reports/qualification.json) file: the success rate of a
scripted reference on 26 validation seeds. A stage is `qualified` when this rate reaches its threshold and every earlier
stage is qualified too. These are not results of a learned policy.

Copilot (reference flown by the trained pilot; `sentinel` flies patrols, `ace` flies the fights):

| Stages | Reference success | Qualified |
|---|---|---|
| `1v0`, `2v0`, `3v0`, `1v1`, `2v1`, `1v1-free`, `2v1-free` | 96 to 100 % | yes |
| `1v1-fighter`, `2v1-fighter`, `2v2-rookie` | 88, 96, 92 % | yes |
| `2v2`, `3v2`, `3v3`, `3v3-zones` | 58, 81, 38, 38 % | no |
| `4v0` | 100 % | no, it follows stages that are not |
| `4v3`, `4v4` | 69, 50 % | no |
| `5v0` to `6v6-consolidation` | 100 % for patrols, 62 to 81 % for fights | no |
| `sp-3v3`, `sp-6v6` | not measured | no |

No stage from `2v2` on is qualified. At `2v2`, `3v3` and `4v4` the reference stays under the threshold. It is not a
ceiling for a learned team, but nothing shows from the references that those stages can be passed.

Pilot: the reference flight laws succeed on every stage, 100 percent everywhere except `combined` (92 percent on the 26 validation flights)
([qualification.json](../../Examples/Cloudbreak/projects/CloudbreakPilot/reports/qualification.json)).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
