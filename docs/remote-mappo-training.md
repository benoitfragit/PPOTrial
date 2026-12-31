# Training BluePatrol on GitHub

Four workflows train or evaluate BluePatrol on a Windows machine of GitHub. They start by hand: **Actions**, the workflow,
**Run workflow**. They push nothing: the results are artifacts, kept 30 days.

| Workflow | What it does |
|---|---|
| [Progressive Blue Defense](../.github/workflows/mappo-training-windows.yml) | trains one stage of the curriculum, or several in a row |
| [Resume Progressive Blue Defense](../.github/workflows/mappo-restart-progressive.yml) | checks an earlier progressive run, then starts the workflow above to go on |
| [Blue Defense](../.github/workflows/mappo-blue-defense-windows.yml) | trains on a fixed plan of 12 phases and 1,200 updates ([BluePatrolCurriculumV3.json](../Examples/BlueDefense/curricula/BluePatrolCurriculumV3.json)), or without curriculum |
| [Blue Defense - Inference Validation](../.github/workflows/mappo-inference-validation-windows.yml) | evaluates the BEST of a run on new seeds; trains nothing |

Each one compiles only the 2D examples, plays one episode of the BEST as a check, then runs the same `ppokit-run` as on your
computer. The Reds play the BEST of RLMission that the repository holds.

## Progressive training

| Input | Role |
|---|---|
| `progressive_gate` | the stage to start with, from `1v0` (one Blue, no Red) to `4v4` |
| `max_team_size` | 2, 3 or 4: the curriculum stops at `2v2`, `3v3` or `4v4` |
| `auto_advance` | go on to the next stages after a success; otherwise stop at the end of the stage |
| `success_percent` | share of won missions that passes a stage (default 92) |
| `same_threshold_all_gates` | use `success_percent` everywhere; unchecked: the threshold of each stage |
| `scenario_variant` | objective at a fixed or random place, with or without restricted zones |
| `rehearsal_profile` | how earlier stages are replayed. Teams of 3 and 4 always use `balanced_v1`: every earlier stage comes back, the current one keeps the majority |
| `max_seconds` | training budget (default 14,400: 4 hours) |
| `resume_run_id` | the run to continue. **Empty: the agent starts from scratch**, not from the models of the repository |
| `save_every_updates` | only written in the report |

A stage is judged on 20 seeds that the local suite does not use. To resume a run, give the same options as before: the curriculum
is saved with the model, and another plan is refused.

## Blue Defense

With `curriculum_enabled` (default), the run follows the 12 phases and starts from scratch unless `resume_run_id` is given. Without it,
the run goes on from the LATEST of the repository, or of `resume_run_id`, on the scene of `config/scenario.json`.

## What a run gives

| Artifact | Content |
|---|---|
| `blue-mappo-checkpoints` | the LATEST, the BEST, the journal and the state of the curriculum |
| `blue-mappo-telemetry` | a summary, curves, losses as CSV, and `run-manifest.json`: commit, inputs, SHA-256 of the settings |
| `blue-mappo-inference-report` | the reports of an inference validation |

To bring a model home, replace the content of `Examples/BlueDefense/projects/BluePatrol/checkpoints/shared/` with
`blue-mappo-checkpoints`: in `install/release` to try it, in the repository to publish it. From
[`install/release`](../README.md#le-dossier-installrelease):

```sh
ppokit-run eval  --project Examples/BlueDefense/projects/BluePatrol --best
ppokit-run train --project Examples/BlueDefense/projects/BluePatrol --resume --restart-curriculum
```

`--restart-curriculum` keeps the agent and follows the curriculum of the project, which is not the one of the run.

## Limits

- A job lasts 350 minutes at most, build included. A budget that ends before the last stage is not a failure: resume the run.
- A resumed run keeps the networks, the optimiser and the random state. The episode in progress is lost.
- A green run says that the code works, not that the agent has learned. Compare policies on several seeds.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
