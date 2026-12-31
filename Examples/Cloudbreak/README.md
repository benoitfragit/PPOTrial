# Cloudbreak

A 3D air-combat video game with flight models from JSBSim. A pilot, trained with PPO, holds the stick. A copilot, trained with
MAPPO, tells each aircraft of the Blue team where to fly and when to fire. The Reds are scripted. It is a game made to learn PPO
and MAPPO: no real hardware, no real data.

## Play

Once PPOTrial is [built and installed](../../README.md#compiler-et-lancer), from `install/release` (Linux shown):

```bash
export PATH="$PWD/bin:$PATH"
ppokit-viewer --view Examples/Cloudbreak/projects/Cloudbreak/runtime/cloudbreak_visualiser.so --port 47002 &
ppokit-run play --project Examples/Cloudbreak/projects/Cloudbreak --curriculum-stage 3v3 --realtime
```

On Windows the view is `cloudbreak_visualiser.dll`, and `Lancer_PPOKit_Studio.bat Examples\Cloudbreak\projects\Cloudbreak` opens the
project in the Studio.

`ppokit-run train` changes the models of `install/release`, never those of the repository:
[Run it](../../docs/cloudbreak/README.md#run-it) says how to train and how to go back.

## Folders

| Folder | Content |
|---|---|
| `projects/CloudbreakPilot` | the pilot: settings, network, models |
| `projects/Cloudbreak` | the copilot and the game: arena, aircraft, weapons, models |
| `Simulation/` | the game itself (C++), without any learning |
| `RL/` | observations, rewards, environments and view (C++) |
| `Tools/`, `tests/` | measuring tools and tests |

## Read more

| Page | Content |
|---|---|
| [Overview](../../docs/cloudbreak/README.md) | rules, one step of the game, opponents, tools, tests |
| [Pilot](../../docs/cloudbreak/pilot.md) | how the pilot learns to follow a heading, a climb and a speed |
| [Copilot](../../docs/cloudbreak/copilot.md) | how the team learns to patrol and fight |
| [Build its network](../../docs/cloudbreak/build-the-network.md) | the copilot's network, drawn in the Studio |
| [Training](../../docs/cloudbreak/training.md) | curriculum, GitHub workflow, reference measurements |
| [Decision journal](../../docs/cloudbreak/journal.md) | the 187 choices behind the game, in French |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
