# Build the copilot's network in Studio

The [copilot](copilot.md) has the largest network of this repository: 30 blocks for the actor, 8 for the critic. On this
page you rebuild it from an empty drawing, with the mouse, in `ppokit-studio`. Then you let the trained copilot fly with
*your* drawing.

![The finished actor in Studio: nine inputs on the left, one branch each for the enemies, the teammates, the objectives and the lidar, all joined into 185 features, then the decision](../images/cloudbreak/studio-actor.png)

**Can everything be done in Studio?** Yes, except one part. `team_critic`, six lines that say what the critic sees of
the team, cannot be drawn. You type it in [step 8](#8-the-six-lines-to-type-team_critic).

Allow about one hour. If you have never used Studio, read
[The network, block by block](copilot.md#the-network-block-by-block) first: it says what each part is for.

## Contents

- [1. Prepare a copy](#1-prepare-a-copy)
- [2. The five gestures](#2-the-five-gestures)
- [3. The nine inputs](#3-the-nine-inputs)
- [4. The enemies and the teammates](#4-the-enemies-and-the-teammates)
- [5. The objectives and the lidar](#5-the-objectives-and-the-lidar)
- [6. The decision](#6-the-decision)
- [7. The critic](#7-the-critic)
- [8. The six lines to type: team_critic](#8-the-six-lines-to-type-team_critic)
- [9. The picture of the game](#9-the-picture-of-the-game)
- [10. Let the trained copilot use your network](#10-let-the-trained-copilot-use-your-network)
- [11. Train it from zero](#11-train-it-from-zero)
- [Is it really the same network?](#is-it-really-the-same-network)
- [When something goes wrong](#when-something-goes-wrong)

## 1. Prepare a copy

You need Git, CMake 3.24 or newer and a C++17 compiler; on Windows, Visual Studio 2022 with its C++ tools.

Never work in the original project: its files are versioned. First build the repository once, then copy the project
**beside** the original, without its network. If a `MyCopilot` is already there, delete it first. The copy must stay in that folder, because it reads its pilot in
`../CloudbreakPilot`, which itself reads `../Cloudbreak`.

**Windows**, in PowerShell, from the root of the repository:

```powershell
cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64
cmake --build build/release --config Release
cmake --install build/release --config Release --component projects
Copy-Item -Recurse Examples/Cloudbreak/projects/Cloudbreak Examples/Cloudbreak/projects/MyCopilot
Remove-Item Examples/Cloudbreak/projects/MyCopilot/network.json
.\Lancer_PPOKit_Studio.bat Examples\Cloudbreak\projects\MyCopilot
```

**Linux**: the desktop build of this repository is for Windows, so install PPOStudio first, then build Cloudbreak with
it. The commands below take version 2.0.0, the one that this repository uses. Studio also needs the X11 and OpenGL
headers; on Debian or Ubuntu: `sudo apt-get install -y libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev
libxi-dev libgl1-mesa-dev`. From the root of the repository:

```bash
git clone --depth 1 --branch v2.0.0 https://github.com/benoitfragit/PpoStudio.git ../PpoStudio
cmake -S ../PpoStudio -B ../PpoStudio/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/ppostudio"
cmake --build ../PpoStudio/build -j 4 && cmake --install ../PpoStudio/build
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CLOUDBREAK=ON \
      -DPPO_PPOSTUDIO_SOURCE_REF= -DPPO_PPOSTUDIO_DIR="$HOME/ppostudio"
cmake --build build/release -j 4 && cmake --install build/release --component projects
cp -r Examples/Cloudbreak/projects/Cloudbreak Examples/Cloudbreak/projects/MyCopilot
rm Examples/Cloudbreak/projects/MyCopilot/network.json
export PATH="$HOME/ppostudio/bin:$PATH"
ppokit-studio Examples/Cloudbreak/projects/MyCopilot
```

Studio opens. Its title is still "Cloudbreak", the name written in `project.json`. Click **Network** on the left. The
drawing is empty, and the line under it says what is missing in `network.json`. That is what we want.

`MyCopilot` is yours: do not commit it, and delete the folder when you have finished.

## 2. The five gestures

| To | Do |
|---|---|
| see the list of blocks | click **+ Add block**. A second click hides it |
| add a block | type the name of the block in the search box of that list, and drag it onto the drawing. The box keeps the last word: select it and type over it |
| set a block | double-click it: its settings open on the right. Type its **Name** and press **Enter**, then the other settings. Press **Enter** after each number too |
| draw a wire | press on the dot `out`, at the right of a block, and release on a dot at the left of another block |
| move around | the wheel zooms, the middle button moves the drawing. The button with the four corners shows everything |

In the tables, "`enemy_query` → `query`" means: from the dot `out` of the block `enemy_query` to the dot `query` of
the block of that row. When no dot is named, the block has only one, `in`.

While you build, Studio shows in amber the first problem that is left, on its block, and this is normal. The message
makes the block larger and can jump to another block after each wire, so look where a dot is just before you aim at it.
If the block moves instead of a wire appearing, press **Ctrl+Z**. **Ctrl+S** saves, even an unfinished drawing.

> **Two rules for this page.** Give each block **exactly the name** in the tables, and add the blocks **in the order of
> the tables**. A trained model remembers the names and the order of the blocks. For a network that you train yourself
> from zero, both are free.

## 3. The nine inputs

![The nine inputs are dragged and named one by one, then five of them are wired to the Concat "own"](../images/cloudbreak/studio-inputs.gif)

First turn the wheel over the drawing to zoom out to about 60 %, to have more room. You will still have to move the
drawing between two branches, as in the pictures: all thirty blocks fit only at about 35 %.

An **Input** block reads one group of [`task.json`](../../Examples/Cloudbreak/projects/Cloudbreak/task.json). For each
one, set **Name** and **Group**:

| # | Block | Name | Group | Gives |
|---:|---|---|---|---|
| 1 | Input | `flight` | `observation.flight` | 7 numbers |
| 2 | Input | `self` | `observation.self` | 8 |
| 3 | Input | `patrol` | `observation.patrol` | 22 |
| 4 | Input | `clock` | `observation.clock` | 1 |
| 5 | Input | `team` | `observation.team` | 3 |
| 6 | Input | `mates` | `observation.mates` | 8 rows of 10 |
| 7 | Input | `enemies` | `observation.enemies` | 10 rows of 11 |
| 8 | Input | `objectives` | `observation.objectives` | 2 rows of 7 |
| 9 | Input | `lidar` | `observation.lidar` | 128 |

`mates` comes before `enemies`. The list of groups is longer than its window: turn the wheel over it to see the rest.

Now join what the aircraft knows about itself:

| # | Block | Name | Settings | Wires into it |
|---:|---|---|---|---|
| 10 | Concat | `own` | none | `flight` → `in1`, `self` → `in2`, `patrol` → `in3`, `clock` → `in4`, `team` → `in5` |

A Concat always shows one free dot more than you use: `in6` stays empty. `own` holds 7 + 8 + 22 + 1 + 3 = 41 numbers.
The sizes appear on the blocks only when the whole network is complete.

## 4. The enemies and the teammates

![The branch of the enemies: an encoder, a question, an attention, a mean and a maximum](../images/cloudbreak/studio-enemies.gif)

The enemies arrive as rows, and some rows are empty. The encoder turns each row into 16 numbers. Then three blocks each
sum up the group in their own way: the enemy that matters now, the average, the strongest values.

| # | Block | Name | Settings | Wires into it |
|---:|---|---|---|---|
| 11 | Entity encoder | `enemy_embed` | Width 16 | `enemies` |
| 12 | Dense | `enemy_query` | Width 16 | `own` |
| 13 | Masked attention | `enemy_attend` | none | `enemy_query` → `query`, `enemy_embed` → `set` |
| 14 | Masked pool | `enemy_mean` | Mode `mean` | `enemy_embed` |
| 15 | Masked pool | `enemy_max` | Mode `max` | `enemy_embed` |

`enemy_query` is the question the aircraft asks: "given my situation, who matters?". It must have the same width as
`enemy_embed`, because the attention compares them number by number. One output can feed several blocks: draw as many
wires from it as you need. On the left of a block, a **square** dot expects a group of rows, and a **circle** a plain
list of numbers.

Choosing `max` makes a checkbox **Custom mask fill** appear above Mode. Leave it unticked. The same goes for every setting that
the tables do not name: keep what Studio chose.

The teammates get the same five blocks, with their own names:

![The branch of the teammates, built the same way](../images/cloudbreak/studio-mates.gif)

| # | Block | Name | Settings | Wires into it |
|---:|---|---|---|---|
| 16 | Entity encoder | `mate_embed` | Width 16 | `mates` |
| 17 | Dense | `mate_query` | Width 16 | `own` |
| 18 | Masked attention | `mate_attend` | none | `mate_query` → `query`, `mate_embed` → `set` |
| 19 | Masked pool | `mate_mean` | Mode `mean` | `mate_embed` |
| 20 | Masked pool | `mate_max` | Mode `max` | `mate_embed` |

## 5. The objectives and the lidar

![The branch of the objectives: an encoder, a mean and a maximum](../images/cloudbreak/studio-objectives.gif)

There are two objectives at most, so no attention is needed:

| # | Block | Name | Settings | Wires into it |
|---:|---|---|---|---|
| 21 | Entity encoder | `objective_embed` | Width 8 | `objectives` |
| 22 | Masked pool | `objective_mean` | Mode `mean` | `objective_embed` |
| 23 | Masked pool | `objective_max` | Mode `max` | `objective_embed` |

The lidar is a small picture, 8 rows high and 16 columns wide. It goes through two convolutions:

![The branch of the lidar: two Conv 2D blocks, whose settings are typed one by one, then a Dense](../images/cloudbreak/studio-lidar.gif)

| # | Block | Name | Settings | Wires into it |
|---:|---|---|---|---|
| 24 | Conv 2D | `lidar_scan` | Channels 1, Height 8, Width 16, Filters 4, Kernel 3, Stride 1, Padding `circular_width` | `lidar` |
| 25 | Conv 2D | `lidar_deeper` | **Channels 4**, Height 8, Width 16, Filters 4, Kernel 3, **Stride 2**, Padding `circular_width` | `lidar_scan` |
| 26 | Dense | `lidar_code` | Width 32 | `lidar_deeper` |

The settings of a Conv 2D are longer than the panel: turn the wheel over it to reach Padding, and back up
to see **Name** again.

- **Channels 4** in the second one, because the first one gives 4 pictures, one per filter.
- **Stride 2** moves the window two cells at a time, so the pictures come out half as high and half as wide: 4 x 8.
- **`circular_width`** joins the left and right edges: the last direction around the aircraft is next to the first.

## 6. The decision

![Ten wires come together in "features", then the MLP and the two heads](../images/cloudbreak/studio-decision.gif)

| # | Block | Name | Settings | Wires into it |
|---:|---|---|---|---|
| 27 | Concat | `features` | none | the ten wires below |
| 28 | MLP | `trunk` | Layers 2, Width 128 | `features` |
| 29 | Gaussian head | `control_head` | none | `trunk` |
| 30 | Bernoulli head | `switch_head` | none | `trunk` |

For `features`, first zoom out until every branch is visible. Then draw each wire from the dot `out` of a block to the port given here. The order matters:

| Port | From | Numbers | Port | From | Numbers |
|---|---|---:|---|---|---:|
| `in1` | `own` | 41 | `in6` | `mate_mean` | 16 |
| `in2` | `enemy_attend` | 16 | `in7` | `mate_max` | 16 |
| `in3` | `enemy_mean` | 16 | `in8` | `objective_mean` | 8 |
| `in4` | `enemy_max` | 16 | `in9` | `objective_max` | 8 |
| `in5` | `mate_attend` | 16 | `in10` | `lidar_code` | 32 |

That makes 185 numbers. The port `in11` stays empty. The two heads read in `task.json` what they must produce: three
goals (heading, climb, airspeed) for the Gaussian head, one yes or no (`missile`) for the Bernoulli head. All the
activations of this network stay on `tanh`, the choice that Studio makes for you.

## 7. The critic

Click **Critic**, at the top. It is a new empty drawing, so names such as `own` and `trunk` can be used again: all
these blocks are new. The groups to choose begin with `critic.`, not `observation.`, and they are at the bottom of the
list: turn the wheel. The zoom is back to 100 %, so zoom out first.

![The critic: five inputs, a Concat, an MLP and the Value](../images/cloudbreak/studio-critic.gif)

| # | Block | Name | Settings | Wires into it |
|---:|---|---|---|---|
| 1 | Input | `own` | Group `critic.own` | |
| 2 | Input | `team_mean` | Group `critic.team_mean` | |
| 3 | Input | `team_max` | Group `critic.team_max` | |
| 4 | Input | `living_fraction` | Group `critic.living_fraction` | |
| 5 | Input | `team_fraction` | Group `critic.team_fraction` | |
| 6 | Concat | `all` | none | `own` → `in1`, `team_mean` → `in2`, `team_max` → `in3`, `living_fraction` → `in4`, `team_fraction` → `in5` |
| 7 | MLP | `trunk` | Layers 2, **Width 256** | `all` |
| 8 | Value | `value` | none | `trunk` |

In this drawing the MLP has one more setting, **Share**, lower in the panel: leave it on **(own parameters)**. Press **Ctrl+S**.

## 8. The six lines to type: team_critic

Studio now says:

> network.json: team_critic: missing: it says what the critic of a team sees. It is not drawn here: write it in the file

The drawing says what the critic does with `critic.own` or `critic.team_mean`. It does not say where those numbers come
from. Open `MyCopilot/network.json` in a text editor and go to the end. The last line is `}`, and the line above it is
`  }`. Add a comma to that line above, so that it reads `  },`. Then paste these lines after it, before the last `}`:

```json
  "team_critic": {
    "features": "features",
    "own": "critic.own",
    "mean": "critic.team_mean",
    "max": "critic.team_max",
    "living_fraction": "critic.living_fraction",
    "team_fraction": "critic.team_fraction"
  }
```

The end of the file now looks like this:

```text
    ]
  },
  "team_critic": {
    ...
    "team_fraction": "critic.team_fraction"
  }
}
```

The first line names a block of the actor: `features`, the Concat of 185 numbers. The others say that the critic
receives these 185 numbers for the aircraft being judged, then their average and their maximum over the team, and the
[two fractions](copilot.md#the-critic-that-sees-the-whole-team).

Save the file. Studio reads it again by itself, and the line under the drawing becomes **Ready to train. The network
trains as drawn.** The sizes appear on the blocks: click **Actor**, then check `vector[41]` on `own`
and `vector[185]` on `features`.

## 9. The picture of the game

This part changes nothing in what the copilot learns. It sends the game to the viewer, so that you can watch it.
Click **Observers**.

![The Observers page: eight inputs from the world, and the cloudbreak_watch block that sends them to the viewer](../images/cloudbreak/studio-observers.gif)

1. Drag eight **Input** blocks and name them `scene`, `aircraft`, `patrols`, `objectives`, `zones`, `tracers`, `missiles` and `lidar`.
   The group of each one is `world.` followed by its name: `world.scene`, `world.aircraft`...
   Turn the wheel over the list to reach them.
2. Show the list of blocks and **empty the search box**, otherwise the family **Custom** stays hidden. Click **Custom**, at
   the bottom of the list. Then add the library that knows how to show Cloudbreak:
   - on Windows, click **Add a DLL...** and choose `cloudbreak_visualiser.dll`, in `MyCopilot`;
   - on Linux, type `cloudbreak_visualiser` in the field "library name or path" and press Enter.
3. A new block appears under **Custom**: `cloudbreak_watch@1`. The line "No library in components/ yet" may stay. Drag it, and name it `watch`. Keep its settings, port 47002
   and rate 30.
4. Wire `scene` to the dot `scene` of `watch`, and the seven others in the same way. Press **Ctrl+S**.

![The finished Observers page: each input is wired to the port of the same name](../images/cloudbreak/studio-watch.png)

## 10. Let the trained copilot use your network

Your copy still holds the weights of the trained copilot, in `checkpoints/`. Click **Play**, at the top right of the
window.

![Play is clicked in Studio, the viewer opens, and the trained copilot flies three against three](../images/cloudbreak/studio-play.gif)

Studio says "Model: BEST, update 1259": those are the trained weights, running in the network you have just drawn. In
the viewer, the wheel zooms and the right button changes the camera. **Stop** ends the game.

If a name, an order, a size or a wire of the actor or the critic is different, the model is refused: PPOKit checks a
fingerprint of the whole network before it loads anything. So a game that starts is already a proof.

## 11. Train it from zero

![In Launch settings, Start is set to From scratch; Train is clicked, and the page shows the first updates](../images/cloudbreak/studio-train.gif)

1. Click **Launch settings...**, at the top right, and set **Start** to **From scratch**.
2. **Length** says when the training stops by itself. As the project says, it is after 100 updates. For a long training,
   choose **More updates** and type a number, for example 1500. Then click **Done**.
3. Click **Train**. The page **Training** opens, with the curves and the viewer.

"From scratch" counts for one training only: once it has saved a model, the next **Train** goes on from there.

The first stage, `1v0`, is a patrol for one aircraft. On a computer with 4 cores, count about 25 seconds per update.
The published copilot stands at update 1259, so a whole training takes hours: see [Training](training.md). **Stop**
saves at the end of the current update. Studio waits 30 seconds for that: if your updates take longer, first raise
**Wait when stopping**, in the advanced part of **Launch settings...**.

The trained weights are not lost. "From scratch" moves them to `checkpoints/archive/`. To get them back, delete
`MyCopilot/checkpoints` and copy the folder `checkpoints` of the original project again.

## Is it really the same network?

This was measured with PPOStudio 1.2.0 on Linux, with a network drawn only by mouse and keyboard as on this page, plus
the six lines of step 8:

| Check | Result |
|---|---|
| Blocks, settings and wires, compared with the original `network.json` | the same: 30 and 8 blocks, 36 and 7 wires |
| Fingerprint of the network (`graph_hash`) | the same as the trained copilot: `712ce90f06eb00cd` |
| Evaluation of the trained copilot, 26 games at stage `2v2` | 24 wins, and the two reports differ only by the path of the project |
| Training from zero, 2 updates, same seed | the same weights and optimiser state, byte for byte |

To repeat the third check on your drawing, do it before step 11, or first restore `checkpoints` as said there. On Linux,
a new terminal needs the `export PATH` line of step 1 again. Run both commands and compare the two reports
`checkpoints/evaluation_validation.json`. On Windows, first tell PowerShell where the programs are:
`$env:Path = "$PWD\build\release\_deps\ppostudio_source-build\Release;$env:Path"`.

```bash
ppokit-run eval --project Examples/Cloudbreak/projects/Cloudbreak --curriculum-stage 2v2 --suite validation
ppokit-run eval --project Examples/Cloudbreak/projects/MyCopilot  --curriculum-stage 2v2 --suite validation
```

The terminal says "26 episodes, passed" but does not give the wins: "passed" is about another score, `duel.mean`.
The wins are in the reports: `success.rate`, under `aggregates`, is 0.923,
which is 24 games out of 26. The two reports must differ only on the line `policy_file`.

If you compare the two `network.json` as text, you will see small differences: Studio also writes `channels` 1 and
`stride` 1 of `lidar_scan`, which the original leaves out because they are the defaults.

## When something goes wrong

| You see | Do |
|---|---|
| "output is not used by any node", "input port is not wired" | a wire is missing. While you build, this is normal |
| "Not saved: network.json changed on disk. Save again to replace it." | you changed the drawing and the file at the same time. To keep the file, for example the lines of step 8, click **Open the file and lose this drawing**. Saving again keeps the drawing and overwrites the file |
| "trained for another network: the actor had blocks ..." | a name or the order differs. The message gives both lists: compare them. The order is the one in which the blocks were added, so remove the block that comes too early or too late and those after it, then add them again. Or swap them in `network.json` |
| "trained for another network: the same blocks with other widths, settings or wiring" | a setting, a wire or a line of `team_critic` differs: compare each one with the tables, `Channels` and `Stride` of the lidar first |
| **Custom** is not in the list of blocks | the search box is not empty |
| "cannot open the file", with `pilot.json` or `arena.json` | the copy is not beside `Cloudbreak` and `CloudbreakPilot`: see [step 1](#1-prepare-a-copy) |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
