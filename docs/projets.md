# Les projets : où trouver quoi

Les sept projets ont la même arborescence. Celui qui en connaît un les connaît tous.

~~~text
MonProjet/
├── project.json      point d'entrée : à ouvrir dans le Studio ou à donner à ppokit-run
├── task.json         observations, actions, récompenses et métriques (le contrat avec le C++)
├── network.json      réseau de neurones et vue affichée
├── training.json     apprentissage : PPO ou MAPPO, rollout, graine
├── curriculum.json   étapes de difficulté (seulement s'il y en a)
├── config/           tous les réglages de la simulation
├── eval/             évaluations : graines, épisodes, critères du BEST
├── checkpoints/      modèles LATEST et BEST
├── reports/          mesures de référence (Cloudbreak seulement)
└── runtime/          DLL compilées : installées par CMake, ignorées par Git, à ne pas modifier
~~~

Les noms et la place de `project.json`, `task.json`, `network.json`, `training.json` et `eval/` sont imposés
par PPOStudio. Tout le reste de la simulation est dans `config/`.

## Le code C++ : la simulation d'un côté, l'apprentissage de l'autre

Les quatre exemples (`Airspace`, `BlueDefense`, `FlightControl3D`, `Cloudbreak`) séparent leur code de la même façon :

~~~text
Examples/MonExemple/
├── Simulation/       le monde : physique, règles, départs, pilotes scriptés ; ne sait rien de l'apprentissage
├── RL/               ce qui le relie à PPOStudio
│   ├── Environment/  l'environnement que charge ppokit-run (DLL)
│   ├── Visualiser/   la vue de ppokit-viewer (DLL)
│   └── …             observations, récompenses et évaluation, selon l'exemple
├── projects/         les projets, décrits ci-dessus
└── tests/
~~~

Les observations, les actions et les récompenses sont déclarées dans `task.json` et calculées dans `RL/`. Un fichier de
`Simulation/` n'inclut jamais un fichier de `RL/` ; `tools/ci/test_simulation_layout.py` le vérifie.
Les briques communes aux exemples restent dans `Examples/Shared/`.

## Je veux…

| Je veux… | J'ouvre |
|---|---|
| ouvrir le projet | `project.json` |
| changer la simulation (monde, départs, avions, armes) | `config/` |
| changer les règles ou la physique | `Simulation/` de l'exemple, puis recompiler |
| changer le poids d'une récompense | voir [le tableau de `config/`](#ce-que-contient-config) |
| voir les observations et les actions | `task.json`, et leur calcul dans `RL/` ; en changer demande de recompiler et de réentraîner |
| changer le réseau | `network.json`, ou le Studio ; les poids existants ne se chargent alors plus |
| régler l'apprentissage | `training.json` |
| changer les étapes ou leurs seuils | `curriculum.json` (BluePatrol : `tools/ci/adaptive_curriculum/gates.json`) |
| changer ce qui désigne le meilleur modèle | `eval/validation.json`, ou `eval/campaign.json` pour Airspace |
| retrouver un modèle | `checkpoints/best/` et `checkpoints/latest/` |

## Compiler, puis lancer

Une fois, à la racine du dépôt (Windows ; sous Linux, `-G Ninja -DCMAKE_BUILD_TYPE=Release`) :

```powershell
cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64 -DCMAKE_CONFIGURATION_TYPES=Release -DPPO_BUILD_DESKTOP=ON
cmake --build build/release --config Release --target project_dlls      # les DLL des sept projets
cmake --install build/release --config Release --component projects    # remplit le runtime/ de chaque projet
$env:Path = "$PWD\build\release\ppostudio\bin;$env:Path"
```

Sous Linux, la dernière ligne est `export PATH="$PWD/build/release/ppostudio/bin:$PATH"`.

Après une modification du C++ **ou une mise à jour du dépôt**, relancer les deux commandes du milieu (les
lanceurs `.bat` le font tout seuls). Après une modification d'un JSON, rien à compiler,
sauf pour `task.json`. Pour une version Debug, remplacer partout `release` par `debug` et `Release` par `Debug` :
ces deux dossiers de build sont les seuls. Les deux versions s'installent au même endroit : la dernière installée est celle qui sert.

| Action | Commande |
|---|---|
| Studio | `Lancer_PPOKit_Studio.bat` |
| Jouer le meilleur modèle | `ppokit-run play --project <projet> --realtime` |
| Évaluer le LATEST, ou le BEST | `ppokit-run eval --project <projet>`, plus `--best` |
| Reprendre l'entraînement | `ppokit-run train --project <projet>` |
| Repartir de zéro | `ppokit-run train --project <projet> --fresh` |

Un entraînement écrit dans `checkpoints/`, donc dans des fichiers suivis par Git. Pour essayer sans risque, copier
le projet à côté de l'original et entraîner la copie. La copie doit rester dans le même dossier `projects/`, car certains
réglages désignent des fichiers voisins (tableau suivant).

## Les sept projets

| Projet | Ce qu'il apprend | Fichiers qu'il lit hors de son dossier | Reprise de l'entraînement versionné |
|---|---|---|---|
| `Examples/Airspace/projects/RLMission` | mission 2D (PPO) | `Examples/Shared/settings`, le BEST du RLMission d'origine (ses adversaires) | directe |
| `Examples/Airspace/projects/RLSNA` | interception 2D (PPO) | `Examples/Shared/settings` | directe |
| `Examples/BlueDefense/projects/BluePatrol` | défense en équipe 2D (MAPPO) | `Examples/Shared/settings`, le BEST de RLMission (les Rouges), `tools/ci/adaptive_curriculum/gates.json` | le LATEST n'a pas de génération : choisir l'étape, par exemple `--curriculum-stage 4v4`, sinon il repart de la première |
| `Examples/FlightControl3D/projects/T6` | atterrissage du T-6 (PPO) | aucun | directe |
| `Examples/FlightControl3D/projects/PC7` | atterrissage du PC-7 (PPO) | aucun | impossible : seule la politique BEST existe, l'entraînement part de zéro |
| `Examples/Cloudbreak/projects/CloudbreakPilot` | pilote de Cloudbreak (PPO) | `../Cloudbreak/config` : le monde du jeu | curriculum fini : ajouter `--no-curriculum` pour continuer |
| `Examples/Cloudbreak/projects/Cloudbreak` | copilote de Cloudbreak (MAPPO) | `../CloudbreakPilot` : le pilote qu'il commande | le LATEST n'a pas de génération : ajouter `--curriculum-stage 3v3-consolidation` |

### Ce que contient `config/`

| Projets | Fichiers | Poids des récompenses |
|---|---|---|
| RLMission, RLSNA | `scenario.json` : la scène d'entraînement ; `rewards.json` : récompenses et longueur d'un épisode ; `evaluation.json` et `evaluation_cases.json` : la scène et les 100 cas d'évaluation | `config/rewards.json` |
| BluePatrol | `scenario.json` : équipes, zones, départs ; `patrol.json` : hippodrome, formation, défense, récompenses | `config/patrol.json` |
| T6, PC7 | `scenario.json` : avion, piste, limites, départs, récompenses | `config/scenario.json`, section `reward` |
| CloudbreakPilot | `pilot.json` : l'exercice du pilote et le projet du jeu | `task.json`, `weight` de chaque récompense |
| Cloudbreak | `arena.json` : le terrain ; `rewards.json` : échelles des récompenses ; `mission_control.json` : le pilote commandé ; `aircraft/`, `weapons/`, `red_types/` : un fichier par avion, arme et type d'adversaire | `task.json`, `weight` de chaque récompense |

Pour les projets dont `project.json` a une entrée `settings`, **Environment** du Studio modifie `config/scenario.json`.

## Les DLL de `runtime/`

`project.json` nomme l'environnement et le réseau (`runtime/<nom>`, sans extension), `network.json` la vue.

| DLL | Rôle | Projets |
|---|---|---|
| `ppokit_graph_network` | exécute et entraîne le réseau de `network.json` ; vient de PPOStudio | tous |
| `rlmission_environment`, `rlsna_environment` | simulation Airspace | RLMission, RLSNA |
| `blue_environment` | simulation BlueDefense | BluePatrol |
| `flight_environment` | simulation JSBSim | T6, PC7 |
| `cloudbreak_environment`, `cloudbreak_pilot_environment` | le jeu, et l'exercice du pilote | Cloudbreak, CloudbreakPilot |
| `airspace_visualiser`, `blue_visualiser`, `flight_visualiser`, `cloudbreak_visualiser` | vue affichée par `ppokit-viewer` | tous sauf CloudbreakPilot |

Si le Studio dit qu'une bibliothèque de `runtime/` manque, relancer la compilation puis `cmake --install` : une installation
seule, juste après une mise à jour, copierait les DLL d'avant.

## LATEST et BEST

- `checkpoints/latest/` est le dernier état de l'entraînement : celui dont `train` repart, et qu'il écrase.
- `checkpoints/best/` est le modèle qui a eu la meilleure évaluation : celui que `play` joue.
- Le BEST ne remplace jamais le LATEST tout seul.
- `generation.json`, `environment_state/` et `curriculum-status.json` disent où en est le curriculum.

BluePatrol garde un niveau de plus, `checkpoints/shared/`, que ses entraînements en CI restaurent et publient.
Le détail des règles et l'origine de chaque modèle sont dans [models-and-projects.md](models-and-projects.md).

## Cloudbreak : deux projets côte à côte

Le copilote donne des consignes, le pilote tient le manche. Ils s'entraînent séparément, mais chacun lit l'autre :

- `Cloudbreak/config/mission_control.json` désigne le projet du pilote (`../CloudbreakPilot`) et la politique utilisée, son LATEST ;
- `CloudbreakPilot/config/pilot.json` désigne le jeu (`../Cloudbreak`).

Ces chemins partent du dossier du projet. Il faut donc copier ou déplacer les deux ensemble. Changer le pilote change le
jeu du copilote : le copilote est alors à évaluer de nouveau.

## Correspondance avec l'ancien rangement

| Avant | Maintenant |
|---|---|
| `<projet>/*.dll`, `<projet>/*.so` | `<projet>/runtime/` |
| `Airspace/settings/Scenarios/Playground.json` | `RLMission/config/scenario.json` |
| `Airspace/settings/Scenarios/RLSNATraining.json` | `RLSNA/config/scenario.json` |
| `Airspace/settings/Training/<agent>.json` | `<agent>/config/rewards.json` |
| `Airspace/settings/Scenarios/Evaluation/<agent>.json` | `<agent>/config/evaluation.json` |
| `Airspace/settings/Evaluation/Cases/<agent>.json` | `<agent>/config/evaluation_cases.json` |
| `BluePatrol/scenario.json` | `BluePatrol/config/scenario.json` |
| `BluePatrol/blue_patrol_training.json` | `BluePatrol/config/patrol.json` |
| `T6/scenario.json`, `PC7/scenario.json` | `config/scenario.json` de chaque projet |
| `Cloudbreak/aircraft/`, `weapons/`, `red_types/` | `Cloudbreak/config/aircraft/`, `weapons/`, `red_types/` |
| `Cloudbreak/qualification.json`, `CloudbreakPilot/qualification.json` | `reports/qualification.json` de chaque projet |
| `Examples/Cloudbreak/qualification/*.json` | `Cloudbreak/reports/` |

Le code C++ a été déplacé ; seule la lecture des réglages a changé :

| Avant | Maintenant |
|---|---|
| `Airspace/Scenario/` | `Airspace/Simulation/`, et `RL/Environment/` pour `airspaceexample` et `airspacemeta` |
| `Airspace/Agents/`, `Evaluation/`, `Environment/`, `Visualiser/` | mêmes noms sous `Airspace/RL/` |
| `BlueDefense/Scenario/`, `Agents/BluePatrol/Core/` | `BlueDefense/Simulation/`, et `RL/Environment/`, `RL/Observation/`, `RL/Rewards/`, `RL/Agent/` |
| `BlueDefense/Agents/BluePatrol/Runtime/`, `Training/` | `BlueDefense/RL/Agent/`, `RL/Rewards/`, `RL/Observation/` |
| `BlueDefense/Evaluation/`, `Environment/`, `Visualiser/` | mêmes noms sous `BlueDefense/RL/` |
| `FlightControl3D/Core/`, `Simulator/` | `FlightControl3D/Simulation/`, et `RL/Observation/`, `RL/Rewards/`, `RL/Environment/` |
| `FlightControl3D/Environment/`, `Visualiser/` | mêmes noms sous `FlightControl3D/RL/` |
| `Cloudbreak/Game/`, `Pilots/ScriptedPilot/` | `Cloudbreak/Simulation/Game/`, `ScriptedPilot/` |
| `Cloudbreak/FlightControl/` | `Simulation/FlightLaws/` pour `flight_laws`, `RL/Environment/` pour `pilot_environment`, `RL/Pilot/` pour le reste |
| `Cloudbreak/Pilots/FrozenPolicyPilot/` | `Cloudbreak/RL/FrozenPilot/` |
| `Cloudbreak/Observation/`, `Rewards/`, `MissionControl/`, `Environment/`, `Visualiser/`, `World/` | sous `Cloudbreak/RL/` (`World/` est dans `RL/Environment/`) |

Les anciennes DLL restées à côté du `project.json` des sept projets ne servent plus : les supprimer.

Des réglages sans aucun effet ont été retirés, car ils faisaient croire à tort qu'on pouvait régler là l'apprentissage.
Le vrai réglage est dans `training.json` ou `eval/` :

| Fichier | Réglages retirés |
|---|---|
| T6, PC7 : `scenario.json`, `training` | `rolloutSteps`, `minibatch`, `epochs`, `hiddenWidth`, `actorRate`, `criticRate`, `lambda`, `clip`, `entropy`, `targetKl`, `adamBeta1`, `adamBeta2`, `adamEpsilon`, `checkpointDirectory` |
| T6, PC7 : `scenario.json`, le reste | `evaluation.everyUpdates`, `evaluation.minimumSuccessRate`, `diagnostics.logEveryUpdates`, `runtime.maxSpeed` |
| BluePatrol : `patrol.json` | `training.rolloutSteps`, `maxUpdates`, `checkpointEvery`, `saveEveryUpdates` ; `evaluation.episodes`, `seed`, `minimumTrackingFraction` |
| `Airspace/settings/Evaluation/InitialStates.json` | supprimé : aucun programme ne le lisait |

### Garder une copie personnelle faite avant

- **BluePatrol, T6, PC7, CloudbreakPilot, Cloudbreak :** la copie reste comme elle est. Remplacer seulement ses DLL, à côté
  de son `project.json`, par celles du `runtime/` du projet d'origine.
- **RLMission, RLSNA :** leurs réglages étaient hors de la copie. Y copier les dossiers `config/` et `runtime/` du projet
  d'origine, ainsi que son `project.json` et son `network.json`, puis reporter ses propres changements.

Les modèles n'ont pas changé : ils ne contiennent aucun de ces chemins. Les rapports d'évaluation notent l'empreinte du
fichier de réglages : le Studio refuse donc de comparer par paires un rapport d'avant et un d'après, il faut évaluer de nouveau.

Pour revenir en arrière, annuler le commit de cette réorganisation (`git revert`), puis recompiler et réinstaller.

## Vérifier qu'une réorganisation ne change rien

[`tools/regression/compare_trees.py`](../tools/regression/compare_trees.py) fait jouer, entraîner, reprendre et évaluer
les sept projets par deux copies compilées du dépôt, puis compare les résultats au bit près. Son en-tête
donne les commandes et ce qui n'est pas couvert.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
