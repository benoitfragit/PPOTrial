# Les projets : où trouver quoi

Les sept projets ont la même arborescence. Celui qui en connaît un les connaît tous. Le dépôt garde leurs sources ; on les ouvre, on les
entraîne et on les modifie dans leur copie, au même endroit dans [`install/release`](../README.md#le-dossier-installrelease).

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
└── runtime/          DLL compilées et leurs données : seulement dans la copie installée, à ne pas modifier
~~~

Les noms et la place de `project.json`, `task.json`, `network.json`, `training.json` et `eval/` sont imposés
par PPOStudio. Tout le reste de la simulation est dans `config/`.

## Le code C++ : la simulation d'un côté, l'apprentissage de l'autre

Les quatre exemples (`Airspace`, `BlueDefense`, `FlightControl3D`, `Cloudbreak`) séparent leur code de la même façon (`MultiAircraft`
réutilise la simulation de `FlightControl3D`) :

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
| changer les étapes ou leurs seuils | `curriculum.json` |
| changer ce qui désigne le meilleur modèle | `eval/validation.json`, ou `eval/campaign.json` pour Airspace |
| retrouver un modèle | `checkpoints/best/` et `checkpoints/latest/` |

## Compiler, puis lancer

Les commandes de compilation, pour Windows et pour Linux, sont dans le [README](../README.md#compiler-et-lancer). Ensuite :

- Après une modification **ou une mise à jour** du dépôt, recompiler `project_dlls` puis relancer `cmake --install build/release`. Les
  lanceurs `.bat` font les deux.
- Après une modification d'un JSON de la copie installée, rien à faire, sauf pour `task.json` : le changer dans le dépôt, puis recompiler
  et réinstaller.
- Les deux seuls dossiers de compilation sont `build/release` et `build/debug`. Ils s'installent dans `install/release` et
  `install/debug`, chacun avec ses projets et leurs modèles.

| Action | Commande |
|---|---|
| Studio | `Lancer_PPOKit_Studio.bat` |
| Jouer le meilleur modèle | `ppokit-run play --project <projet> --realtime` |
| Évaluer le LATEST, ou le BEST | `ppokit-run eval --project <projet>`, plus `--best` ; plus `--suite <nom>` pour une seule suite de `eval/` |
| Reprendre l'entraînement | `ppokit-run train --project <projet>` |
| Repartir de zéro | `ppokit-run train --project <projet> --fresh` |
| Voir la partie sans le Studio | `ppokit-viewer --view <projet>/runtime/<vue>.so --port <port>` (`.dll` sous Windows), avant `play` ou `train` |

Dans le Studio, **Play** joue le BEST et ouvre la vue. **Evaluate** mesure le BEST de BluePatrol, du T-6 et du PC-7, et le LATEST des
autres projets. Pour les deux projets de Cloudbreak, évaluer [en ligne de commande](#cloudbreak--deux-projets-côte-à-côte).

Pour garder plusieurs versions d'un projet, le dupliquer dans `install/release`, à côté de l'original : certains projets lisent des
fichiers voisins (tableau suivant). Une réinstallation ne touche pas à ces doubles : après une modification du C++, y recopier le
dossier `runtime/` de l'original.

## Les sept projets

| Projet | Ce qu'il apprend | Fichiers qu'il lit hors de son dossier | Reprise de l'entraînement versionné |
|---|---|---|---|
| `Examples/Airspace/projects/RLMission` | mission 2D (PPO) | `Examples/Shared/settings`, le BEST de `Examples/Airspace/projects/RLMission` (ses adversaires) | directe |
| `Examples/Airspace/projects/RLSNA` | interception 2D (PPO) | `Examples/Shared/settings` | directe |
| `Examples/BlueDefense/projects/BluePatrol` | défense en équipe 2D (MAPPO) | `Examples/Shared/settings`, le BEST de RLMission (les Rouges) | ajouter `--no-curriculum` : il continue sur la scène de `config/scenario.json`, le 4 contre 4 ; sinon il repart de la première étape, `1v0` |
| `Examples/FlightControl3D/projects/T6` | atterrissage du T-6 (PPO) | aucun | directe |
| `Examples/FlightControl3D/projects/PC7` | atterrissage du PC-7 (PPO) | aucun | aucune : l'entraînement part de zéro, et déplace d'abord le BEST livré dans `checkpoints/archive/` |
| `Examples/FlightControl3D/projects/Trainers` | essai : un seul réseau pour le T-6 et le PC-7 (PPO) | aucun | aucune : départ depuis les poids du T-6, voir le guide, chapitre 14 ; demande un PPOStudio avec le bloc `dynamic_range` |
| `Examples/MultiAircraft/projects/Fleet` | un seul réseau pour six avions, dont deux jamais vus à l'entraînement (PPO) | aucun | aucune : départ depuis les poids du T-6, voir [son guide](multiaircraft/README.md) ; demande un PPOStudio avec le bloc `dynamic_range` |
| `Examples/Cloudbreak/projects/CloudbreakPilot` | pilote de Cloudbreak (PPO) | `../Cloudbreak/config` : le monde du jeu | rien à reprendre : son curriculum est terminé, `train` s'arrête aussitôt |
| `Examples/Cloudbreak/projects/Cloudbreak` | copilote de Cloudbreak (MAPPO) | `../CloudbreakPilot` : le pilote qu'il commande | nommer l'étape : `--curriculum-stage 3v3-consolidation` ; sinon il repart de la première |

RLMission reçoit 152 valeurs : 10 pistes de 9 valeurs, ses munitions et 61 rayons de distance, avec lesquels il contourne les zones
interdites. Il décide du virage, de l'accélération et du tir, mais le tir n'est pas encore appliqué dans le jeu. RLSNA reçoit
6 valeurs et décide du virage et de l'accélération.

Les Rouges de BluePatrol jouent la politique BEST de RLMission, avec les DLL du `runtime/` de RLMission : ce projet doit
donc être installé lui aussi.

Le pilote de Cloudbreak n'est pas à prolonger avec `--no-curriculum` : sans curriculum, il ne s'entraîne qu'à l'exercice de
vitesse (`speed`), et une évaluation de cet exercice peut remplacer son BEST. De plus, le copilote refuse de jouer avec un pilote
qui a changé : voir [Cloudbreak : deux projets côte à côte](#cloudbreak--deux-projets-côte-à-côte).

### Ce que contient `config/`

| Projets | Fichiers | Poids des récompenses |
|---|---|---|
| RLMission, RLSNA | `scenario.json` : la scène d'entraînement ; `rewards.json` : récompenses et longueur d'un épisode ; `evaluation.json` et `evaluation_cases.json` : la scène et les 100 cas d'évaluation | `config/rewards.json` |
| BluePatrol | `scenario.json` : équipes, zones, départs ; `patrol.json` : hippodrome, formation, défense, récompenses | `config/patrol.json` |
| T6, PC7 | `scenario.json` : avion, piste, limites, départs, récompenses | `config/scenario.json`, section `reward` |
| CloudbreakPilot | `pilot.json` : l'exercice du pilote et le projet du jeu | `task.json`, `weight` de chaque récompense |
| Cloudbreak | `arena.json` : le terrain ; `rewards.json` : échelles des récompenses ; `mission_control.json` : le pilote commandé ; `aircraft/`, `weapons/`, `red_types/` : un fichier par avion, arme et type d'adversaire | `task.json`, `weight` de chaque récompense |

Pour les projets dont `project.json` a une entrée `settings`, **Environment** du Studio modifie `config/scenario.json` du projet ouvert.

Une valeur impossible, ou un réglage obligatoire qui manque, arrête le programme : le message donne le fichier, et presque toujours la
clé à corriger. FlightControl3D, Cloudbreak et BluePatrol (`patrol.json`, et `blueDefense` de `scenario.json`) refusent aussi une clé
inconnue. Airspace et les réglages communs l'ignorent sans prévenir : relire le nom des clés ajoutées à la main.

## Les DLL de `runtime/`

`project.json` nomme l'environnement et le réseau (`runtime/<nom>`, sans extension), `network.json` la vue.

| DLL | Rôle | Projets |
|---|---|---|
| `ppokit_graph_network` | exécute et entraîne le réseau de `network.json` ; vient de PPOStudio | tous |
| `rlmission_environment`, `rlsna_environment` | simulation Airspace | RLMission, RLSNA |
| `blue_environment` | simulation BlueDefense | BluePatrol |
| `flight_environment` | simulation JSBSim | T6, PC7 |
| `trainers_environment` | le T-6 et le PC-7 tour à tour | Trainers |
| `fleet_environment` | six avions, de 30 à 78 m/s | Fleet |
| `cloudbreak_environment`, `cloudbreak_pilot_environment` | le jeu, et l'exercice du pilote | Cloudbreak, CloudbreakPilot |
| `flight_visualiser`, port 47000 | vue affichée par `ppokit-viewer` | T6, PC7, Trainers, Fleet |
| `blue_visualiser`, port 47001 | de même | BluePatrol |
| `airspace_visualiser`, port 47002 | de même | RLMission, RLSNA |
| `cloudbreak_visualiser`, port 47002 | de même | Cloudbreak ; CloudbreakPilot n'a pas de vue |

Les projets 3D y ont aussi `resources/jsbsim` : les avions que lit JSBSim.

Si le Studio dit qu'une bibliothèque de `runtime/` manque, il a ouvert le projet du dépôt au lieu de sa copie, ou celle-ci n'est pas
complète : relancer la compilation, puis `cmake --install build/release`.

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

Ces chemins partent du dossier du projet. Il faut donc copier ou déplacer les deux ensemble.

Le BEST du copilote n'accepte que le pilote avec lequel il a appris. Si le LATEST du pilote change, par exemple après un entraînement,
`play` et `eval --best` s'arrêtent, avec un message qui donne les deux solutions : remettre l'ancien pilote, ou accepter le nouveau
dans `mission_control.json`. Le LATEST livré du copilote, lui, ne dit pas quel était son pilote : `eval` et `train` ne préviennent pas.

Pour évaluer l'un ou l'autre, nommer l'étape du curriculum :

~~~sh
ppokit-run eval --project Examples/Cloudbreak/projects/Cloudbreak --suite validation --curriculum-stage 3v3-consolidation
ppokit-run eval --project Examples/Cloudbreak/projects/CloudbreakPilot --suite validation --curriculum-stage cadence
~~~

Sans l'étape, `eval` et le bouton **Evaluate** jouent autre chose : un Bleu qui vole seul pour le copilote, l'exercice `speed` pour le
pilote. Le résultat ne dit pas ce que vaut l'agent.

## Vérifier qu'une réorganisation ne change rien

[`tools/regression/compare_trees.py`](../tools/regression/compare_trees.py) fait jouer, entraîner, reprendre et évaluer
les sept projets de deux installations, puis compare les résultats au bit près. Son en-tête
donne les commandes et ce qui n'est pas couvert.

Un chemin d'avant la réorganisation ne se trouve plus ? Voir [L'ancien rangement](ancien-rangement.md).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
