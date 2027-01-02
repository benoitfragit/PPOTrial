# L'ancien rangement : où sont passés les fichiers

Cette page sert à qui a une copie, une branche ou des notes d'avant la réorganisation des projets. Le rangement
actuel est décrit dans [Les projets : où trouver quoi](projets.md).

## Les fichiers des projets

| Avant | Maintenant |
|---|---|
| `<projet>/*.dll`, `<projet>/*.so`, `<projet>/runtime/` | `runtime/` de la copie du projet, dans `install/release` |
| `Airspace/settings/Scenarios/Playground.json` | `RLMission/config/scenario.json` |
| `Airspace/settings/Scenarios/RLSNATraining.json` | `RLSNA/config/scenario.json` |
| `Airspace/settings/Training/<agent>.json` | `<agent>/config/rewards.json` |
| `Airspace/settings/Scenarios/Evaluation/<agent>.json` | `<agent>/config/evaluation.json` |
| `Airspace/settings/Evaluation/Cases/<agent>.json` | `<agent>/config/evaluation_cases.json` |
| `BluePatrol/scenario.json` | `BluePatrol/config/scenario.json` |
| `BluePatrol/blue_patrol_training.json` | `BluePatrol/config/patrol.json` |
| `tools/ci/adaptive_curriculum/gates.json` | `BluePatrol/curriculum.json` |
| `FlightControl3D/projects/T6`, `PC7` | `FlightControl3D/projects/Fleet` : un seul réseau pour six avions ; les scénarios sont `config/t6texan2.json` et `config/pc7.json` |
| `Cloudbreak/aircraft/`, `weapons/`, `red_types/` | `Cloudbreak/config/aircraft/`, `weapons/`, `red_types/` |
| `Cloudbreak/qualification.json`, `CloudbreakPilot/qualification.json` | `reports/qualification.json` de chaque projet |
| `Examples/Cloudbreak/qualification/*.json` | `Cloudbreak/reports/` |

## Le dossier `install/release`

Avant, on jouait et on entraînait dans les projets du dépôt, qui recevaient des DLL. Maintenant, `cmake --install build/release` remplit
[`install/release`](../README.md#le-dossier-installrelease), et tout se passe là.

- Les modèles que vous aviez entraînés dans le dépôt y sont copiés avec le reste, à la première installation. Ils y restent, même si
  vous remettez ensuite le dépôt à sa version livrée.
- Supprimer les anciennes DLL du dépôt : les dossiers `Examples/*/projects/*/runtime`, et celles restées à côté d'un `project.json`.
  Sinon, un projet du dépôt ouvert par erreur tournerait encore avec elles.
- La liste des projets récents du Studio montre encore les anciens dossiers : ouvrir ceux de `install/release/Examples`.

## Le code C++

Les dossiers du code ont changé de place :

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

## Les réglages retirés

Des réglages sans effet, ou écrits en double, ont été retirés : ils faisaient croire à tort qu'on pouvait régler quelque chose là.
L'apprentissage se règle dans `training.json`, et les évaluations dans `eval/`.

| Fichier | Réglages retirés |
|---|---|
| T6, PC7 : `scenario.json`, `training` | `gamma` (l'environnement prend celui de `training.json`), `rolloutSteps`, `minibatch`, `epochs`, `hiddenWidth`, `actorRate`, `criticRate`, `lambda`, `clip`, `entropy`, `targetKl`, `adamBeta1`, `adamBeta2`, `adamEpsilon`, `checkpointDirectory` |
| T6, PC7 : `scenario.json`, le reste | `evaluation.everyUpdates`, `evaluation.minimumSuccessRate`, `diagnostics.logEveryUpdates`, `runtime.maxSpeed` |
| BluePatrol : `patrol.json` | `training.rolloutSteps`, `maxUpdates`, `checkpointEvery`, `saveEveryUpdates` ; `evaluation.episodes`, `seed`, `minimumTrackingFraction` ; `teammateVulnerabilityWeight`, `patrolProgressWeight`, `patrolCrossTrackWeight`, `patrolCrossTrackScaleMeters` |
| `Examples/Shared/settings/Platforms/Mobile/*.json` | `SNAControl.Available` |

Trois fichiers sont supprimés : aucun programme ne lisait `Airspace/settings/Evaluation/InitialStates.json`, aucun scénario n'utilisait
`Platforms/Mobile/mobile.json`, et `AgentProfiles.json` ne faisait que traduire le profil et le mode d'un agent.

## Garder une copie personnelle faite avant

La placer dans `install/release`, à côté du projet d'origine, puis :

- **T6, PC7, BluePatrol, CloudbreakPilot, Cloudbreak :** la copie reste comme elle est. Remplacer seulement ses DLL, dans `runtime/` ou
  à côté de son `project.json`, par le dossier `runtime/` du projet d'origine. Les réglages retirés du tableau ci-dessus sont encore
  acceptés, sans effet.
- **BluePatrol, si la copie est refusée au chargement :** le message nomme la clé. `patrol.json` et `blueDefense` de `scenario.json`
  n'acceptent plus une clé oubliée ou inconnue : la reprendre du projet d'origine, ou la retirer.
- **RLMission, RLSNA, si la copie est refusée au chargement :** le message nomme le fichier et la clé. Une entité sans `type`, un `side`
  inconnu ou une `platform` qui n'existe pas arrêtent maintenant le programme. Un adversaire ne peut plus jouer le modèle de RLSNA
  (profil `RLSNA`, mode `production`), seulement celui de RLMission.
- **BluePatrol**, pour l'entraîner avec son curriculum : y copier aussi le `curriculum.json` du projet d'origine, et écrire
  `"externalCurriculum": "curriculum.json"` dans son `project.json`.
- **RLMission, RLSNA :** leurs réglages étaient hors de la copie. Y copier les dossiers `config/` et `runtime/` du projet
  d'origine, ainsi que son `project.json` et son `network.json`, puis reporter ses propres changements.
- **RLMission, pour garder un modèle entraîné avant le 31 décembre 2026 :** le réseau du projet a changé depuis et ne charge plus ce
  modèle. Donner à la copie le réseau d'avant : `git show 3d772f4:Examples/Airspace/projects/RLMission/network.json`.

Ce rangement n'a pas changé les modèles : ils ne contiennent aucun de ces chemins. Les rapports d'évaluation notent l'empreinte du
fichier de réglages : le Studio refuse donc de comparer par paires un rapport d'avant et un d'après, il faut évaluer de nouveau.

Pour retrouver l'ancien rangement : `git checkout d63cd6c`, le dernier commit d'avant, puis recompiler et réinstaller.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
