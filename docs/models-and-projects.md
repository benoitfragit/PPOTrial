# Projets, agents et modèles : qui possède quoi

Ce document fixe la source de référence de chaque fichier des cinq exemples. Il a été
établi lors de la consolidation de novembre 2026 (journal :
`docs/audits/ppokit-consolidation-2026-11.md`).

## Deux dossiers, deux responsabilités

| Dossier | Responsabilité | Lu par |
|---|---|---|
| `Examples/<Exemple>/projects/<Nom>/` | Le **projet PPOKit** : `project.json`, `task.json`, `network.json`, `training.json`, `eval/` et ses poids versionnés, dans `checkpoints/`. C'est ce que le Studio ouvre et ce que `ppokit-run` exécute. | Studio, `ppokit-run`, CI, agents de production |
| `Examples/<Exemple>/Agents/<Agent>/` | Le **code C++ de l'agent** (observations, récompenses, contrôleur) et, pour les anciens learners, leur graphe d'entraînement `graph.json`. Aucun poids. | Compilation des DLL d'environnement, tests |

`task.json` a une seule source par projet : celle du dossier `projects/`. La DLL
d'environnement est compilée avec ce fichier (`ppokit_bind_task_contract`), et c'est lui
que BlueDefense embarque. Exception documentée : les contrôleurs rouges d'Airspace, gelés
par `AGENTS.md`, chargent `task.json` à côté de leur graphe d'entraînement ; la copie de
`Agents/Mission` et `Agents/Interception` est donc conservée, et
`PPOKitRepositoryProjectsTests` vérifie qu'elle reste identique à celle du projet.

## Deux modèles versionnés par projet : LATEST et BEST

Chaque projet versionne deux modèles, et seulement deux. Il n'y a plus de rôle `prod`,
`eval` ni de référence figée à part : `prod` était le BEST, `eval` le LATEST.

| Modèle | Contenu | Qui l'écrit | Qui le lit |
|---|---|---|---|
| **LATEST** (`latest/`) | `training.ppokit` : réseaux, optimiseurs et état aléatoire ; `policy.ppokit` : l'acteur seul | `ppokit-run train`, qui en repart et l'écrase à chaque sauvegarde | la reprise d'entraînement ; `ppokit-run eval` ; l'inférence quand il n'y a pas de BEST |
| **BEST** (`best/`) | `policy.ppokit` : la politique évaluée ; `training.ppokit` : le checkpoint d'entraînement du même update ; `<suite>.json` : le manifeste (update, SHA-256 des deux fichiers, rapport de la campagne, contexte d'évaluation) | une campagne d'évaluation qui passe ses gates et se classe au-dessus du BEST en place | l'inférence (`ppokit-run play`), `--best`, et les agents de production des autres projets |

Règles communes, appliquées par `ppokit-run` pour le Studio, la CLI et la CI :

- **Train** repart du LATEST et l'écrase. Il n'y a pas de dossier de run à part : après un
  entraînement local, Git montre les poids modifiés, à commiter ou à jeter.
- Une **évaluation meilleure** remplace le BEST : politique et checkpoint d'entraînement
  ensemble, sous les mêmes noms de fichiers (`eval/best_store.hpp`).
- L'**inférence** joue le BEST s'il existe, sinon le LATEST.
- Un projet garde **un seul BEST** : une seule suite de `eval/` déclare `"best"`.
- Avec un **curriculum** (BlueDefense : gates 1v0 … 4v4 ; T6 et PC7 : les 13 stages de
  l'échelle de départs), le BEST **suit la gate** en
  cours d'apprentissage. Chaque promotion du curriculum change ce que joue une campagne
  (une gate plus difficile donne un score plus bas) : les métriques de deux gates ne se
  comparent pas. Une campagne jouée à une gate ultérieure remplace donc le BEST d'une gate
  antérieure, jamais l'inverse, et les critères `"best"` de la suite ne départagent qu'à
  l'intérieur d'une gate. Le rapport du manifeste nomme la gate (`"curriculum"`).
- Le BEST de **chaque gate franchie** est conservé entier (politique, checkpoint
  d'entraînement, manifeste) dans `best/stages/<gate>/`, comme les champions par gate de
  l'ancien master. `best/` reste, sous ses noms fixes, le BEST de la gate la plus avancée :
  c'est lui que jouent l'inférence et les agents des autres projets. Un départ de zéro
  (`--fresh`) archive `best/stages/` avec le reste du run.
- Un BEST sans gate enregistrée (antérieur au curriculum) est repris par la première
  campagne du curriculum, et n'est pas conservé dans `best/stages/`. Une campagne jouée
  sans curriculum est classée par les seuls critères de la suite. Les BEST versionnés du
  T6 et du PC7, évalués sur la tâche complète, nomment donc le dernier stage de leur
  curriculum (`runway-heading-offset`) : une campagne ne les remplace qu'en faisant mieux
  à ce stage.
- Pour revenir au BEST, recopier `best/training.ppokit` et `best/policy.ppokit` sur le
  LATEST (ou `git checkout` du dossier `latest/`).
- Un entraînement publie aussi, à côté du LATEST, `generation.json` et `environment_state/`
  (l'état de l'environnement et du curriculum de cet update, avec les empreintes des deux
  fichiers), ainsi que `curriculum-status.json` quand le projet a un curriculum (ce que le
  Studio affiche de sa progression). Pour partager un entraînement local, les commiter avec
  `latest/` ; pour le jeter, les supprimer avec le `git checkout`. Le journal
  (`metrics.jsonl`), les archives et les rapports d'évaluation restent locaux (`.gitignore`).
- La génération dit où en est le curriculum : un checkpoint repris sans elle attache le
  curriculum à son premier stage. Le T6 versionne donc la génération de son LATEST
  (update 870, dernier stage, la tâche complète), publiée par le code de publication de
  PPOKit sur des poids inchangés. Un `curriculum.json` modifié ne reprend plus cette
  génération : il faut alors la republier ou repartir de zéro (`--fresh`).

| Exemple | Projet | LATEST | BEST |
|---|---|---|---|
| FlightControl3D T6 | `Examples/FlightControl3D/projects/T6` | `checkpoints/latest/` : update 870 | `checkpoints/best/` : update 870, politique et entraînement (suite `validation`) |
| FlightControl3D PC7 | `Examples/FlightControl3D/projects/PC7` | aucun : le premier entraînement part de zéro | `checkpoints/best/` : politique de l'update 610, sans checkpoint d'entraînement (suite `validation`) |
| RLMission | `Examples/Airspace/projects/RLMission` | `checkpoints/latest/` : update 127 (l'ancien `eval`) | `checkpoints/best/` : l'ancien `prod`, politique seule, update non enregistré (suite `campaign`) |
| RLSNA | `Examples/Airspace/projects/RLSNA` | `checkpoints/latest/` : update 888 (l'ancien `eval`) | `checkpoints/best/` : l'ancien `prod`, politique seule, update non enregistré (suite `campaign`) |
| BlueDefense MAPPO | `Examples/BlueDefense/projects/BluePatrol` | `checkpoints/shared/latest/` (`training.ppokit`, `policy.ppokit`) : update 5250 | `checkpoints/shared/best/` : update 5250, politique et entraînement (suite `validation`) |
| Cloudbreak, pilote | `Examples/Cloudbreak/projects/CloudbreakPilot` | `checkpoints/latest/` : update 410, avec sa génération (dernier stage, curriculum terminé) | `checkpoints/best/` : update 410, politique et entraînement (suite `validation`) |
| Cloudbreak, copilote | `Examples/Cloudbreak/projects/Cloudbreak` | `checkpoints/latest/` : update 1566, sans génération : celle de son run appartient au curriculum tronqué à `4v0`, et `train` reprend ce LATEST au premier stage (README de Cloudbreak, n° 147) | `checkpoints/best/` : update 1566, gate `4v0`, politique et entraînement (suite `validation`) |

BlueDefense garde la racine `checkpoints/shared` : ses workflows CI restaurent et publient
ces chemins. Ses fichiers portent les mêmes noms que ceux des autres projets.

Un BEST sans checkpoint d'entraînement (PC7, RLMission, RLSNA) n'en a jamais eu dans le
dépôt : son optimiseur n'est pas reconstructible. Il le reçoit à sa première promotion.

Les agents de production d'Airspace lisent leur politique dans le dossier `best/` du projet
de leur famille (`latest/` pour l'entité évaluée par l'ancien évaluateur). Le BEST de
RLMission est donc aussi l'adversaire rouge de BlueDefense : une promotion de RLMission
change cet adversaire, comme le faisait la promotion de l'ancien rangement.

### Provenance des poids (conversion depuis master)

Les fichiers ont été déplacés ou copiés octet pour octet ; aucun n'a été réécrit.

| Fichier actuel | SHA-256 (début) | Origine |
|---|---|---|
| `T6/checkpoints/best/policy.ppokit`, `T6/checkpoints/latest/policy.ppokit` | `00d13803d680` | `resources/model/FlightControl3D/t6texan2_joint_v5/best/flight_870_092d842f035af06e.txt`, commit `b5ea3196`, update 870 |
| `T6/checkpoints/best/training.ppokit`, `T6/checkpoints/latest/training.ppokit` | `b37b2553604f` | checkpoint d'entraînement de l'update 870, converti depuis l'archive du run FlightControl3D d'origine (voir `README.md`) |
| `PC7/checkpoints/best/policy.ppokit` | `74a7e2851672` | `flight_610_0b6a880567ae4791.txt`, commit `dfeb2b43`, run CI 45460292649, update 610 |
| `RLMission/checkpoints/best/policy.ppokit` | `042716ef553f` | `resources/model/RLMission/prod/model.pt`, commit `b5ea3196` |
| `RLMission/checkpoints/latest/policy.ppokit` | `408db35fdc5e` | `resources/model/RLMission/eval/model.pt`, commit `b5ea3196`, update 127 |
| `RLSNA/checkpoints/best/policy.ppokit` | `53bda4a79326` | `resources/model/RLSNA/prod/model.pt`, commit `b5ea3196` |
| `RLSNA/checkpoints/latest/policy.ppokit` | `1121354dc4c1` | `resources/model/RLSNA/eval/model.pt`, commit `b5ea3196`, update 888 |
| `BluePatrol/checkpoints/shared/best/policy.ppokit` | `ba73abb4e6c8` | `resources/model/BluePatrol/prod/blue_patrol_generalized_v10.txt`, commit `b5ea3196`, run CI 42639806607, update 5250 |

Le rapport de chaque manifeste `best/<suite>.json` est celui d'une campagne réellement
jouée par `ppokit-run eval` sur la politique qu'il nomme ; rejouée, elle redonne les mêmes
épisodes.

## Confirmer une validation (T6)

La suite `validation` du T6 décide sur 20 épisodes : un succès de plus ou de moins change son
verdict (le seuil de 0,92 exige 19 succès sur 20). La suite `eval/confirmation.json` rejoue
les mêmes critères sur 100 autres graines. Elle ne tourne pas pendant l'entraînement et ne
classe pas le BEST :

```
ppokit-run eval --project Examples/FlightControl3D/projects/T6 --suite confirmation --model LATEST
```

Sur la CI, le workflow d'entraînement du T6 la joue après une validation réussie (compte
rendu seulement), et l'entrée `confirm_only` la rejoue seule sur le LATEST d'un run précédent
(`resume_run_id`) : son résultat est alors le verdict du run. Le LATEST versionné
(update 870) y obtient 95 arrêts sur 100.

## Contenus identiques conservés volontairement

- Le BEST et le LATEST du T6, de BlueDefense et des deux projets de Cloudbreak ont
  aujourd'hui les mêmes octets (updates 870, 5250, 410 pour le pilote et 1566 pour le
  copilote) : le dernier entraînement versionné est aussi le meilleur évalué. Ils divergent
  dès qu'un entraînement écrit le LATEST.
- `T6` et `PC7` ont les mêmes `network.json`, `training.json` et `eval/validation.json` :
  deux projets indépendants de même forme, réglables séparément.
- `Examples/Shared/settings/Platforms` : `restrictedzone.json` et `sam.json`, `aircraft.json`
  et `mobile.json` sont des profils distincts, désignés par leur nom, dont le contenu
  coïncide aujourd'hui.

Aucun de ces fichiers n'est un doublon à supprimer : chacun est désigné par un chemin
qu'un projet, un test ou un workflow utilise.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
