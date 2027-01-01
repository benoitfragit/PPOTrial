# Les modèles : LATEST, BEST et leur origine

Cette page dit quels modèles chaque projet garde, qui les écrit et qui les lit. L'arborescence et les réglages sont dans
[Les projets : où trouver quoi](projets.md).

## Deux modèles par projet

| Modèle | Contenu | Qui l'écrit | Qui le lit |
|---|---|---|---|
| **LATEST** (`checkpoints/latest/`) | `training.ppokit` : réseaux, optimiseurs et état aléatoire ; `policy.ppokit` : l'acteur seul | `ppokit-run train`, qui en repart et l'écrase à chaque sauvegarde | `train`, `ppokit-run eval`, et `ppokit-run play` quand il n'y a pas de BEST |
| **BEST** (`checkpoints/best/`) | `policy.ppokit` : la politique évaluée ; `training.ppokit` : l'entraînement de la même mise à jour ; `<suite>.json` : les empreintes SHA-256 et le rapport de l'évaluation | une évaluation jouée pendant l'entraînement, quand elle passe ses critères et se classe au-dessus du BEST en place | `ppokit-run play`, `eval --best`, et les projets qui jouent contre ce modèle |

- `ppokit-run eval`, lancé à la main, mesure seulement : il ne change aucun modèle.
- Un projet a **un seul BEST** : une seule suite de `eval/` déclare `"best"`.
- `task.json` et `network.json` font partie du modèle : s'ils changent de forme, les anciens poids sont refusés.
- Pour revenir au BEST, recopier `best/training.ppokit` et `best/policy.ppokit` dans `latest/`.

## Un entraînement écrit dans la copie installée

`train` change les modèles du projet de [`install/release`](../README.md#le-dossier-installrelease), pas ceux du dépôt. Une seule
évaluation suffit souvent à y remplacer le BEST livré.

- À côté du LATEST, l'entraînement écrit `generation.json` et `environment_state/` : ils disent où en est l'environnement
  et le curriculum. `curriculum-status.json` est ce que le Studio affiche.
- **Revenir aux modèles livrés** : supprimer le dossier `checkpoints/` de la copie, puis relancer `cmake --install build/release`.
- Git ne suit pas `install/` : `git clean -x` l'efface, vos entraînements avec.
- **Livrer un modèle entraîné** : remplacer tout le dossier `checkpoints/` du dépôt par celui de la copie, puis commiter. Les fichiers
  vont ensemble : un `latest/` mêlé à un autre `generation.json` arrête `train` sur « generation digest mismatch ».
- Un départ de zéro (`--fresh`) n'efface rien : il déplace d'abord l'ancien LATEST, le BEST et le journal dans
  `checkpoints/archive/run-<date>/`. **Le premier `train` du PC-7 fait de même**, car ce projet n'a pas de LATEST : `play` joue
  ensuite le nouvel agent, qui débute.
- **RLMission est l'adversaire de BluePatrol.** Un entraînement de RLMission peut remplacer son BEST dès la première
  évaluation : les Rouges du BluePatrol installé changent alors aussi. Sans ce BEST, archivé par un départ de zéro, BluePatrol
  refuse de démarrer et nomme le fichier qui manque.
- **RLMission, entraîné chez vous avant le 31 décembre 2026 :** son réseau a changé, et la réinstallation garde vos modèles, qui ne se
  chargent plus. Supprimer le dossier `checkpoints/` de la copie, puis réinstaller. Pour les garder, voir
  [L'ancien rangement](ancien-rangement.md#garder-une-copie-personnelle-faite-avant).

## Avec un curriculum

- Le BEST **suit l'étape**. Deux étapes n'ont pas la même difficulté, donc leurs scores ne se comparent pas : une évaluation
  à une étape plus avancée remplace le BEST d'une étape précédente, jamais l'inverse. Les critères `"best"` de la suite ne
  départagent que deux évaluations de la même étape.
- Le BEST de **chaque étape franchie** est gardé dans `best/stages/<étape>/`.
- Un BEST obtenu sans curriculum, comme celui de BluePatrol, est remplacé par la première évaluation du curriculum, même à
  la première étape. Il reste dans `best/stages/standard.training/`.
- Sans `generation.json`, une reprise recommence le curriculum à sa première étape. C'est le cas de BluePatrol, à reprendre avec
  `--no-curriculum`, et du copilote de Cloudbreak, à reprendre avec `--curriculum-stage 3v3-consolidation`.
- Si `curriculum.json` a changé, la reprise est refusée. `--restart-curriculum` garde l'agent et suit le nouveau plan à partir de
  l'étape atteinte.

## Les modèles du dépôt

| Projet | LATEST | BEST |
|---|---|---|
| `Examples/FlightControl3D/projects/T6` | mise à jour 870, dernière étape | le même (suite `validation`) |
| `Examples/FlightControl3D/projects/PC7` | aucun : l'entraînement part de zéro | mise à jour 610, politique seule (suite `validation`) |
| `Examples/Airspace/projects/RLMission` | mise à jour 120 | le même (suite `campaign`) |
| `Examples/Airspace/projects/RLSNA` | mise à jour 888 | politique seule, mise à jour non connue (suite `campaign`) |
| `Examples/BlueDefense/projects/BluePatrol` | mise à jour 5250, sans génération : reprendre avec `--no-curriculum` | mêmes poids (suite `validation`) |
| `Examples/Cloudbreak/projects/CloudbreakPilot` | mise à jour 1080, curriculum terminé | le même (suite `validation`) |
| `Examples/Cloudbreak/projects/Cloudbreak` | mise à jour 1177, sans génération : reprendre avec `--curriculum-stage 3v3-consolidation` | le même, étape `3v3-consolidation` (suite `validation`) |

BluePatrol range ses modèles dans `checkpoints/shared/latest/` et `checkpoints/shared/best/` : ses workflows CI restaurent
et publient ces chemins.

Un BEST « politique seule » se joue, mais l'entraînement ne peut pas en repartir. Il reçoit son `training.ppokit` à la
première évaluation qui le remplace.

### Origine des poids

Le copilote de Cloudbreak a été entraîné de zéro le 1er janvier 2027, en environ 5 heures de CI, puis consolidé une heure :
[réglages et commandes](cloudbreak/training.md#retrain-the-versioned-copilot).

RLMission a été entraîné de zéro le 31 décembre 2026, avec les réglages du projet. Pour le refaire, supprimer le dossier
`checkpoints/` de la copie installée, puis lancer `ppokit-run train --fresh --updates 120` sur ce projet : environ 12 minutes sur un
seul cœur. [Ce que change chaque réglage](configuration-guide.md#exemple--ce-que-change-chaque-réglage-de-rlmission).

Les modèles de FlightControl3D, de RLSNA et de BlueDefense viennent d'un format plus ancien. Ils ont été convertis sans
nouvel entraînement.

| Fichier | SHA-256 (début) | Origine |
|---|---|---|
| `T6/checkpoints/best/policy.ppokit`, `T6/checkpoints/latest/policy.ppokit` | `00d13803d680` | `flight_870_092d842f035af06e.txt`, commit `b5ea3196`, mise à jour 870 |
| `T6/checkpoints/best/training.ppokit`, `T6/checkpoints/latest/training.ppokit` | `b37b2553604f` | archive du [run CI 53](https://github.com/benoitfragit/PPOTrial/actions/runs/45572775396) |
| `PC7/checkpoints/best/policy.ppokit` | `74a7e2851672` | `flight_610_0b6a880567ae4791.txt`, commit `dfeb2b43`, [run CI 45460292649](https://github.com/benoitfragit/PPOTrial/actions/runs/45460292649), mise à jour 610 |
| `RLSNA/checkpoints/best/policy.ppokit` | `53bda4a79326` | ancien `prod/model.pt`, commit `b5ea3196` |
| `RLSNA/checkpoints/latest/policy.ppokit` | `1121354dc4c1` | ancien `eval/model.pt`, commit `b5ea3196`, mise à jour 888 |
| `BluePatrol/checkpoints/shared/best/policy.ppokit` | `ba73abb4e6c8` | `blue_patrol_generalized_v10.txt`, commit `b5ea3196`, run CI 42639806607, mise à jour 5250 |

## Confirmer une validation du T-6

La suite `validation` du T-6 décide sur 20 épisodes : un arrêt de plus ou de moins change son verdict (le seuil de 0,92
demande 19 arrêts sur 20). La suite `eval/confirmation.json` rejoue les mêmes critères sur 100 autres graines. Elle ne
tourne pas pendant l'entraînement et ne choisit pas le BEST :

```
ppokit-run eval --project Examples/FlightControl3D/projects/T6 --suite confirmation --model LATEST
```

Le LATEST du dépôt (mise à jour 870) y obtient 95 arrêts sur 100.

## Des fichiers identiques, gardés exprès

- `T6` et `PC7` ont les mêmes `network.json`, `training.json` et `eval/validation.json` : deux projets de même forme, à
  régler séparément.
- Dans `Examples/Shared/settings/Platforms/RestrictedZone`, `restrictedzone.json` et `sam.json` ont les mêmes valeurs : l'un
  sert à BluePatrol, l'autre à RLMission.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
