# Régler les exemples 2D

Cette page décrit les réglages de RLMission, RLSNA et BluePatrol. Les autres jeux ont leur propre page, en anglais :
[FlightControl3D](flightcontrol3d/reference.md) et [Cloudbreak](cloudbreak/README.md).

## Où est quoi

Un projet est dans `Examples/Airspace/projects/RLMission`, `Examples/Airspace/projects/RLSNA` ou
`Examples/BlueDefense/projects/BluePatrol`. Les réglages communs aux trois sont dans `Examples/Shared/settings`. Les programmes lisent
la copie de ces dossiers dans [`install/release`](../README.md#le-dossier-installrelease) : c'est elle qu'il faut changer.

| Je veux changer… | J'ouvre |
|---|---|
| les avions, les équipes, les cibles, les départs | `config/scenario.json` du projet |
| les récompenses de RLMission ou de RLSNA | `config/rewards.json` du projet |
| la patrouille, la formation et les récompenses de BluePatrol | `config/patrol.json` du projet |
| les 100 cas d'évaluation de RLMission ou de RLSNA | `config/evaluation_cases.json` du projet |
| la scène et la durée de ces cas | `config/evaluation.json` du projet |
| l'apprentissage | `training.json` du projet |
| le rythme des évaluations et le choix du BEST | `eval/campaign.json` (Airspace) ou `eval/validation.json` (BluePatrol) |
| la vitesse, le virage ou la portée d'un avion | `Platforms/Mobile/<avion>.json`, dans les réglages communs |
| le rayon d'une zone interdite | `Platforms/RestrictedZone/<zone>.json`, dans les réglages communs |
| la taille du monde et le pas de temps | `Environment.json`, dans les réglages communs |

## Les règles communes

- Chaque fichier de `config/` et des réglages communs contient `"formatVersion": 2`.
- Une valeur impossible, ou un réglage obligatoire qui manque, arrête le programme : le message donne le fichier, et presque toujours
  la clé à corriger.
- **Une clé mal écrite peut passer inaperçue.** Dans `config/` et les réglages communs, seuls `patrol.json`, la section `blueDefense`
  et les poids des récompenses refusent un nom inconnu. Ailleurs, il est ignoré.
- Un réglage est lu au démarrage : il s'applique au prochain lancement. Aucun programme ne réécrit ces fichiers, sauf
  **Environment** dans le Studio, qui enregistre `config/scenario.json`.
- Les distances sont en mètres, les vitesses en m/s, les angles en radians, sauf si le nom de la clé dit `Degrees`.
- Les réglages communs servent à plusieurs projets : changer `Environment.json` change le monde des trois.

## La scène : `scenario.json`

~~~json
"blue": {
  "type": "Aircraft",
  "platform": "trainingaircraft",
  "side": "Friend",
  "target": "obj2",
  "agents": [{"profile": "RLMission", "mode": "training"}]
}
~~~

| Clé | Sens |
|---|---|
| `type` | `Mobile` (un avion), `RestrictedZone` (une zone interdite) ou `Objective`. Airspace accepte aussi les anciens noms `Aircraft` et `SAM` pour les deux premiers |
| `platform` | nom du fichier de `Platforms/`, sans `.json` |
| `side` | `Friend` ou `Hostile` |
| `target` | nom de l'entité visée |
| `agents` | qui la pilote : un profil et un mode |

Le mode `training` désigne l'agent qui apprend. Un adversaire a le profil `RLMission` et le mode `production` : il joue le BEST de
RLMission. Sans BEST, ou quand ce BEST vient d'un autre réseau, il n'a pas de pilote et l'entraînement tourne quand même. Dans
`evaluation.json`, l'avion évalué est lui aussi en mode `production`. Une entité sans agent n'est pas pilotée par un réseau. Un
nouveau profil s'ajoute dans la fonction `CreateAgent` de
[`airspacemeta.cpp`](../Examples/Airspace/RL/Environment/airspacemeta.cpp).

## Les récompenses d'Airspace : `rewards.json`

- `rewards.weights` : un poids par récompense, 12 pour RLMission et 8 pour RLSNA. Un nom oublié ou inconnu est refusé.
- `rewards.clamp` : la récompense d'un pas est ramenée entre `-clamp` et `+clamp`.
- `training.rolloutSteps` : le nombre de pas maximal d'un **épisode** (2 021 pour RLMission, 800 pour RLSNA). Le nombre de pas
  entre deux mises à jour du réseau est `ppo.rollout_steps`, dans `training.json`.

## L'évaluation d'Airspace

`config/evaluation.json` décrit la scène comme `scenario.json`, avec une section `evaluation` : l'entité évaluée, le nombre de cas
(`nbTests`), leur durée en pas (`nbSteps`) et la taille du monde. `config/evaluation_cases.json` donne la position, le cap et la
vitesse de chaque entité au départ de chaque cas. `ppokit-run` joue ces 100 cas toutes les 5 mises à jour
(`during_training.every_updates` dans `eval/campaign.json`).

## Les avions et les zones : `Platforms/`

| Fichier | Qui l'utilise | Vitesse max. | Accélération max. | Virage max. (rad/s) | Portée | Demi-angle de tir |
|---|---|---:|---:|---:|---:|---:|
| `Mobile/trainingaircraft.json` | l'agent de RLMission | 700 | 600 | 0,7 | 5 000 | 3,147 |
| `Mobile/aircraft.json` | son adversaire | 400 | 100 | 0,4 | 4 000 | 1,047 |
| `Mobile/evalaircraft.json` | les deux avions de RLSNA | 600 | 100 | 0,4 | 8 000 | 1,047 |
| `Mobile/defender_car.json` | les Bleus de BluePatrol | 750 | 100 | 0,8 | 5 000 | 3,147 |
| `Mobile/attacker_car.json` | les Rouges de BluePatrol | 400 | 100 | 0,4 | 4 000 | 1,047 |
| `RestrictedZone/sam.json` | les zones de RLMission | | | | 7 000 | |
| `RestrictedZone/restrictedzone.json` | les zones de BluePatrol | | | | 7 000 | |

Les clés sont `MaxSpeed`, `MaxAcceleration` et `MaxRotAcceleration` dans `FlightModel`, `MaxNoEscapeZoneRange` et `MaxShootAngle` dans
`SNA`. `defender_car.json` a en plus `CruiseSpeed` (300) : la vitesse au départ et en patrouille.

Le rayon d'une zone interdite est sa portée. Les capteurs la signalent un peu avant, à 1,1 fois ce rayon.

## La scène de BluePatrol : la section `blueDefense`

`scenario.json` contient deux modèles, `blue_template` et `red_template` : le programme crée autant de Bleus et de Rouges que demandé.

| Clé | Sens |
|---|---|
| `blueTeam.activeCount` | nombre de Bleus, de 1 à 9 |
| `redTeam.activeCount` | nombre de Rouges, de 0 à 10 |
| `redTeam.delayedActivationProbability` | chance qu'un Rouge arrive plus tard, entre `minimumActivationDelaySteps` et `maximumActivationDelaySteps` |
| `redSpawn` | où les Rouges apparaissent : distance (`minimumWorldScale`, `maximumWorldScale`), direction (0° en face de l'objectif, ±90° sur les côtés) et écart minimal entre eux |
| `objectiveSpawn.mode` | `fixed` : l'objectif ne bouge pas ; `randomized` : tiré au sort |
| `restrictedZoneSpawn` | la zone amie, dangereuse pour les Rouges : position et chance d'être là |
| `restrictedZones` | les zones hostiles : une liste d'éléments avec `id`, `platform`, `enabledProbability` et une position, fixe (`fixedPosition`) ou tirée au sort (`randomPosition`) |

`restrictedZones.enabled: false` éteint toutes les zones hostiles. Avec `oppositeObjective: true`, une zone se place toujours du côté
opposé à l'objectif.

Pendant un entraînement avec curriculum, l'étape remplace les effectifs et peut éteindre toutes les zones. `scenario.json` sert
pour tout le reste.

## Les réglages de BluePatrol : `patrol.json`

| Section | Contenu |
|---|---|
| `patrol.racetrack` | l'hippodrome : longueur, largeur, orientation et position, tirées au sort entre `min` et `max` |
| `patrol.formation` | la distance et l'angle entre le leader et ses équipiers |
| `patrol.defense` | à partir de quelle distance et de quel danger un Rouge compte comme une menace |
| `training.seed` | graine des épisodes d'entraînement |
| `evaluation.maxSteps` | durée maximale d'un épisode d'évaluation, en pas |
| `rewards` | poids, limites et réglages de la patrouille sans Rouge |

Le rôle de chaque poids est dans [Adapter l'agent Blue](adapter-agent-blue.md#les-poids).

## L'apprentissage : `training.json`

Ce fichier est au format de PPOStudio, le même pour tous les projets : `gamma`, `lambda`, `rollout_steps`, `minibatch`, `epochs`, pas
d'apprentissage, `clip`, `entropy_coefficient`, `seed`. Un même `seed` redonne le même entraînement. Le nombre de threads
(`ppokit-run train --threads auto`) change la vitesse, pas le résultat.

### Exemple : ce que change chaque réglage de RLMission

RLMission doit atteindre sa cible sans traverser les zones interdites. Un entraînement de zéro dure quelques minutes : c'est un bon
projet pour essayer un réglage. Chaque ligne ci-dessous change une seule chose dans le projet livré, puis l'entraîne de zéro pendant
deux millions de pas (120 mises à jour du projet livré). Les nombres sont des cas réussis sur 100, en moyenne sur les dix dernières
évaluations.

| Ce qui change | `seed` 1 | `seed` 2 | Pourquoi |
|---|---:|---:|---|
| rien | 87 | 85 | |
| `network.json` : sans le bloc `trunk` de l'acteur | 27 | 44 | sans couche cachée, l'agent ne peut pas combiner ses rayons de distance pour choisir un côté |
| `value_normalization` : retiré | 31 | 18 | les récompenses cumulées dépassent 200 : l'erreur du critique, bien plus grande que celle de l'acteur, mène alors seule les couches qu'ils partagent |
| `gamma` : 0,99 au lieu de 0,997 | 66 | 60 | contourner coûte maintenant et rapporte plus tard : ce qui arrive dans 200 pas compte pour 13 % avec 0,99, pour 55 % avec 0,997 |
| `rollout_steps` 2 021, `minibatch` 64, sans `environments` | 47 | 60 | chaque mise à jour ne voit que quelques parties : les résultats sautent d'une évaluation à l'autre |

Ces notes montent et descendent d'une évaluation à l'autre : le BEST garde la meilleure. Il a atteint de 93 à 100 cas réussis dans les
six entraînements de ce projet menés au moins jusqu'à 150 mises à jour.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
