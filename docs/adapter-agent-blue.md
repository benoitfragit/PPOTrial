# Adapter l'agent Blue

BluePatrol est le projet de défense en équipe : **P Bleus (1 à 9)** protègent un objectif contre **N Rouges (0 à 10)**, en 2D.
Un seul réseau pilote tous les Bleus : c'est ce que MAPPO entraîne. Chaque Rouge joue le BEST de RLMission. Sans Rouge, les
Bleus patrouillent en formation sur un hippodrome.

Cette page dit comment lancer le projet, ce que l'agent voit, ce qu'il commande, ce qui le récompense, et quels fichiers changer.
Les réglages généraux du dépôt sont dans [Les projets : où trouver quoi](projets.md).

## Lancer

| Je veux… | Commande |
|---|---|
| ouvrir le projet dans le Studio | `Lancer_PPOKit_Studio.bat Examples\BlueDefense\projects\BluePatrol` |
| regarder jouer le BEST | `ppokit-run play --project Examples/BlueDefense/projects/BluePatrol --realtime` |
| évaluer le BEST | `ppokit-run eval --project Examples/BlueDefense/projects/BluePatrol --best` |
| continuer l'entraînement, à 4 contre 4 | `ppokit-run train --project Examples/BlueDefense/projects/BluePatrol --no-curriculum` |
| repartir de zéro, avec le curriculum | `ppokit-run train --project Examples/BlueDefense/projects/BluePatrol --fresh` |

Sans option, `train` et le bouton **Train** du Studio reprennent le curriculum à sa première étape, `1v0`, et la première évaluation
remplace le BEST. L'ancien BEST reste dans `checkpoints/shared/best/stages/standard.training/`.

Pour voir la partie, ouvrir la vue avant de lancer `play` ou `train` (le Studio le fait tout seul). Sous Windows, le fichier finit
par `.dll` :

```sh
ppokit-viewer --view Examples/BlueDefense/projects/BluePatrol/runtime/blue_visualiser.so --port 47001
```

La vue est une carte vue de dessus, nord en haut :

- la zone défendue, l'objectif, les zones interdites et le rectangle d'échec ;
- l'hippodrome et ses points de passage ;
- chaque Bleu avec sa trace, son rôle (`L` pour le leader, `W1`, `W2`… pour les équipiers), son cône de tir et sa référence de
  patrouille ;
- chaque Rouge avec sa trace et son cône.

On la déplace en la faisant glisser, on zoome à la molette, et un clic sur un Bleu montre ses rayons de distance. Regarder ne
change rien à la partie.

## Un pas de simulation

~~~text
1. blue_environment lit le monde et construit une observation de 295 valeurs par Bleu.
2. Le réseau (ppokit_graph_network) rend deux commandes par Bleu : virage et accélération.
3. Le monde avance de 0,2 s : physique, collisions, tirs, zones.
4. blue_environment calcule les 15 récompenses de chaque Bleu et dit si l'épisode est fini.
5. En entraînement seulement : ppokit-run garde la transition, puis met les réseaux à jour tous les 2 048 pas.
~~~

`play` et `eval` n'utilisent que l'acteur. Le critic, les récompenses et l'optimiseur ne servent qu'à l'entraînement.

## Les réseaux

Les deux réseaux sont décrits dans [`network.json`](../Examples/BlueDefense/projects/BluePatrol/network.json).

```mermaid
flowchart LR
    ECS["État ECS du monde"] --> BUILD["BuildGeneralizedObservations<br/>observation v10 · 295 float par Bleu"]

    BUILD --> DIRECT["État propre · rôle<br/>LiDAR · guidage · P/N"]
    BUILD --> REDS["Pistes rouges<br/>masque N"]
    BUILD --> TEAM["Pistes alliées + objectif<br/>masque P"]

    REDS --> RED_ATT["Attention rouge masquée<br/>encodeur tanh 13 → 8<br/>contexte + moyenne + maximum = 24"]
    TEAM --> TEAM_ATT["Attention alliés/objectif masquée<br/>encodeur tanh 9 → 6<br/>contexte + moyenne + maximum = 18"]

    DIRECT --> COMPACT["Observation acteur compacte<br/>124 float"]
    RED_ATT --> COMPACT
    TEAM_ATT --> COMPACT

    subgraph EXEC["Acteur partagé · exécution décentralisée"]
        ACTOR["Acteur de network.json<br/>MLP gaussien partagé<br/>124 → 128 ReLU → 128 ReLU → 2 linéaires"]
        POLICY["Sorties politique<br/>μ rotation · μ accélération<br/>+ log_std appris en entraînement"]
        SELECT["Entraînement : échantillon gaussien<br/>Inférence : moyenne μ"]
    end

    COMPACT --> ACTOR --> POLICY --> SELECT
    SELECT --> CLAMP["Saturation [-1, 1]"]
    CLAMP --> COMMANDS["Commandes ECS<br/>m_rotSpeedCmd · m_accCmd"]
    COMMANDS --> PHYSICS["FlightModelSystem<br/>accélérations physiques"]

    COMPACT --> OWN["Observation compacte<br/>du Bleu évalué<br/>124, complétée à 156"]
    COMPACT -->|"P observations compactes"| POOL["Pooling des Bleus vivants<br/>moyenne 156 + maximum 156"]
    ECS --> FRACTIONS["Fraction vivante + P initial<br/>2 valeurs"]

    OWN --> CRITIC_INPUT["Entrée critic centralisée<br/>470 float"]
    POOL --> CRITIC_INPUT
    FRACTIONS --> CRITIC_INPUT

    subgraph TRAIN["Critic et apprentissage · entraînement uniquement"]
        CRITIC["Critic de network.json<br/>MLP de valeur centralisé<br/>470 → 256 ReLU → 256 ReLU → 1 linéaire"]
        VALUE["V(équipe, blue_i)<br/>1 valeur par trajectoire"]
        ROLLOUT["Rollout<br/>actions · log-probabilités · valeurs<br/>reward total · terminal/troncature"]
        PPO["ppokit_graph_network<br/>PPO / MAPPO · GAE"]
    end

    CRITIC_INPUT --> CRITIC --> VALUE --> ROLLOUT
    SELECT -->|"action + log-probabilité"| ROLLOUT
    REWARDS["Rewards Blue<br/>15 canaux → agrégation pondérée"] --> ROLLOUT
    ROLLOUT --> PPO
    PPO -. "mise à jour des poids" .-> ACTOR
    PPO -. "mise à jour des poids" .-> CRITIC

    classDef input fill:#eaf3ff,stroke:#31679a,color:#102a43;
    classDef network fill:#fff2cc,stroke:#9a6b00,color:#3d2b00;
    classDef output fill:#e8f7ee,stroke:#2f7d4a,color:#173d25;
    classDef training fill:#f3eaff,stroke:#7550a5,color:#302040;
    class BUILD,DIRECT,REDS,TEAM,OWN,POOL,FRACTIONS,REWARDS input;
    class RED_ATT,TEAM_ATT,ACTOR,CRITIC network;
    class POLICY,SELECT,CLAMP,COMMANDS,PHYSICS,VALUE output;
    class ROLLOUT,PPO training;
```

- **Acteur** : le même pour tous les Bleus. Il reçoit 124 valeurs et rend 2 commandes. Il ne voit que ce que voit son Bleu.
- **Critic** : il estime la valeur de la situation pour un Bleu donné, avec un résumé de toute l'équipe. Il reçoit 470 valeurs.
- La taille des réseaux ne dépend ni de P ni de N : les mêmes poids servent à toutes les tailles d'équipe. Cela ne prouve pas que
  l'agent sache jouer à toutes les tailles : il faut l'évaluer sur chacune.

### Ce que voit chaque Bleu : 295 valeurs

La disposition est fixée par
[`generalized_observation.hpp`](../Examples/BlueDefense/RL/Observation/generalized_observation.hpp), et remplie par
[`generalized_runtime_state.hpp`](../Examples/BlueDefense/RL/Agent/generalized_runtime_state.hpp).

| Indices | Taille | Contenu |
|---:|---:|---|
| 0–6 | 7 | son état : position nord et est, vitesse, cosinus et sinus du cap, vitesse de rotation, vivant ou non |
| 7–67 | 61 | rayons de distance, sur 360 degrés, dans `[0, 1]` |
| 68–69 | 2 | son rôle (`-1` leader, `+1` équipier) et sa place dans la formation |
| 70–199 | 130 | 10 Rouges × 13 valeurs |
| 200–271 | 72 | 8 autres Bleus × 9 valeurs |
| 272–280 | 9 | l'objectif défendu |
| 281–290 | 10 | la position à rejoindre pour la patrouille ou la formation |
| 291–292 | 2 | deux constantes, `1` et `0` |
| 293–294 | 2 | les effectifs : `(P - 1) / 8` et `N / 10` |

Les positions sont divisées par les dimensions du monde, et les vitesses par la vitesse maximale. Une valeur non finie est refusée.

Une piste rouge contient, dans l'ordre : position relative (2), vitesse relative (2), distance, cosinus et sinus du gisement,
vitesse, type, position absolue (2), présence dans le monde, masque. Une piste de Bleu, ou de l'objectif, contient : position
relative (2), vitesse relative (2), distance, cosinus et sinus du gisement, type, masque. Le masque vaut 1 si la piste existe. Une
piste absente, détruite ou pas encore arrivée ne contient que des zéros.

La position à rejoindre contient : position relative (2), vitesse relative (2), distance, cosinus et sinus du gisement, validité,
rôle, menace sur l'objectif. Les huit premières valeurs sont nulles quand il n'y a pas de position à rejoindre.

Les rayons détectent les limites du monde, les zones interdites hostiles et un cercle de sécurité autour des autres Bleus. Ce cercle
ne détruit rien : seule une vraie collision détruit.

### Ce que reçoivent l'acteur et le critic

L'acteur résume d'abord les listes. Un petit encodeur (`tanh`) transforme chaque piste, puis le réseau en garde une moyenne pondérée
par l'attention, une moyenne et un maximum. L'ordre des pistes ne compte donc pas, et les pistes masquées non plus.

| Bloc | Indices | Contenu |
|---|---:|---|
| état propre, rayons | 0–67 | copiés |
| Rouges | 68–91 | 3 résumés de 8 valeurs |
| effectifs | 92–93 | copiés |
| Bleus et objectif | 94–111 | 3 résumés de 6 valeurs |
| position à rejoindre | 112–120 | 9 des 10 valeurs |
| rôle, constante | 121–123 | copiés |

Ces 124 valeurs entrent dans deux couches de 128 neurones ReLU.

Le critic reçoit trois fois ce résumé, complété par des zéros jusqu'à 156 valeurs : celui du Bleu évalué, la moyenne et le maximum
des Bleus vivants. Deux valeurs s'y ajoutent : la part de Bleus vivants et la part de Bleus au départ, sur 9. Il a deux couches de
256 neurones ReLU.

### Ce que l'agent commande

| Index | Commande | Effet |
|---:|---|---|
| 0 | virage | multiplié par `MaxRotAcceleration` de l'avion |
| 1 | accélération | multipliée par `MaxAcceleration` de l'avion |

En entraînement, l'action est tirée au hasard autour de la moyenne. En `play` et en `eval`, c'est la moyenne. Dans tous les cas, elle
est ramenée dans `[-1, 1]` avant d'agir sur l'avion ([`flightmodelsystem.cpp`](../Examples/Shared/World2D/src/flightmodelsystem.cpp)).

## Les 15 récompenses

L'ordre des canaux est un contrat : le code, le Studio, les journaux et les tests l'utilisent. Il est fixé dans
[`generalized_cooperative_reward.hpp`](../Examples/BlueDefense/RL/Rewards/generalized_cooperative_reward.hpp), et les signaux denses
sont calculés dans [`generalized_reward_shaping.hpp`](../Examples/BlueDefense/RL/Rewards/generalized_reward_shaping.hpp).

| Index | Canal | Pour qui | Valeur avant le poids |
|---:|---|---|---|
| 0 | Patrol tracking | leader vivant | avance et qualité du suivi de l'hippodrome, seulement quand aucun Rouge n'est présent |
| 1 | Formation keeping | équipier vivant | se rapproche de sa place, ou suit sa position de patrouille |
| 2 | Pursuit progress | toute l'équipe | les Bleus se rapprochent des Rouges ; le mouvement des Rouges ne compte pas |
| 3 | Control effort | chaque Bleu | coût des deux commandes |
| 4 | Blue survival | toute l'équipe | `-pertes / P` |
| 5 | Red neutralization | toute l'équipe | pour chaque Rouge détruit : `(1 + son danger pour l'objectif) / N` |
| 6 | Threat containment | toute l'équipe | baisse du danger moyen pour l'objectif |
| 7 | Objective survival | toute l'équipe | `-1` quand l'objectif est détruit |
| 8 | Mission outcome | toute l'équipe | `-1` échec, `+1` succès ; sans Rouge, le succès ne revient qu'au leader |
| 9 | Timeout | toute l'équipe | `-1` si le temps est écoulé sans succès |
| 10 | Blue separation | chaque Bleu | pénalité quand deux Bleus sont trop proches |
| 11 | Restricted zone clearance | chaque Bleu | pénalité près d'une zone hostile |
| 12 | Boundary clearance | chaque Bleu | pénalité près des limites, plus forte dehors |
| 13 | Low speed risk | chaque Bleu | pénalité à basse vitesse |
| 14 | Own loss | chaque Bleu | `-1` pour le Bleu perdu à ce pas |

La récompense d'un Bleu est la somme des canaux multipliés par leurs poids, ramenée entre `-clamp` et `+clamp`. Les canaux publiés
dans les journaux et dans la vue sont déjà multipliés par leur poids.

### Les poids

Ils viennent de la section `rewards` de [`patrol.json`](../Examples/BlueDefense/projects/BluePatrol/config/patrol.json). Un poids doit
être fini et positif ou nul. **Une même clé peut régler plusieurs canaux.**

| Clé de `rewards` | Canaux réglés | Valeur |
|---|---|---:|
| `weights["Patrol tracking"]` | Patrol tracking | 1 |
| `weights["Formation safety"]` | Formation keeping | 4 |
| `weights["Interception"]` | Pursuit progress, Red neutralization | 2 |
| `weights["Control effort"]` | Control effort | 1 |
| `weights["Zone protection"]` | Threat containment, Objective survival | 2 |
| `weights["Mission outcome"]` | Mission outcome, Blue survival | 1.5 |
| `weights["Timeout"]` | Timeout | 1.5 |
| `generalized.lowSpeedRiskWeight` | Low speed risk | 5 |
| `generalized.ownLossWeight` | Own loss | 24 |

Les poids de Blue separation (1), Restricted zone clearance (1) et Boundary clearance (0,01) sont fixés dans le code.

`stepRewardScale` règle la taille des signaux de patrouille sans Rouge. Pour ces deux canaux, un poids supérieur à 1 ne grossit pas
le signal ; un poids inférieur à 1 le réduit.

## La patrouille sans Rouge

Le leader rejoint d'abord l'hippodrome, puis fait un tour en passant par **26 points** : 3 par ligne droite et 10 par virage. Le
code est dans
[`generalized_patrol_waypoint_sequencer.hpp`](../Examples/BlueDefense/RL/Agent/generalized_patrol_waypoint_sequencer.hpp).

- **Rejoindre (RALLY)** : l'avion s'approche de la piste. À moins de 2 500 m (`rallyEnterDistanceMeters`), le tour commence au pas
  suivant, sauf si l'avion s'est éloigné à plus de 3 000 m (`rallyExitDistanceMeters`).
- **Suivre (FOLLOW)** : les 26 points sont calculés une fois et ne bougent plus. Un pas valide un point au plus.
- Un raccourci, un demi-tour, un saut impossible ou un point manqué annule le tour : l'avion revient à l'étape RALLY et tout est à
  refaire.
- Le tour réussit quand les 26 points sont passés dans l'ordre **et** que le leader a respecté l'écart, le cap et la vitesse sur au
  moins 92 % de la distance (`minimumQualifiedFraction`). Les erreurs des équipiers ne comptent pas : ils ont leurs propres
  récompenses.

Les équipiers visent leur place dans la formation en V, calculée à partir du leader. Avant chaque épisode, le code vérifie que toute
la formation tient sur le circuit ; sinon il tire une autre piste.

Dès qu'un Rouge est prévu dans l'épisode, même s'il arrive plus tard, il n'y a pas de points de passage. Personne n'attribue de cible
aux Bleus : le réseau décide.

## La fin d'un épisode

| Fin | Condition |
|---|---|
| succès | tous les Rouges sont détruits, aucun n'est encore attendu, l'objectif et un Bleu sont en vie ; sans Rouge : le tour est réussi |
| échec | l'objectif est détruit, tous les Bleus sont perdus, ou un Bleu sort du rectangle d'échec ; sans Rouge : le leader est perdu |
| temps écoulé | 4 096 pas ; sans Rouge, 480 s (`maxEpisodeSeconds`), soit 2 400 pas |

Le temps écoulé n'est ni un succès ni un échec : l'entraînement estime la suite de l'épisode au lieu de la compter comme nulle. La
règle est dans [`generalized_episode_outcome.hpp`](../Examples/BlueDefense/RL/Agent/generalized_episode_outcome.hpp).

Le leader est tiré au sort au départ : `blue_1` n'est pas toujours le leader. En combat, s'il est détruit, le premier Bleu survivant
prend sa place.

## L'apprentissage et l'évaluation

- [`training.json`](../Examples/BlueDefense/projects/BluePatrol/training.json) : 2 048 pas d'équipe par mise à jour, 4 époques, paquets
  de 1 024, gamma 0,99, lambda 0,95, pas d'apprentissage 0,0003, entropie 0,01.
- [`eval/validation.json`](../Examples/BlueDefense/projects/BluePatrol/eval/validation.json) : toutes les 10 mises à jour, 8 parties sur
  des graines fixes. Le BEST est la politique qui a la meilleure moyenne de `score`.
- `score` va de 0 à 100 : objectif en vie 25, mission réussie 20, Bleus survivants 15, Rouges détruits 15, patrouille du leader 15,
  formation 10.
- [`curriculum.json`](../Examples/BlueDefense/projects/BluePatrol/curriculum.json) : 14 étapes, de `1v0` (un Bleu, aucun Rouge) à
  `4v4`, sans zones interdites. Une étape est franchie quand 75 % des missions de `validation` réussissent.

Les règles du LATEST, du BEST et de la reprise sont dans [Les modèles](models-and-projects.md). Les entraînements sur GitHub sont dans
[Entraîner BluePatrol sur GitHub](remote-mappo-training.md) (en anglais).

## Où changer quoi

Les réglages se changent dans la copie de [`install/release`](../README.md#le-dossier-installrelease). Le C++ et `task.json`
se changent dans le dépôt : recompiler, puis réinstaller.

| Je veux changer… | Fichiers | Réentraîner ? |
|---|---|---|
| le nombre de Bleus et de Rouges, les départs, les zones | [`config/scenario.json`](../Examples/BlueDefense/projects/BluePatrol/config/scenario.json) ; lecture : [`spawn_config.cpp`](../Examples/BlueDefense/Simulation/spawn_config.cpp) | conseillé |
| l'hippodrome, la formation, les poids | [`config/patrol.json`](../Examples/BlueDefense/projects/BluePatrol/config/patrol.json) ; lecture : [`patrol_config.hpp`](../Examples/BlueDefense/RL/Agent/patrol_config.hpp) | conseillé : le but change |
| l'avion des Bleus | [`defender_car.json`](../Examples/Shared/settings/Platforms/Mobile/defender_car.json) | conseillé |
| une observation | `generalized_observation.hpp`, `generalized_runtime_state.hpp`, `task.json` et `network.json` | oui, de zéro |
| une commande | [`patrol_core.hpp`](../Examples/BlueDefense/Simulation/patrol_core.hpp), [`generalized_patrol_team_agent.cpp`](../Examples/BlueDefense/RL/Agent/generalized_patrol_team_agent.cpp), `task.json` et `network.json` | oui, de zéro |
| la taille d'un réseau | `network.json` | oui, de zéro |
| le calcul d'une récompense | `generalized_reward_shaping.hpp`, `generalized_cooperative_reward.hpp` | conseillé : le but change |
| la fin d'un épisode | `generalized_episode_outcome.hpp` | conseillé : le but change |
| le score d'évaluation | [`generalized_evaluation_metrics.hpp`](../Examples/BlueDefense/RL/Evaluation/generalized_evaluation_metrics.hpp) | non, mais réévaluer le BEST |

Quelques règles :

- Changer le sens d'une observation sans changer sa taille est un piège : les anciens poids se chargent, mais ne veulent plus rien
  dire. Repartir de zéro.
- Pour ajouter ou retirer un canal de récompense, changer ensemble l'énumération, les poids, `task.json`, la vue, les tests et cette
  page.
- La limite de 9 Bleus et 10 Rouges est dans [`team_capacity.hpp`](../Examples/BlueDefense/Simulation/team_capacity.hpp).
- Après un changement, comparer sur plusieurs graines : un test réussi dit que le code est juste, pas que l'agent a appris.

## Tester

Après avoir compilé avec les tests (voir le [README](../README.md#tests)) :

```sh
ctest --test-dir build/release -C Release -R "BlueDefense|BluePatrol" --output-on-failure
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
