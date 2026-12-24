# Séquenceur de patrouille Blue — dix waypoints

Date : 2026-11-02
Périmètre : `GeneralizedPatrolMappoAgent`, scénarios N=0 uniquement.

## Décisions et contraintes

Le guidage V9 recalculait continuellement une cible anticipée depuis la
projection du leader. Près de la piste, cette cible pouvait rester presque
immobile pendant que l'avion orbitait localement. V10 conserve la projection
comme **mesure de piste**, mais fige une suite de dix cibles pour imposer une
progression observable sur le tour.

Trois conséquences sont explicites :

1. Les formules, poids, normalisations, noms et ordre des rewards restent
   inchangés. Leurs valeurs peuvent néanmoins évoluer parce que la politique
   reçoit une référence de guidage plus stable.
2. La taille de l'observation ne change pas, mais la sémantique temporelle de
   ses colonnes de patrouille change. Les poids V9 du run 22 sont incompatibles
   avec V10 ; aucun chargement ou warm start silencieux n'est autorisé.
3. La transition RALLY → FOLLOW est stable tant que la progression physique
   reste valide. Un saut impossible ou une inversion significative annule le
   tour courant et revient en RALLY pour préparer une nouvelle séquence. Aucun
   waypoint de l'ancien tour n'est crédité à la nouvelle tentative.

RLMission, la physique, les comportements Rouges, les capacités P=1..9 et
N=0..10 et les fonctions de reward ne sont pas modifiés.

## Machine d'état

`GeneralizedPatrolWaypointSequencer` est un objet à capacité fixe, sans
allocation dans la boucle temps réel. Il appartient au contrôleur de l'équipe,
donc au seul leader logique.

- **RALLY** : la cible d'observation reste la prévision historique calculée
  depuis la projection. Le couloir est acquis sous
  `rallyEnterDistanceMeters`, puis confirmé à l'observation suivante si la
  distance reste sous `rallyExitDistanceMeters`. La bande entre les seuils
  conserve l'acquisition ; sortir au-delà du seuil extérieur l'annule avant
  confirmation. Ce délai d'un seul pas donne un effet réel aux deux seuils.
- **FOLLOW** : depuis l'abscisse projetée à l'acquisition, dix poses sont
  calculées par `EvaluatePatrolCurve()` aux distances `L/10 ... 10L/10`.
  Positions, caps tangents, vitesses et distances requises sont stockés dans
  un `std::array<..., 10>` et ne changent plus pendant le tour.

`ChooseAction` construit les références depuis le waypoint actif et les garde
fixes pour tout le pas physique. `SetNewState` observe le segment résolu et
avance au plus une fois. Le leader porte la validation ; les équipiers ne font
que recevoir leurs poses wedge dérivées de la pose active du leader.

La présence de tout Rouge configuré, y compris une activation retardée,
conserve le chemin de guidage et la durée d'épisode historiques.

## Validation physique d'un waypoint

Une validation exige simultanément :

- une progression projetée dans le sens configuré, bornée par la vitesse
  maximale et `dt` ;
- le franchissement dirigé du plan tangent et la proximité du segment de pas ;
- la distance cumulée requise, ce qui interdit de couper entre les deux
  branches proches de l'hippodrome ;
- une qualification de distance, cap et vitesse du **leader seul** sur
  au moins 95 % du tour, indépendamment du passage des waypoints.
  Les équipiers conservent leurs propres rewards de wedge et de séparation.

Le rayon de passage est borné par un quart de l'espacement entre waypoints et
s'adapte à la tolérance de position ainsi qu'à la distance parcourue en deux
pas. Un saut impossible, un retour significatif ou un passage manqué invalide le
tour et déclenche une nouvelle acquisition RALLY. WPT10 exige presque une
longueur de circuit complète et ne produit `patrolCompleted` que lorsque
le validateur physique du **leader** confirme le même tour. Tourner autour
d'un ancien waypoint ne peut donc ni
accumuler dix validations ni produire le succès terminal.

## Reward, timeout et terminaison

La projection instantanée reste dans `PatrolTarget::pose`; le waypoint figé est
dans `guidancePose`. `GeneralizedPatrolConvergenceShaping()` et les autres
fonctions de reward ne sont pas modifiés. Le succès WPT10 réutilise le canal
terminal `Mission outcome` existant,
attribué au leader pour un scénario N=0. Les équipiers conservent
`Formation keeping`, `Blue separation` et `Own loss` inchangés.
La disparition d'un équipier ne supprime pas le succès du leader survivant ;
la disparition du leader reste un échec sans Rouge.

Pour N=0, `rewards.noThreatPatrol.maxEpisodeSeconds` vaut 480 par défaut. La
limite est convertie avec `ceil(seconds / dt)` puis bornée par la limite
globale existante : 480 s donnent 2400 pas à `dt=0.2`. Son expiration pose
`truncated=true`, `terminated=false` en l'absence d'une autre cause et ne
déclenche aucun succès. Les scénarios N>0 ne consultent pas cette limite.

Le résolveur interne `generalized_episode_detail::EvaluateOutcome()` est partagé
par le contrôleur ECS et les tests déterministes. Il applique les mêmes priorités
succès/échec/timeout à la récompense, aux flags PPO/GAE et à la classification
diagnostique. La victoire combat reste un succès, y compris si le dernier Rouge
est neutralisé au même pas qu'une sortie de limite avec objectif et Bleu survivants.

## Observation et checkpoints

- observation : version 10 ;
- acteur : artefact PPOKit `policy.ppokit` (contrat de politique 10) ;
- état complet : artefact PPOKit `training.ppokit`.

Les anciens fichiers `blue_patrol_generalized_v10.txt` (`BLUE_TEAM_MAPPO_V10`)
et `blue_patrol_generalized_training_v7.txt` (`BLUE_TEAM_TRAINING_V7`) restent
lisibles par contenu, avec les mêmes contrôles de contrat.

Le changement de version est volontaire malgré des dimensions identiques. Le
premier entraînement V10 doit repartir de zéro. Une reprise ultérieure exige
un état complet V7 portant explicitement l'observation 10 et la même empreinte
de curriculum.

## Diagnostic et rendu

`MAPPO_PATROL_EPISODE` publie le mode, l'index actif, le nombre validé, la
distance au waypoint, l'écart latéral réel, l'erreur de cap, la vitesse,
l'abscisse parcourue et la cause `success`, `timeout` ou `failure`. Le rapport
HTML agrège ces champs sans ajouter de travail significatif par pas.

`MAPPO_PATROL_PROGRESS` complète le bilan par des événements `follow_entered`,
`waypoint_advanced`, `sequence_completed` et `sequence_invalidated`. Chaque ligne
porte l'identifiant local d'épisode, la phase, P/N, le pas, le waypoint actif,
le nombre validé, la durée de RALLY et le pourcentage de tour qualifié
(`100 × qualified_m / circuit_m`, borné de 0 à 100). La première invalidation
est journalisée une seule fois. Le HTML affiche ces événements séparément par
épisode, sans joindre les trajectoires de plusieurs épisodes. Les statistiques
de distance latérale utilisent la valeur absolue ; le log garde le signe.

La scène de l'équipe (`GeneralizedTeamScene`) transporte séparément les
waypoints pour le rendu ; `blue_environment` les envoie dans la ligne
`waypoints` du monde, et le Visualiseur `blue_visualiser` dessine les marqueurs
`WP1` à `WP10` dans ppokit-viewer pendant leur suivi. L'actif est doré, les
futurs sont verts et les validés sont gris. Ce rendu est en lecture seule et
n'intervient ni dans la politique, ni dans la physique, ni dans les rewards.

## Validation attendue

Les tests déterministes couvrent la transition, l'équidistance curviligne, les
deux sens, le séquencement exact, un seul avancement par pas, le raccourci, une
orbite locale, P=1/2/3/4/9, le wedge, le chemin combat historique, le timeout
et les en-têtes de checkpoint. Debug, Release et CTest vérifient les contrats
logiciels ; seule une campagne d'évaluation V10 sur plusieurs graines
indépendantes peut établir la convergence apprise.

Les tests d'issue d'épisode relient les deux validateurs au canal existant
`Mission outcome` sur P=1/3/9 dans les deux sens. Ils vérifient l'absence de
bonus avant WPT10 ou sans tour qualifié, la troncature exacte au pas 2400,
la priorité d'un vrai terminal sur le timeout et le bootstrap GAE correspondant.
Les régressions numériques de guidage figé couvrent P=1/3 sur piste, à proximité,
hors piste et en récupération, ainsi que le changement de waypoint après physique.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
