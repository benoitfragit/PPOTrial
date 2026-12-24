# Cloudbreak : architecture RL (pilote et copilote)

Ce document décrit l'architecture depuis la refonte du 6 décembre 2026 (README, décisions 120
à 128). Il dit ce qui est implémenté, ce qui est testé et ce qui reste **non démontré**.

## Deux modèles, un moteur

| | Pilote | Copilote |
|---|---|---|
| Rôle | suivre une consigne de vol avec les gouvernes | dire où voler et quand tirer, en équipe |
| Algorithme | PPO mono-agent | MAPPO (critique centralisé de PPOKit) |
| Projet | `projects/CloudbreakPilot` | `projects/Cloudbreak` |
| DLL | `cloudbreak_pilot_environment` | `cloudbreak_environment` |
| Contrat | `cloudbreak-pilot@3` | `cloudbreak@9` |
| Fréquence | 10 Hz (pas de décision du jeu) | 2 Hz (`pilot_steps` = 5 pas du pilote) |
| γ (`training.json`) | 0,999 (λ 0,98) | 0,995009990005 = 0,999⁵ |
| Code | `FlightControl/` | `MissionControl/`, `Environment/`, `Rewards/`, `Observation/` |

Les deux projets ont leurs réseaux, leurs réglages et leurs checkpoints. Aucun gradient ne
passe de l'un à l'autre : pendant l'entraînement du copilote, le pilote est **figé** (le
pilote de référence, ou une politique chargée en inférence). PPOKit n'a pas changé : un seul
moteur, deux projets ordinaires.

## Pression sur l'objectif défendu

`team.pressure` occupe l'indice 40 des 373 entrées du copilote. L'acteur la reçoit dans
`own`, avant les requêtes d'attention. Le critique reçoit trois vecteurs de 185 valeurs
(individu, moyenne et maximum de l'équipe) et deux fractions, soit 557 valeurs.

Sans objectif propre en vie ou sans ennemi vivant, la pression vaut exactement zéro.
Sinon, elle donne le risque maximal que les ennemis vivants font courir à cet objectif
(`ObjectiveThreatRisk` dans `Game/threat.cpp`). Ce risque vaut 1 dans le rayon de menace.
Au-delà, il tient compte de la distance horizontale et du temps avant intrusion estimé
à partir de la vitesse de rapprochement. À 28 km de la base, un jet qui s'en rapproche
à 350 m/s atteint le périmètre de 14 km en 40 s. Son risque vaut alors 0,67.
La proximité entre avions continue de moduler la tenue de formation indépendamment de
`team.pressure`.

`ThreatContainment` récompense la baisse du **risque moyen** entre deux états où l'objectif
est en vie. Sans objectif propre, cette récompense, `ObjectiveSurvival` et le supplément
de menace de `RedNeutralization` valent zéro. Le crédit de base des éliminations reste
acquis. La destruction de l'objectif conserve sa pénalité au pas de la perte.

## L'interface : `FlightGoal`

```
struct FlightGoal { double heading; double climbAngle; double airspeed; };   // Game/state.hpp
```

- Le copilote sort trois actions gaussiennes dans [−1, 1] (`MissionControl::GoalOfAction`) :
  cap = cap actuel + a0 × `heading_offset_deg` (60°) ; pente = a1 × pente maximale de
  l'avion (piqué maximal si a1 < 0) ; vitesse linéaire sur `airspeed_mps` [140, 280].
  `ActionOfGoal` est l'inverse exact (testé), utilisé par les audits et le self-play.
- Le pilote reçoit la consigne dans son observation (erreur de cap en sin/cos, erreur de pente,
  erreur de vitesse) et sort tangage, roulis, lacet, puissance.
- Pilote de référence : `FlyTowards` (`FlightControl/flight_laws`), les lois des Rouges
  scriptés. **Amendement 1** : le copilote s'est d'abord entraîné sur ce pilote. Depuis la
  décision 144 du README, le pilote appris, versionné dans `projects/CloudbreakPilot/checkpoints`,
  vole par défaut (`config/mission_control.json`) : un copilote appris sur la référence ne
  vole pas avec lui (0 sur 26), copilote et pilote s'apprennent ensemble. Depuis la décision
  171 (contrat `cloudbreak-pilot@3`, sans position sur le sol), le pilote `@2` est retiré ;
  le pilote `@3`, entraîné de zéro, vole par défaut depuis la décision 172.
  `CloudbreakMissionControlTests` vérifie que le jeu vole le pilote versionné s'il y en a un,
  la référence sinon.

```
"pilot": { "kind": "reference" }
"pilot": { "kind": "neural", "project": "../CloudbreakPilot", "policy": "checkpoints/latest/policy.ppokit" }
```

Le SHA-256 de la politique du pilote (ou `reference`) est écrit dans l'état d'environnement
de chaque checkpoint et dans le rapport CI : un copilote dit avec quel pilote il a appris.
**Il est verrouillé** : reprendre, évaluer ou jouer un checkpoint avec un autre pilote est
refusé (`RequireTrainedPilot`), sauf choix explicite `"replaces": "<pilote d'origine>"` dans
l'objet `pilot` (par exemple `"replaces": "reference"` pour faire voler par le pilote neuronal
un copilote appris sur la référence).
Le pilote neuronal ne vole que le type d'avion de son projet ; les autres gardent `FlyTowards`.

## Repères (décision 171)

| Grandeur | Repère | Source (`AircraftState`) |
|---|---|---|
| Place des avions, missiles, projectiles, hippodromes, zones, objectifs | plan tangent à l'origine de la mission (45° N, 2° E), nord-est-haut, en mètres | `position` |
| Altitude (règles du plancher et du plafond, trims, départs, récompense de bande, observations) | au-dessus du niveau de la mer, comme l'atmosphère de JSBSim | `altitude` |
| Attitude (roulis, assiette, cap) | horizon local de l'avion (JSBSim, `attitude/phi,theta,psi`) | `attitude` |
| Vitesse pour la pente, la vitesse verticale, le cap de route | horizon local (JSBSim `GetVel`, nord-est-bas converti en nord-est-haut) | `localVelocity` |
| Vitesse pour la géométrie entre objets (relatives, tirs, missiles) | plan de mission | `velocity` = axes locaux × `localVelocity` |
| Nez de l'avion dans le plan de mission (cônes de tir, lancers, visée) | attitude locale tournée par les axes locaux | `WorldNose(state)` |
| Corps | avant-droite-haut | `Rotation(attitude)` |

Un départ (`StartCondition`) donne le nord et l'est dans le plan de mission et l'altitude :
`Aircraft3D` cherche le point où les deux se rencontrent (au micromètre). Une cible du plan
de mission (place dans le coin de la patrouille, hippodrome) est rejointe en comparant les hauteurs dans ce
plan (`ClimbTowardsPoint`) ; une altitude (croisière, frappe, plancher, plafond) l'est avec
`altitude`. Le pilote ne lit que des grandeurs locales. Écart des deux repères à une distance
d du centre : d/R pour la verticale (0,31° à 35 km, 0,63° à 70 km, 0,95° à 106 km), jusqu'à
d·tan(45°)/R pour le cap (vers l'est ; rien vers le nord ou le sud) et d²/2R pour la hauteur
(96 m, 385 m, 880 m).

## Reprise d'un entraînement

Une reprise ordinaire continue le `LATEST` avec `--resume` : elle conserve exactement le
réseau, l'optimiseur et l'état du curriculum, et exige donc le même plan. Si le curriculum a
changé, `START_STAGE` utilise `ppokit-run transfer` sur le `BEST` : le réseau et l'optimiseur
du meilleur copilote connu sont importés, puis un nouvel état du curriculum courant est créé
au stade demandé. L'ancien état de plan n'est jamais copié dans ce cas.

## Un macro-pas du copilote (`MissionControl::FlyMacroStep`)

Pour k = `pilot_steps` sous-pas : le pilote bleu donne les gouvernes de la consigne tenue ; les
Rouges scriptés décident à chaque sous-pas ; un Rouge en self-play (politique figée du
copilote) choisit ses consignes au sous-pas 0 et le pilote les vole à chaque sous-pas ; la
détente reste tenue. Chaque canal somme ses sous-pas avec
γs = 0,999 (`rewards.json`) : r = Σ γs^i r_i. Comme γ du projet = γs^k, les potentiels
télescopent exactement sur le macro-pas (testé, `RewardsTests`). Cet accord est vérifié au
chargement de l'environnement (`RequireLearnerDiscount`) : un `training.json` dont le γ n'est
pas γs^k (copilote) ou celui de `config/pilot.json` (pilote) est refusé, les valeurs nommées.

Dans les stades `1v1` et `2v1`, `missile_assist` laisse le copilote apprendre d'abord la
poursuite : le moteur lance automatiquement quand la cible respecte la distance et le cône de
tir de référence. Dans `1v1-free` et les stades suivants, l'assistance disparaît et l'action
`missile` du copilote décide du tir. L'accroche reste disponible dans tout le cône du chercheur.
Les darts bleus et rouges emploient un fusible de proximité de 30 m ; une cible dont le rayon
physique est supérieur conserve son propre rayon de collision.

## Récompenses

**Pilote** (4 canaux, la recette de FlightControl3D, décision 136) : `Direction`, `Climb` et
`Speed` paient chaque seconde tolérance / (tolérance + |erreur|) sur le cap, la pente et la
vitesse (tolérances 5°, 2°, 17,5 m/s ; poids 0,05 chacun) : 1 sur la consigne, la moitié à la
tolérance, et encore une pente loin d'elle. `Loss` (poids 1) retire 1 à la perte de l'avion.
Les poids tiennent le retour d'un épisode à quelques unités, l'échelle de FlightControl3D : PPOKit
ne normalise pas la valeur, et avec des poids de 2 (retours vers 250) le critique n'apprenait
rien (variance expliquée 0).
Aucun potentiel, aucun coût d'enveloppe ni d'effort : un avion perdu renonce à ce qu'il aurait
encore gagné. Hyperparamètres, réseau (2 × 128 tanh) et exploration sont ceux de
FlightControl3D ; la gouverne de direction en vol est bornée à 0,4 (`rudder_authority`),
comme son `airborneRudderAuthority`. La mesure d'une
consigne commence après le temps qu'il faut pour l'atteindre (taux de virage 1,5°/s,
accélération 2,1 m/s², 25 s de stabilisation, le temps de réponse du jet en virage) : rien n'est exigé d'infaisable.

**Copilote** (18 canaux, 23 au départ) : `FlightEnvelope` et `ControlEffort` sortent, ils
appartiennent au pilote ; `ShotCost`, `NearMiss` et `FriendlyFire` sortent avec le canon, le
missile étant la seule arme (décision 145 du README). Le potentiel `Engagement`
vaut au plus 0 : la fin d'un épisode réussi ne coûte rien et la mise en forme reste
invariante (Σ γ^t F = γ^T Φ_T − Φ_0). `LapCompleted` ne paie pas en mission de vol libre.
`PatrolTracking` n'est pas un potentiel : c'est le progrès signé de BlueDefense (décision 152),
payé chaque seconde au leader en patrouille, les mètres dont il s'est rapproché de son point de
guidage (`TrackGuidancePoint` : l'hippodrome `patrol.lookahead_m` plus loin sur le tour que sa
projection d'avant le pas, 4,7 km), sur la foulée d'un pas au sommet de la bande de vitesse,
entre −1 et 1 (poids 0,5). Ce progrès n'est payé que dans le couloir qui valide le tour (décision 157) :
il est pondéré par 1 − distance à l'hippodrome / demi-largeur du couloir, et le reste paie
les mètres regagnés sur l'hippodrome ; tourner hors du couloir ne rapporte rien. `FormationKeeping` garde le terme de direction pour un ailier : chaque seconde, la
moitié pour voler vers sa place anticipée (`AnticipatedWedgePlace` : où sera sa place quand le
leader aura volé `lookahead_m` sur l'arc de son virage), la moitié pour être proche de sa place
(`formation_scale_m` / (échelle + distance)), poids 0,1 ; en combat, multiplié par le poids de
coopération de BlueDefense (décision 179). Le point payé est celui que le copilote observe
(`guidance_*`, `PatrolGuidancePoint`), avec la vitesse de sa place (`place_velocity_*`). Un
potentiel seul ne donnait aucun objectif par seconde.

**La limite de temps termine l'épisode (décision 142).** Le copilote observe l'horloge et
`Timeout` est payé à la limite : c'est une fin de mission comme une défaite, sans rien après.
L'environnement la rapporte comme une terminaison (`StepEnd::Terminated`), pas comme une
troncature : PPO ne prolonge pas la valeur au-delà. Rapportée comme une troncature, la valeur
d'un état que le critique n'apprend jamais (plus de temps) s'enchaînait à la pénalité d'une
mise à jour à l'autre, sans borne, et l'entraînement s'effondrait.

**CB02, tours non farmables** : sortir du couloir ou ne plus avancer perd le tour en cours ;
les portes déjà payées sont reprises (`gatesForfeited`, `LapCompleted` = (validées − perdues)
/ portes). Tourner en rond sur une porte rapporte 0 (testé).

## Qualification avant entraînement (CB04)

Les deux outils jouent les **graines de validation** du projet avec le **γ de son
`training.json`** et ses **poids** ; ils donnent les retours actualisés canal par canal.

`cloudbreak_pilot_audit --project projects/CloudbreakPilot --stage S [--suite confirmation]`
(26 épisodes de `validation`, ou les 100 de `confirmation`) : la
référence `FlyTowards` est première en retour à chaque stage devant neutre, molle, bang-bang
et saccadée, et ne perd aucun avion. Il joue les épisodes de la suite comme `ppokit-run` les
numérote (`EvaluationSeed` : graine × 0x9e3779b9 + numéro de l'épisode dans la campagne),
donc les mêmes scénarios que l'évaluation PPO, et donne le nombre de consignes et le temps
mesuré (après stabilisation) par épisode. Un épisode réussit si l'avion n'est pas perdu et si le
suivi atteint `tracking_required` ; un stage est promu quand la suite `validation` passe
**toutes ses gates** (`flight_held.rate >= 0.96` et `success.rate >= 0.92`), jamais sur le
suivi seul.

| Stage | `tracking_required` | Succès de la référence (validation, 26) | Confirmation (100) | Suivi tenu par 92 % de ses épisodes | Temps mesuré moyen / le plus court | Le plus loin du centre (validation / confirmation) |
|---|---:|---:|---:|---:|---:|---:|
| level | 0,9 | 100 % | 100 % | 1,00 | 15 / 15 s | 13 / 13 km |
| speed | 0,9 | 100 % | 100 % | 1,00 | 24 / 11 s | 61 / 62 km |
| climb | 0,85 | 100 % | 100 % | 1,00 | 12 / 10 s | 20 / 20 km |
| heading-45 | 0,6 | 100 % | 100 % | 0,94 | 73 / 50 s | 50 / 50 km |
| heading | 0,6 | 100 % | 100 % | 0,97 | 94 / 54 s | 69 / 69 km |
| heading-340 | 0,6 | 100 % | 100 % | 0,94 | 66 / 48 s | 61 / 61 km |
| heading-350 | 0,6 | 100 % | 100 % | 0,90 | 63 / 46 s | 62 / 63 km |
| heading-360 | 0,6 | 100 % | 100 % | 0,86 | 60 / 46 s | 64 / 64 km |
| heading-380 | 0,6 | 100 % | 100 % | 0,81 | 57 / 46 s | 67 / 68 km |
| heading-400 | 0,6 | 100 % | 100 % | 0,90 | 55 / 46 s | 70 / 71 km |
| heading-420 | 0,6 | 100 % | 100 % | 1,00 | 54 / 46 s | 73 / 74 km |
| heading-fast | 0,6 | 100 % | 100 % | 0,73 | 105 / 90 s | 104 / 108 km |
| combined | 0,45 | 92,3 % | 97 % | 0,64 | 26 / 0 s | 119 / 121 km |
| waypoints | 0 | 100 % | 100 % | 0 | — | 57 / 58 km |
| varied | 0 | 100 % | 100 % | 0 | — | 47 / 48 km |
| cadence | 0 | 100 % | 100 % | 0 | — | 40 / 37 km |

Aucun avion perdu, ni sur les 26 ni sur les 100 épisodes. Un épisode sans temps mesuré ne
compte jamais comme réussi (suivi 0) : une consigne de sécurité (hauteur) recommence la
stabilisation, et un épisode qu'elle tient jusqu'à sa fin ne mesure rien (test
`MeasuredPeriods`). La colonne de confirmation joue les 100 graines de la suite
`confirmation` (960001…), celles de la règle de rétention.

**Vol libre (décision 171).** Le cours du pilote joue la mission `fly` du jeu avec
`"walls": false` : pas de mur latéral, pas de perte au bord, pas de consigne qui ramène
vers le centre ; le plancher, le plafond, les pertes physiques et les valeurs non finies
restent. Chaque épisode part du centre (`camp_start` de taille nulle), à l'altitude et au
cap tirés par le jeu, puis vole où ses consignes le mènent (test `FliesFree`, au-delà de
70 km). Rien de la place sur le sol n'entre dans l'observation : tout ce que le pilote lit
(attitude, pente, vitesse verticale, altitude, marges au plancher et au plafond, consignes
de cap et de pente vers un point de `waypoints`) est lu dans l'horizon local de l'avion
(`AircraftState::localVelocity`, `altitude`, `localAxes`), si bien qu'un même vol observe
la même chose au centre et à 500 km (test `Observation`).

`waypoints`, `varied` et `cadence` n'exigent que la tenue du vol : la référence n'y tient
pas ses consignes dans 92 % des épisodes (elle est lente sur la vitesse en montée), donc
aucun seuil de suivi n'y est qualifié (**amendement 2**) ; le suivi y est mesuré et classe le
BEST. `cadence` (décision 131) donne des consignes toutes les 0,2 à 2 s sans attendre
qu'elles soient atteintes, comme un copilote à 5 Hz : la référence y garde 100 % des vols.
Le copilote ne demande que ce que le cours enseigne en pente : ±8° (`maximum_climb_rad` et
`maximum_dive_rad` du `jet`, 0,14). Limite connue : le cours va de 262 à 450 m/s et de ±45°
par consigne à `cadence`, le copilote peut demander de 245 à 450 m/s et ±60°. L'inclinaison
du pilote appris est bornée à celle de l'avion (`maximum_bank_rad`, 78°) par `PilotControls`,
dans le cours comme dans le jeu : au-delà, l'action de roulis ramène l'avion comme le
feraient les lois de vol.

Métriques d'épisode du pilote : `tracking`, part tenue par axe (`heading_held`, `climb_held`,
`airspeed_held`), `reach_s` (temps pour tenir une consigne), `safety_share` (part du temps
sous consigne de sécurité), cause de perte (`lost_floor`, `lost_ceiling`, `lost_wall`). Son
observation porte ses marges au plancher et au plafond, et rien de sa place sur le sol
(contrat `cloudbreak-pilot@3`, décision 171 du README) : le pilote est le même partout, et
c'est au copilote de rester loin des murs du jeu ; le cours n'en a pas.

Les deux tables sont écrites dans `projects/*/qualification.json` ; le test
`CloudbreakQualificationTests` échoue si un stage n'y figure pas, si un seuil dépasse le taux
de sa référence, ou si un stage qualifié suit un stage qui ne l'est pas.

`cloudbreak_reward_audit --project projects/Cloudbreak --stage S` (copilote sur le pilote de
`config/mission_control.json`, le pilote `@3` entraîné depuis la décision 172, consignes passées par
`ActionOfGoal`/`GoalOfAction`), seuil unique 0,75 (décision 149), Rouges différés et répartis
dès `1v1-free` (décision 150), 26 graines de validation, mesuré le 16 décembre :

| Stage | Référence | Succès | Qualifié à 0,75 |
|---|---|---:|---|
| 1v0, 2v0, 3v0, 4v0 | sentinelle (patrouille) | 100, 96, 100, 100 % | oui |
| 1v1, 2v1, 1v1-free, 2v1-free | as | 100 % | oui |
| 1v1-fighter, 2v1-fighter, 2v2-rookie | as | 88, 96, 92 % | oui |
| 2v2, 2v2-objective, 3v2 | as | 58, 54, 81 % | non |
| 3v3, 3v3-zones, 4v3, 4v4, 4v4-consolidation | as | 38, 38, 69, 50, 50 % | non |
| 5v0, 6v0, 4v0-confirmation | sentinelle | 100 % | non (après un stage non qualifié) |
| 5v4, 5v5, 5v5-consolidation, 6v5, 6v6, 6v6-consolidation | as | 81, 62, 62, 69, 62, 62 % | non |

Au-delà de `2v2-rookie`, **aucun contrôleur de référence n'atteint le seuil sur tous les
stades** : l'as scripté n'est pas un plafond, mais rien ne montre encore que ces stades se
franchissent. Avec la même référence de pilote avant la décision 171 (trim 330 m/s), l'as
faisait 54 % à `2v2`, 42 % à `3v3`, 38 % à `3v3-zones`, 42 % à `4v4` et 38 % à `6v6` : la
cohérence des repères ne retire rien. Volé par le pilote de référence (décision 171), l'as
faisait 85, 81 et 81 % à `1v1-fighter`, `2v1-fighter` et `2v2-rookie` : le pilote `@3`
entraîné (décision 172) fait mieux sur ces petits combats, et reste à 1 à 3 épisodes sur 26
de la référence ailleurs (`2v2-objective` 65 → 54 %, `6v6` 58 → 62 %).

`cloudbreak_start_audit --project projects/Cloudbreak --stage S` qualifie le générateur de
départs d'un stage : sur 10 000 Rouges au départ de leur épisode, gisement et cap relatifs au
Bleu le plus proche (8 secteurs), famille verticale, distance, côté de l'arène, Bleu du slot
ou autre, part des tirages refaits, instants d'arrivée ; `--flown N` vole N épisodes différés
et mesure les Rouges à leur arrivée.

**Amendement 3, les consignes suffisent-elles à viser ?** Pas pour l'as de référence contre
un chasseur : contre le `rookie`, il garde la cible à moins de 10° du nez ~40 % du temps
mais ne tire que ~5 balles par match (cône de 1,7°) ; un gain de visée ×3 (« sharp ») fait
moins bien. Une consigne de cap et de pente à 5 Hz, suivie par des lois du premier ordre, ne
pose pas le nez au degré près. Non démontré dans un sens ni dans l'autre pour un pilote
appris.

## Qualification de la chaîne (tests)

- GAE, bootstrap et masques : tests du moteur (`ppokit_core_tests`), inchangés ; γ du projet
  = γs^k (test) ; fin réussie à potentiel nul (test).
- Fin d'épisode : la limite de temps arrive à l'apprenant comme une terminaison, avec la
  pénalité `Timeout` sur ce pas et plus de temps dans l'observation
  (`CloudbreakEnvironmentTests`, à travers la DLL comme `ppokit-run` la pilote).
- Reprise : smoke `train --fresh` puis `--resume` pour chaque stage des deux projets
  (`Cloudbreak_stage_smoke_*`, `CloudbreakPilot_stage_smoke_*`).
- Inférence déterministe : même graine, même épisode (tests d'environnement) ; le copilote
  joué avec un pilote neuronal charge sa politique et enregistre son SHA-256 (vérifié à la
  main sur une politique de smoke).
- Évaluations : pendant l'entraînement, la suite `validation` et le BEST se jouent au stage
  en cours d'apprentissage, pas au stage de rappel actif (`RunDueCampaigns` de `ppokit-run`) ;
  l'évaluation finale d'un run CI se joue au stage atteint (`--curriculum-stage`).
- La consigne qu'observe le copilote est celle que vole le pilote : `TakeCommands` copie
  `command.goal` dans `unit.goal`, `GoalPilot::Fly` vole `command.goal`, sans correction.

## Rapport CI (CB05)

Un artefact par projet (`cloudbreak-training-<projet>`) : `resume_run_id` ne reprend qu'un run
du même projet, et le script refuse des checkpoints restaurés d'un autre. La liste des
fichiers du runtime mis en cache est écrite une fois (`tools/cloudbreak/runtime_paths.txt`).
La copie de travail nomme par leur chemin dans le dépôt le jeu du pilote et le projet d'un
pilote neuronal.

`tools/cloudbreak/train_segment.sh` (entrée `project` du workflow : `Cloudbreak` ou
`CloudbreakPilot`) écrit dans le résumé du job : SHA-256 de la politique, stage réellement
évalué, pilote (SHA-256 ou `reference`), nombre d'épisodes et graines, chaque gate avec sa
valeur, chaque agrégat (taux de défaite, de nul, `losses_*` : les causes d'échec), et chaque
canal de récompense de la dernière mise à jour (brut, pondéré, par épisode ; la suite de
validation ne donne que le retour total).

## Incompatibilités

- Contrat `cloudbreak@2` : les actions changent (consignes au lieu des gouvernes) ; les
  modèles `cloudbreak@1` ne se chargent plus. LATEST versionné régénéré (11 mises à jour).
- Un run CI d'avant la refonte ne se reprend pas (`resume_run_id`) : `from_scratch`.
- Contrat `cloudbreak-pilot@2` (marges dans l'observation) : les pilotes `@1` ne se chargent
  plus ; les artefacts `cloudbreak-training` d'avant la décision 135 ne se reprennent pas.
- Contrat `cloudbreak-pilot@3` (décision 171 : 31 entrées, plus de marge au mur) : les
  pilotes `@2` ne se chargent plus (leur identité porte le contrat et 32 entrées), ni dans le
  jeu ni par `transfer` ; le pilote versionné `@2` est retiré et le pilote `@3` s'entraîne de
  zéro (`from_scratch`, run 49785363612, versionné par la décision 172).
- Curriculum depuis `2v0` (décision 143) : un état sauvé sous l'ancien plan ne se reprend pas
  (`train` refuse un autre plan) ; ses poids passent par l'entrée `start_stage` du workflow.
- Pilote entraîné par défaut (décisions 144 à 170) : un copilote appris sur la référence était
  refusé (`RequireTrainedPilot`), sauf `"replaces": "reference"`. Depuis la décision 171, un
  copilote appris avec le pilote `@2` est refusé ; depuis la 172, le jeu vole le pilote `@3`.
- Contrat `cloudbreak@6` (décisions 168 et 169) : le jeu passe au `jet` (350 m/s, arène de 70 km) et
  la place relative des équipiers, des ennemis, des objectifs, de l'hippodrome et de la place
  dans la formation garde sa direction exacte,
  sa distance étant comprimée au-delà d'une échelle (1 + ln). Les copilotes `cloudbreak@5`
  ne se chargent plus et ne sont plus versionnés ; un pilote appris sur l'ancien avion ne
  vaut pas pour le `jet` : pilote puis copilote se réentraînent de zéro (`from_scratch`).

## Non démontré

- Que le copilote atteigne les seuils des stages de combat par apprentissage : seuls les
  contrôleurs de référence le montrent. Démontré : le pilote appris passe tout son curriculum
  (décision 144 du README) et, avec lui, la patrouille s'apprend sur l'hippodrome 0 (`2v0` et
  `3v0` passés par deux graines, décision 143). Pas encore sur des circuits tirés à chaque
  épisode (décision 146), ni à `4v0`.
- Que l'horizon de γ = 0,998 par 0,2 s (~100 s) suffise : un `Timeout` à 300 s ne pèse que
  γ^1500 ≈ 0,05 dans le retour actualisé.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
