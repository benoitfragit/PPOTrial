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
| Contrat | `cloudbreak-pilot@2` | `cloudbreak@5` |
| Fréquence | 10 Hz (pas de décision du jeu) | 5 Hz (`pilot_steps` = 2 pas du pilote) |
| γ (`training.json`) | 0,997 (λ 0,97) | 0,998001 = 0,999² |
| Code | `FlightControl/` | `MissionControl/`, `Environment/`, `Rewards/`, `Observation/` |

Les deux projets ont leurs réseaux, leurs réglages et leurs checkpoints. Aucun gradient ne
passe de l'un à l'autre : pendant l'entraînement du copilote, le pilote est **figé** (le
pilote de référence, ou une politique chargée en inférence). PPOKit n'a pas changé : un seul
moteur, deux projets ordinaires.

## L'interface : `FlightGoal`

```
struct FlightGoal { double heading; double climbAngle; double airspeed; };   // Game/state.hpp
```

- Le copilote sort trois actions gaussiennes dans [−1, 1] (`MissionControl::GoalOfAction`) :
  cap = cap actuel + a0 × `heading_offset_deg` (45°) ; pente = a1 × pente maximale de
  l'avion (piqué maximal si a1 < 0) ; vitesse linéaire sur `airspeed_mps` [70, 140].
  `ActionOfGoal` est l'inverse exact (testé), utilisé par les audits et le self-play.
- Le pilote reçoit la consigne dans son observation (erreur de cap en sin/cos, erreur de pente,
  erreur de vitesse) et sort tangage, roulis, lacet, puissance.
- Pilote de référence : `FlyTowards` (`FlightControl/flight_laws`), les lois des Rouges
  scriptés. **Amendement 1** : le copilote s'est d'abord entraîné sur ce pilote. Depuis la
  décision 144 du README, le pilote appris, versionné dans `projects/CloudbreakPilot/checkpoints`,
  vole par défaut (`config/mission_control.json`) : un copilote appris sur la référence ne
  vole pas avec lui (0 sur 26), copilote et pilote s'apprennent ensemble.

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

## Un macro-pas du copilote (`MissionControl::FlyMacroStep`)

Pour k = `pilot_steps` sous-pas : le pilote bleu donne les gouvernes de la consigne tenue ; les
Rouges scriptés décident à chaque sous-pas ; un Rouge en self-play (politique figée du
copilote) choisit ses consignes au sous-pas 0 et le pilote les vole à chaque sous-pas ; la
détente reste tenue. Chaque canal somme ses sous-pas avec
γs = 0,999 (`rewards.json`) : r = Σ γs^i r_i. Comme γ du projet = γs^k, les potentiels
télescopent exactement sur le macro-pas (testé, `RewardsTests`). Cet accord est vérifié au
chargement de l'environnement (`RequireLearnerDiscount`) : un `training.json` dont le γ n'est
pas γs^k (copilote) ou celui de `config/pilot.json` (pilote) est refusé, les valeurs nommées.

## Récompenses

**Pilote** (4 canaux, la recette de FlightControl3D, décision 136) : `Direction`, `Climb` et
`Speed` paient chaque seconde tolérance / (tolérance + |erreur|) sur le cap, la pente et la
vitesse (tolérances 5°, 2°, 5 m/s ; poids 0,05 chacun) : 1 sur la consigne, la moitié à la
tolérance, et encore une pente loin d'elle. `Loss` (poids 1) retire 1 à la perte de l'avion.
Les poids tiennent le retour d'un épisode à quelques unités, l'échelle de FlightControl3D : PPOKit
ne normalise pas la valeur, et avec des poids de 2 (retours vers 250) le critique n'apprenait
rien (variance expliquée 0).
Aucun potentiel, aucun coût d'enveloppe ni d'effort : un avion perdu renonce à ce qu'il aurait
encore gagné. Hyperparamètres, réseau (2 × 128 tanh) et exploration sont ceux de
FlightControl3D ; la gouverne de direction en vol est bornée à 0,4 (`rudder_authority`),
comme son `airborneRudderAuthority`. La mesure d'une
consigne commence après le temps qu'il faut pour l'atteindre (taux de virage 6°/s,
accélération 0,6 m/s², 3 s de stabilisation) : rien n'est exigé d'infaisable.

**Copilote** (18 canaux, 23 au départ) : `FlightEnvelope` et `ControlEffort` sortent, ils
appartiennent au pilote ; `ShotCost`, `NearMiss` et `FriendlyFire` sortent avec le canon, le
missile étant la seule arme (décision 145 du README). Le potentiel `Engagement`
vaut au plus 0 : la fin d'un épisode réussi ne coûte rien et la mise en forme reste
invariante (Σ γ^t F = γ^T Φ_T − Φ_0). `LapCompleted` ne paie pas en mission de vol libre.
`PatrolTracking` et `FormationKeeping` ne sont pas des potentiels : c'est la convergence unifiée
de BlueDefense (`GeneralizedUnifiedPatrolConvergenceShaping`), transposée en trois dimensions
(décision 156) et payée chaque seconde, entre −1 et 1, par une seule fonction
(`PatrolConvergence`) : au leader vers son hippodrome, à l'ailier vers sa place du coin, au
même poids (0,5). Les erreurs se lisent dans l'espace, hauteur comprise : distance à la place
sur sa tolérance (le demi-couloir du tour pour le leader, `formation_scale_m` pour l'ailier),
écart à la vitesse de référence sur `patrol.speed_tolerance`, angle entre la vitesse et la
direction de la place sur `patrol.direction_tolerance_rad`.

```
porte        = clamp(1 − erreur de position, 0, 1)
rapprochement = porte × progrès vers le point visé, figé avant le pas
              + (1 − porte) × distance gagnée sur ce que l'avion rejoint / foulée
progrès      = clamp(gain × rapprochement, −1, 1), multiplié s'il est positif par 1 − porte × (1 − porte de vitesse)
gain         = 0,8 × sommet de la bande / vitesse de patrouille
porte de vitesse = min(1, v_ref / v)²
valeur       = clamp(progrès − porte × 0,4 × sat(e_vitesse)
                     + patrol.advance_scale × (avance × porte × alignement × porte de vitesse − 0,15 × coût borné), −1, 1)
```

La foulée est le pas volé au sommet de la bande de vitesse, `sat(e) = e / (1 + e)`,
l'alignement `clamp(1 − max(e_vitesse, e_direction), 0, 1)`, le coût borné
`0,5 sat(e_position) + 0,3 sat(e_vitesse) + 0,2 sat(e_direction)`. L'avance est l'arc
d'hippodrome parcouru vers l'avant sur l'arc d'un pas à la vitesse de patrouille, nulle en
recul, sur place ou sur un saut de projection de plus de 1,5 foulée ; seul le leader en a une.
La cible du leader est le point le plus proche de sa piste, volé le long de la tangente à la
vitesse de patrouille (le milieu de la bande) ; son point visé est `patrol.lookahead_m` plus
loin sur le tour. La cible de l'ailier est sa place du coin, dont la vitesse est celle du
leader composée avec son virage (plus rapide à l'extérieur, plus lente à l'intérieur) ; son
point visé est la place portée de la même anticipation le long du cap du leader. Le rôle est
celui d'avant le pas. Quatre écarts à BlueDefense, voulus et mesurés :

- **Ce que l'avion rejoint hors de sa place.** L'ailier rejoint sa place, qui vole avec son
  leader : c'est la distance réellement gagnée qui compte (figée comme dans BlueDefense, elle
  paierait à plein un ailier qui suit sa place de loin sans jamais la rejoindre). Le leader
  rejoint sa piste par le point visé, figé : le leader de BlueDefense part sur son circuit,
  celui de Cloudbreak de 200 m à 4,7 km de sa piste et de 350 à 970 m trop haut ou trop bas ;
  payé pour le seul point le plus proche, il ne gagne rien à voler le long de la piste et un
  copilote neuf reste à récompense nulle (trois essais `1v0`, aucun tour en 75 mises à jour).
- **Le gain du progrès.** Celui de BlueDefense (2, sur une foulée à 750 m/s) donne 0,8 à sa
  vitesse de croisière (300 m/s). Repris tel quel, il saturerait ici en dessous de la vitesse
  la plus lente demandée (65 m/s) et paierait un suivi approximatif comme un suivi exact : le
  gain est celui qui donne ce même 0,8 à la vitesse de patrouille.
- **La vitesse de la place** n'est demandée qu'à mesure qu'on y est : rejoindre demande de
  voler plus vite qu'elle.
- **L'anticipation** reste `patrol.lookahead_m` (1 km, un rayon de virage) au lieu de 3 s de
  vol : dans un virage le point visé est alors à un demi-radian de la tangente, et le suivi
  exact y gagne 0,70 au lieu de 0,80.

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

`cloudbreak_pilot_audit --project projects/CloudbreakPilot --stage S` (26 épisodes) : la
référence `FlyTowards` est première en retour à chaque stage devant neutre, molle, bang-bang
et saccadée, et ne perd aucun avion. Un épisode réussit si l'avion n'est pas perdu et si le
suivi atteint `tracking_required` ; un stage est promu quand la suite `validation` passe
**toutes ses gates** (`flight_held.rate >= 0.96` et `success.rate >= 0.92`), jamais sur le
suivi seul.

| Stage | `tracking_required` | Succès de la référence | Suivi tenu par 92 % de ses épisodes |
|---|---:|---:|---:|
| level | 0,9 | 100 % | 1,00 |
| speed | 0,9 | 100 % | 1,00 |
| climb | 0,85 | 92,3 % | 0,99 |
| heading | 0,6 | 100 % | 0,66 |
| combined | 0,45 | 96,2 % | 0,51 |
| waypoints | 0 | 100 % | 0 |
| varied | 0 | 100 % | 0 |
| cadence | 0 | 100 % | 0 |

`waypoints`, `varied` et `cadence` n'exigent que la tenue du vol : la référence n'y tient
pas ses consignes dans 92 % des épisodes (elle est lente sur la vitesse en montée), donc
aucun seuil de suivi n'y est qualifié (**amendement 2**) ; le suivi y est mesuré et classe le
BEST. `cadence` (décision 131) donne des consignes toutes les 0,2 à 2 s sans attendre
qu'elles soient atteintes, comme un copilote à 5 Hz : la référence y garde 100 % des vols.
Limite connue : le cours ne demande que ±8° de pente et 80 à 125 m/s, le copilote peut
demander de −34° à +14° et de 70 à 140 m/s ; au-delà du cours, seul `FlyTowards` est
qualifié.

Métriques d'épisode du pilote : `tracking`, part tenue par axe (`heading_held`, `climb_held`,
`airspeed_held`), `reach_s` (temps pour tenir une consigne), `safety_share` (part du temps
sous consigne de sécurité), cause de perte (`lost_floor`, `lost_ceiling`, `lost_wall`). Son
observation porte ses marges au plancher, au plafond et au mur le plus proche.

Les deux tables sont écrites dans `projects/*/qualification.json` ; le test
`CloudbreakQualificationTests` échoue si un stage n'y figure pas, si un seuil dépasse le taux
de sa référence, ou si un stage qualifié suit un stage qui ne l'est pas.

`cloudbreak_reward_audit --project projects/Cloudbreak --stage S` (copilote sur le pilote de
`config/mission_control.json`, consignes passées par `ActionOfGoal`/`GoalOfAction`), seuil
unique 0,75 (décision 149), Rouges différés et répartis dès `1v1-free` (décision 150) :

| Stage | Référence | Succès | Qualifié à 0,75 |
|---|---|---:|---|
| 1v0, 2v0, 3v0 | sentinelle (patrouille) | 100 % | oui |
| 1v1, 2v1, 1v1-free, 2v1-free | as | 100 % | oui |
| 1v1-fighter, 2v1-fighter | as | 81 % | oui |
| 2v2-rookie, 2v2, 2v2-objective, 3v2 | as | 42, 54, 38, 58 % | non |
| 3v3, 3v3-zones, 3v3-consolidation | as | 8, 8, 8 % | non |
| hors plan actif : 4v0 ; 4v3, 4v4, 4v4-consolidation | sentinelle ; as | 100 % ; 35, 8, 8 % | non |

À chaque stage, le retour actualisé de la référence est au-dessus de « sans tir » : le
classement des récompenses est le bon. Au-delà de `2v1-fighter`, **aucun contrôleur de
référence n'atteint le seuil** : l'as scripté n'est pas un plafond, mais rien ne montre encore
que ces stades se franchissent.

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
- Curriculum depuis `2v0` (décision 143) : un état sauvé sous l'ancien plan ne se reprend pas
  (`train` refuse un autre plan) ; ses poids passent par l'entrée `start_stage` du workflow.
- Pilote entraîné par défaut (décision 144) : un copilote appris sur la référence est refusé
  (`RequireTrainedPilot`), sauf `"replaces": "reference"`.

## Non démontré

- Que le copilote atteigne les seuils des stages de combat par apprentissage : seuls les
  contrôleurs de référence le montrent. Démontré : le pilote appris passe tout son curriculum
  (décision 144 du README) et, avec lui, la patrouille s'apprend sur l'hippodrome 0 (`2v0` et
  `3v0` passés par deux graines, décision 143). Pas encore sur des circuits tirés à chaque
  épisode (décision 146), ni à `4v0`.
- Que l'horizon de γ = 0,998 par 0,2 s (~100 s) suffise : un `Timeout` à 300 s ne pèse que
  γ^1500 ≈ 0,05 dans le retour actualisé.
