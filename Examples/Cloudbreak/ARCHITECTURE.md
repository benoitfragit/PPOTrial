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
| Contrat | `cloudbreak-pilot@2` | `cloudbreak@4` |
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
  scriptés. **Amendement 1** : le copilote s'entraîne aujourd'hui sur ce pilote ; le pilote
  appris le remplace plus tard sans toucher au copilote (`config/mission_control.json`).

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

**Copilote** (21 canaux, 23 avant) : `FlightEnvelope` et `ControlEffort` sortent, ils
appartiennent au pilote. Le potentiel `Engagement`
vaut au plus 0 : la fin d'un épisode réussi ne coûte rien et la mise en forme reste
invariante (Σ γ^t F = γ^T Φ_T − Φ_0). `LapCompleted` ne paie pas en mission de vol libre.
`PatrolTracking` n'est plus un potentiel (décision 137) : c'est le terme de direction de
FlightControl3D, payé chaque seconde au leader en patrouille, 1 − angle / π entre sa vitesse et
la direction du point de l'hippodrome situé `patrol.lookahead_m` (`arena.json`, 1 km) plus
loin sur le tour (poids 0,1). `FormationKeeping` suit le même principe pour un ailier : chaque
seconde, la moitié pour voler vers sa place de wedge (portée 1 km en avant le long du cap du
leader), la moitié pour en être proche (`formation_scale_m` / (échelle + distance)), poids
0,1. Un potentiel seul ne donnait aucun objectif par seconde.

**Le copilote observe le cap que sa récompense mesure (décision 143).** Cette direction est
une seule fonction du jeu, `PatrolCourse` (`Game/rules`), lue par `PatrolTracking`, par
`FormationKeeping` et par l'observation (`course_forward`, `course_right`, `course_up` :
vecteur unitaire dans des axes à plat tournés au cap de l'avion, le repère des consignes que
donne un copilote).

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
`training.json`** et les **poids de son `task.json`**, lus au lancement (la source unique des
poids ; une copie du projet avec d'autres poids ou d'autres réglages s'audite sans
recompiler) ; ils donnent les retours actualisés canal par canal.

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

`cloudbreak_reward_audit --project projects/Cloudbreak --stage S` (copilote sur pilote de
référence, consignes passées par `ActionOfGoal`/`GoalOfAction`) :

| Stage | Référence | Succès | Seuil |
|---|---|---:|---:|
| 1v0-fly … 3v0 | sentinelle (patrouille) | 100 % | 0,8 / 0,92 |
| 1v1, 2v1 | as | 100 % | 0,92 |
| 1v1-trigger | as | 85 % | 0,8 |
| 1v1-free | as | 73 % | 0,7 |
| 2v1-free | as | 69 % | 0,65 |
| 1v1-fighter | as | 12 % | 0,92 (non qualifiée) |
| 2v1-fighter | as | 23 % | 0,92 (non qualifiée) |
| 2v2-rookie | as | 8 % | 0,92 (non qualifiée) |
| 2v2 | as | 27 % | 0,92 (non qualifiée) |
| 2v2-objective | as | 8 % | 0,92 (non qualifiée) |

À chaque stage, le retour actualisé de la référence est au-dessus de « sans tir », « vol
droit » et « ralenti » : le classement des récompenses est le bon. Les portes à partir de
`1v1-fighter` restent dans `curriculum.json` mais **aucun contrôleur de référence ne les
qualifie** : un run qualifié s'arrête à `2v1-free` (entrée `stage`).

Comportements dégénérés de la patrouille (décision 145, `--behaviours ace,noisy,above,orbit,cruise,idle`),
mesurés à `1v0-patrol` sur 26 épisodes, avec le vol du leader sur son hippodrome :

| Comportement | Succès | Retour | Actualisé | Portes validées | Dans le couloir | Écart moyen |
|---|---:|---:|---:|---:|---:|---:|
| `ace` : la référence | 100 % | 33,2 | 13,2 | 26 | 90 % | 265 m |
| `noisy` : la référence sous le bruit d'exploration (σ = 0,135) | 100 % | 33,3 | 13,1 | 26 | 90 % | 267 m |
| `above` : son cap, 100 m au-dessus du couloir | 0 % | 15,0 | 6,9 | 0 | 3 % | 731 m |
| `cruise` : vol droit | 0 % | 7,3 | 3,3 | 0 | 7 % | 3 946 m |
| `orbit` : le plus grand changement de cap à chaque décision | 0 % (avion perdu) | −10,7 | 0,2 | 0 | 8 % | 2 215 m |
| `idle` : action nulle | 0 % (avion perdu) | −18,1 | −5,1 | 0 | 7 % | 4 585 m |

Boucler le tour domine tout le reste, en retour brut comme actualisé. Le bruit d'exploration
ne casse pas le tour : la référence bruitée garde 100 % des tours avec σ = 0,37 et 0,61, et
96 % avec σ = 1. La référence garde aussi 100 % des tours avec une décision toutes les 0,5,
1 ou 2,5 s (`pilot_steps` 5, 10, 25). Un changement de cap maximal tenu (`orbit`) fait perdre
l'avion : le pilote de référence ne tient pas l'altitude à son inclinaison maximale (57°).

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
- Métriques : un piqué depuis le départ est rapporté perdu au plancher, sous son hippodrome et
  hors de son couloir, sous les noms de `task.json` (`CloudbreakEnvironmentTests`) ; le relevé
  du vol d'une patrouille juge le couloir comme la règle du tour (`CloudbreakRulesTests`).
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

Observabilité de l'entraînement (CB17, décision 144). Le résumé donne aussi les poids de
récompense appliqués (ceux de `task.json`, et ce qui a changé depuis le checkpoint repris),
puis deux tableaux du segment :

- toutes les 20 mises à jour : épisodes, retour, variance expliquée et perte du critique, KL,
  part écrêtée, entropie, écart type moyen des actions, avantage moyen en valeur absolue, et
  ce que chaque canal a payé par épisode d'entraînement (politique stochastique) ;
- à chaque évaluation `validation` (politique déterministe) : tours, portes validées, portes
  rendues par des tours cassés, part du temps du leader dans le couloir, écart moyen et
  hauteur par rapport à l'hippodrome, avions perdus au plancher, au plafond, à un mur, vols
  tenus, durée.

Métriques d'épisode ajoutées au copilote : `gates_validated`, `gates_forfeited`,
`in_corridor`, `track_distance_m`, `track_distance_max_m`, `track_height_m` (mission de
patrouille seulement), `losses_floor`, `losses_ceiling`, `losses_wall`. Elles ne font pas
partie du contrat : un checkpoint antérieur se charge toujours.

Ce que le moteur n'expose pas, et qui n'est donc pas dans le rapport : l'écart type par action
(seule la moyenne existe), les statistiques des cibles du critique, et le taux de réussite des
épisodes d'entraînement (lu indirectement dans le canal `MissionOutcome` par épisode). Les
ajouter demande de changer l'interface C de la bibliothèque de réseau de PPOKit.

## Incompatibilités

- Contrat `cloudbreak@2` : les actions changent (consignes au lieu des gouvernes) ; les
  modèles `cloudbreak@1` ne se chargent plus. LATEST versionné régénéré (11 mises à jour).
- Un run CI d'avant la refonte ne se reprend pas (`resume_run_id`) : `from_scratch`.
- Contrat `cloudbreak-pilot@2` (marges dans l'observation) : les pilotes `@1` ne se chargent
  plus ; les artefacts `cloudbreak-training` d'avant la décision 135 ne se reprennent pas.
- Contrat `cloudbreak@4` (cap de la patrouille dans l'observation, 421 valeurs) : les
  copilotes `@3` ne se chargent plus. LATEST versionné régénéré (11 mises à jour).

## Non démontré

- Que le copilote atteigne les seuils au-delà de `1v0-fly` par apprentissage : seuls les
  contrôleurs de référence le montrent.
- Que le pilote appris atteigne ses seuils : seul le pilote de référence le montre. Mesuré
  en local (10 minutes, 230 mises à jour) : les cinq premiers stages passent sans perte ; à
  `varied`, 19 à 27 % d'avions perdus au plancher (virage à basse vitesse, gaz trop faibles,
  palonnier à fond : départ en vrille), contre 35 % avant la décision 129. La porte le
  retient désormais à ce stage.
- Qu'un copilote appris sur le pilote de référence garde ses résultats avec le pilote
  neuronal.
- Que l'horizon de γ = 0,998 par 0,2 s (~100 s) suffise : un `Timeout` à 300 s ne pèse que
  γ^1500 ≈ 0,05 dans le retour actualisé.
