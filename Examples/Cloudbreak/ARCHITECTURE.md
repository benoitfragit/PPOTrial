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
| Contrat | `cloudbreak-pilot@1` | `cloudbreak@2` |
| Fréquence | 10 Hz (pas de décision du jeu) | 5 Hz (`pilot_steps` = 2 pas du pilote) |
| γ (`training.json`) | 0,99 | 0,998001 = 0,999² |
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
  cap = cap actuel + a0 × `heading_offset_deg` (180°) ; pente = a1 × pente maximale de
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
Le pilote neuronal ne vole que le type d'avion de son projet ; les autres gardent `FlyTowards`.

## Un macro-pas du copilote (`MissionControl::FlyMacroStep`)

Pour k = `pilot_steps` sous-pas : le pilote bleu donne les gouvernes de la consigne tenue ; les
Rouges scriptés décident à chaque sous-pas ; un Rouge en self-play (politique figée du
copilote) choisit ses consignes au sous-pas 0 et le pilote les vole à chaque sous-pas ; la
détente et le mode patrouille/engagé restent tenus. Chaque canal somme ses sous-pas avec
γs = 0,999 (`rewards.json`) : r = Σ γs^i r_i. Comme γ du projet = γs^k, les potentiels
télescopent exactement sur le macro-pas (testé, `RewardsTests`).

## Récompenses

**Pilote** (5 canaux) : `Tracking` (produit sur les axes de exp(−½ (e/tol)²), tolérances 5°,
2°, 5 m/s, par seconde), `TrackingProgress` (potentiel γΦ' − Φ, Φ = −moyenne des erreurs
normalisées), `FlightEnvelope`, `ControlEffort` (coûts par seconde), `Loss`. La mesure d'une
consigne commence après le temps qu'il faut pour l'atteindre (taux de virage 6°/s,
accélération 0,6 m/s², 3 s de stabilisation) : rien n'est exigé d'infaisable.

**Copilote** (21 canaux, 23 avant) : `FlightEnvelope` et `ControlEffort` sortent, ils
appartiennent au pilote. Les potentiels `PatrolTracking`, `FormationKeeping` et `Engagement`
valent au plus 0 : la fin d'un épisode réussi ne coûte rien et la mise en forme reste
invariante (Σ γ^t F = γ^T Φ_T − Φ_0). `LapCompleted` ne paie pas en mission de vol libre.

**CB02, tours non farmables** : sortir du couloir ou ne plus avancer perd le tour en cours ;
les portes déjà payées sont reprises (`gatesForfeited`, `LapCompleted` = (validées − perdues)
/ portes). Tourner en rond sur une porte rapporte 0 (testé).

## Qualification avant entraînement (CB04)

Les deux outils jouent les **graines de validation** du projet avec le **γ de son
`training.json`** et ses **poids** ; ils donnent les retours actualisés canal par canal.

`cloudbreak_pilot_audit --project projects/CloudbreakPilot --stage S` (26 épisodes) :
la référence est première en retour à chaque stage devant neutre, molle, bang-bang et
saccadée. `tracking.mean` de la référence : level 1,00 ; speed 1,00 ; climb 0,98 ;
heading 0,77 ; combined 0,82 ; waypoints 0,50 ; varied 0,59. Les seuils du curriculum du
pilote sont sous ces valeurs (0,9 / 0,9 / 0,85 / 0,65 / 0,7 / 0,4 / 0,5) : **amendement 2**,
aucune porte qu'un contrôleur de référence n'atteint pas.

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

**Amendement 3, les consignes suffisent-elles à viser ?** Pas pour l'as de référence contre
un chasseur : contre le `rookie`, il garde la cible à moins de 10° du nez ~40 % du temps
mais ne tire que ~5 balles par match (cône de 1,7°) ; un gain de visée ×3 (« sharp ») fait
moins bien. Une consigne de cap et de pente à 5 Hz, suivie par des lois du premier ordre, ne
pose pas le nez au degré près. Non démontré dans un sens ni dans l'autre pour un pilote
appris.

## Qualification de la chaîne (tests)

- GAE, bootstrap et masques : tests du moteur (`ppokit_core_tests`), inchangés ; γ du projet
  = γs^k (test) ; fin réussie à potentiel nul (test).
- Reprise : smoke `train --fresh` puis `--resume` pour chaque stage des deux projets
  (`Cloudbreak_stage_smoke_*`, `CloudbreakPilot_stage_smoke_*`).
- Inférence déterministe : même graine, même épisode (tests d'environnement) ; le copilote
  joué avec un pilote neuronal charge sa politique et enregistre son SHA-256 (vérifié à la
  main sur une politique de smoke).

## Rapport CI (CB05)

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

## Non démontré

- Que le copilote atteigne les seuils au-delà de `1v0-fly` par apprentissage : seuls les
  contrôleurs de référence le montrent.
- Que le pilote appris atteigne ses seuils : seul le pilote de référence le montre.
- Qu'un copilote appris sur le pilote de référence garde ses résultats avec le pilote
  neuronal.
- Que l'horizon de γ = 0,998 par 0,2 s (~100 s) suffise : un `Timeout` à 300 s ne pèse que
  γ^1500 ≈ 0,05 dans le retour actualisé.
