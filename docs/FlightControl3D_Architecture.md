# FlightControl3D : architecture et reprise du code

Ce document décrit `Examples/FlightControl3D` pour un développeur qui découvre le
projet : la carte des modules, le déroulé d'un pas, d'un épisode, d'une update PPO,
d'une validation et du curriculum, puis un glossaire, les tables des constantes, des
récompenses et des observations, et enfin où modifier quoi sans casser les contrats.

Le scénario de référence est `Examples/FlightControl3D/projects/T6/scenario.json`.
Les choix de récompense et la procédure CI sont décrits dans
[FlightControl3D T-6 : atterrissage et CI](PPOTrial_FlightControl3D_T6_Approach_CI.md).

## Carte des modules

La chaîne est : **JSBSim → mission → récompense → observation → DLL d'environnement →
`ppokit-run`**. L'exemple fournit la simulation ; PPOKit fournit le réseau
(`network.json`), PPO (`training.json`), le curriculum (`curriculum.json`), les
validations (`eval/`) et les checkpoints. Chaque dossier est une cible CMake ; une
flèche signifie « dépend de ».

```mermaid
flowchart LR
    subgraph Core["FlightControlCore (Core/)"]
        types[flight_types] --> config[flight_config]
        config --> geometry[runway_geometry]
        geometry --> guidance[flight_guidance]
        perf[flight_aircraft_performance] --> guidance
        geometry --> landing[flight_landing]
        guidance --> reward[flight_reward]
        guidance --> observation[flight_observation]
        geometry --> spawn[flight_spawn]
        landing --> mission[flight_mission]
        reward --> mission
        config --> policy[flight_policy]
        config --> tuning[flight_reward_tuning]
    end
    subgraph Simulator["FlightControlSimulator (Simulator/)"]
        jsbsim[jsbsim_aircraft] --> environment[flight_environment]
        jsbsim --> trim[flight_trim]
    end
    subgraph Environment["flight_environment (Environment/, DLL)"]
        library[flight_environment_library]
    end
    subgraph Tools["flight_trim (Tools/)"]
        trimtool[flight_trim_tool]
    end
    subgraph Visualiser["flight_visualiser (Visualiser/, ppokit-viewer)"]
        view[scène 3D / profil / panneaux]
    end
    JSBSimLib[(libJSBSim 1.3.3)] --> jsbsim
    mission --> environment
    observation --> environment
    spawn --> environment
    environment --> library
    policy --> library
    tuning --> library
    trim --> trimtool
    library --> run[(ppokit-run)]
    library -. ligne de monde, UDP .-> view
```

| Module | Fichiers | Ne fait pas |
|---|---|---|
| Core | types, configuration, géométrie, guidage, contact, récompenses, observation, départs, mission, action de la politique vers les commandes, réglage des poids | aucun appel JSBSim, aucun réseau |
| Simulator | adaptateur JSBSim, filtre de commande, boucle d'action, resets, trim par vol simulé | aucune politique, aucune statistique |
| Environment | la DLL que `ppokit-run` charge : pas, resets, métriques d'épisode, ligne de monde, niveau de l'échelle de départs, état d'entraînement | aucun réseau, aucun PPO, aucune promotion de curriculum |
| Tools | `flight_trim` : trim JSBSim de l'approche nominale d'un scénario | n'entraîne rien |
| Visualiser | vue de ppokit-viewer : scène 3D, profil d'approche et panneaux, à partir de la ligne de monde (`Core/flight_world.hpp`) envoyée après chaque pas | ne modifie jamais la simulation |

## Flux d'un pas d'action

Un pas d'action dure `actionSubsteps × physicsDt` = **10 × 0,01 s = 0,1 s**.

```mermaid
sequenceDiagram
    participant S as ppokit-run (collecte)
    participant L as réseau (ppokit_graph_network)
    participant E as flight_environment (DLL)
    participant J as JsbsimAircraft
    participant M as AdvanceMission
    E-->>S: observation
    S->>L: décision (stochastique en entraînement)
    S->>E: step(action)
    E->>E: ToControls (trim, gaz par morceaux, frein si roulage)
    E->>E: ApplyPhaseControls, BoundedControls (autorité de direction en vol)
    loop 10 sous-pas (arrêt à la première frontière d'épisode)
        E->>E: filtre du 1er ordre, alpha = 1 - exp(-dt / tau)
        E->>J: Advance(commandes filtrées)
        E->>M: AdvanceMission(avant, après)
        M-->>E: récompenses du sous-pas, terminated / truncated
        E->>E: potentiels × gamma_sub^k, autres canaux tels quels
    end
    E->>E: correction de timeout partiel
    E-->>S: observation suivante, 7 canaux de récompense, fin d'épisode
    S->>L: transition enregistrée
```

Un sous-pas (`AdvanceMission`) suit toujours le même ordre :

1. potentiels Φ(s) de l'état avant le sous-pas ;
2. guidage et détection de contact sur l'état après le sous-pas ; premier contact enregistré ;
3. crash, sinon sortie d'enveloppe (Timeout), sinon coût `Direction`, toucher, roulage, limite de temps ;
4. potentiels Φ(s') (nuls si état absorbant) et ajout de γ_sub·Φ(s') − Φ(s) à chaque canal.

## Cycle d'un épisode

```mermaid
stateDiagram-v2
    [*] --> Approach: départ en vol
    [*] --> Rollout: départ au roulage (touchedDown = vrai)
    Approach --> Rollout: premier contact sûr (Touchdown)
    Rollout --> Stopped: arrêté sur toutes les roues pendant stoppedHoldSeconds (Stop)
    Approach --> Crash: contact dangereux, hors surface, état invalide
    Rollout --> Crash: sortie de la surface
    Approach --> Timeout: maxSeconds, maxDistanceMeters ou maxAltitudeMeters
    Rollout --> Timeout: maxSeconds ou limites d'enveloppe
    Stopped --> [*]: terminated
    Crash --> [*]: terminated
    Timeout --> [*]: truncated (bootstrap du critique)
```

Deux chemins de reset :

- `Reset()` : flux d'entraînement continu. Tirage de Bernoulli `rolloutStartShare` pour
  un départ au roulage ; sinon côté alterné gauche/droite et difficulté
  `niveau × sqrt(u)`, `u` uniforme sur [0, 1] (densité croissante vers le niveau courant).
- `Reset(seed, start)` : épisode autonome reproductible (validation, inférence, tests) ;
  le côté est tiré par Bernoulli(0,5) après la pose de piste.

## Cycle d'une update PPO

PPO appartient à PPOKit : `ppokit-run` collecte `rollout_steps` transitions avec la
DLL d'environnement, puis le réseau du projet (`network.json`) fait l'update avec les
réglages de `training.json` (GAE, clipping, garde KL, entropie, bornes des log-std).
Voir `PPOKit/README.md`. L'exemple ne contient ni réseau ni optimiseur.

Après chaque update, `ppokit-run` écrit le journal du run (`checkpoints/metrics.jsonl`),
publie le checkpoint (`latest/`,
avec l'état de la DLL et la progression du curriculum) et lance la validation si elle
est due.

## Cycle d'une validation

La validation est la suite `eval/validation.json` du projet, jouée par `ppokit-run`
toutes les `every_updates` updates : 20 épisodes sur 20 graines indépendantes, dans un
environnement à part. L'entraînement n'en est pas modifié : aucune transition n'est
enregistrée et son flux de départs n'est pas consommé.

- Une campagne passe quand `stopped.rate` atteint 0,92 ; elle atteint son but quand,
  en plus, `difficulty.mean` vaut 1 (la tâche complète).
- Le BEST (`checkpoints/best/`) est la meilleure campagne : stage du curriculum, puis
  difficulté, taux d'arrêt et distance d'arrêt. Le BEST du stage que l'on quitte est
  conservé dans `best/stages/<stage>/`.

Le plan d'évaluation est stratifié : les `round(rolloutStartShare × N)` premiers épisodes
(au plus N − 1) partent au roulage ; l'épisode en vol k sur n utilise la difficulté
`max × (k + 1) / n`, de sorte que la campagne atteint toujours la frontière du niveau en
cours. L'inférence (`play`) joue toujours le mélange de la tâche complète.

## Curriculum

Le curriculum d'un projet de vol est son `curriculum.json`, exécuté par `ppokit-run`
(`CurriculumEngine`), comme celui de tout projet PPOKit. Le scénario ne décrit que
l'**échelle de départs** : ce que sont les départs de chaque niveau.

- `scenario.json`, `training.startScale` : `levels` niveaux d'approche (niveau 0 = finale
  courte alignée dans `firstDistanceMeters`, dernier niveau d'approche = enveloppe
  complète de `initial`), puis un niveau par étape de `stages` : `offset`, `high-far`,
  `downwind`, `holding`, `swell`, `moving-deck` et `runway-heading-offset`.
  Difficulté = niveau / (niveaux − 1) ; le dernier niveau est la tâche complète.
- `curriculum.json` : un stage par niveau, dans l'ordre, de charge utile `{"level": n}` ;
  les stages après les niveaux d'approche portent le nom de l'étape du scénario.
  `ppokit-run` donne le stage à la DLL (`ApplyCurriculumStage`) entre deux épisodes.
- Promotion : `"source": "episode"`, métrique `airborne_stopped`, fenêtre de 30 épisodes,
  seuil 0,92 (T-6) ou 0,6 (PC-7). Seuls les épisodes d'entraînement **partis en vol**
  comptent : pour un départ au roulage la métrique n'a pas de valeur. La fenêtre repart
  vide après chaque décision.
- Le dernier stage porte `"auto_advance": false` : la tâche complète n'est jamais
  quittée, l'entraînement continue jusqu'à une validation qui atteint son but.
- La progression (stage, fenêtre) est publiée avec chaque checkpoint
  (`checkpoints/generation.json`) et reprise avec lui ; `checkpoints/curriculum-status.json`
  est ce que le Studio affiche. Avec plusieurs environnements en parallèle, la
  progression est unique : tous reçoivent le même stage.
- Sans curriculum (`"curriculumEnabled": false`, ou `--no-curriculum`), la DLL
  s'entraîne sur la tâche complète.
- Ajouter des étapes en fin de `stages` demande d'ajouter leurs stages à
  `curriculum.json` ; `training` n'entre pas dans la signature, un checkpoint reste donc
  reprenable, mais un plan de curriculum modifié en cours de run est refusé à la reprise.
- `runway-heading-offset` (gate 13) : départ sur l'axe prolongé à 3–7 km, sur le plan de descente,
  avec un écart initial de route de 0 à 10° de part et d'autre de l'axe. Le guidage reste celui de la piste.
- Chaque étape peut porter un objet optionnel `deckMotion` : `speedMps` (avance du pont
  le long de son cap, ≤ 15 m/s), `swellAmplitudeMeters` et `swellPeriodSeconds`
  (pilonnement sinusoïdal, creux toujours au-dessus de la mer, période de 4 à 30 s). Le
  pont reste horizontal ; sa pose et sa vitesse (`MovedDeck`) sont mises à jour à chaque
  sous-pas dans la configuration d'épisode et dans le sol JSBSim, qui calcule
  compression et frottement des roues relativement au pont. La phase de houle est tirée
  en dernier, seulement pour une étape avec houle. Guidage, observation, toucher, arrêt et
  distance de roulage utilisent la vitesse relative au pont ; Φ(s) est évalué avec la
  pose du pont de s (surcharge `AdvanceMission` avec potentiels précédents).
- Vers une gate de route, la consigne horizontale mène la trajectoire relative au pont
  d'au plus `MaximumGateLeadDegrees` (10°) pendant un virage, au lieu d'un saut de 90 à
  180°. Le coût `Direction` d'un virage reste ainsi sous `w (1 − cos 10°) / 2` par
  seconde : s'écraser n'est plus moins coûteux que tourner, ce qui l'était avec la
  consigne en saut (le T-6 piquait dans la mer au demi-tour du circuit d'attente).

## Glossaire

| Terme | Définition |
|---|---|
| along | Distance le long de la piste depuis le seuil, en mètres (négative avant le seuil) |
| cross | Écart latéral à l'axe, en mètres, positif à droite |
| height | Hauteur au-dessus du pont, en mètres |
| threshold (seuil) | Début de la piste, origine du repère piste (`along = 0`) |
| aim point | Point d'aboutissement du plan de descente : `thresholdHeightMeters / tan(glideDegrees)` ≈ 286 m |
| glide path | Plan de descente à `glideDegrees` passant à `thresholdHeightMeters` au-dessus du seuil |
| difficulty | Position [0, 1] sur l'échelle de départs (`training.startScale`) : niveaux d'approche, puis étapes ; 1 = la tâche complète |
| potential | Fonction Φ(s) d'un canal de shaping ; récompense γΦ(s') − Φ(s) |
| substep | Pas d'intégration JSBSim de `physicsDt` = 0,01 s |
| rollout | (1) phase au sol après le toucher ; (2) lot de `rolloutSteps` transitions PPO |
| termination | Fin absorbante (Stopped, Crash) : V(s') = 0 |
| truncation | Fin par limite (Timeout) : le critique bootstrappe sur V(s') |
| BEST | Politique (et checkpoint d'entraînement) de la meilleure campagne de validation, dans `checkpoints/best/` |
| gate | Condition de réussite d'une suite d'évaluation (`stopped.rate >= 0.92`) ; le but de la suite ajoute la tâche complète (`difficulty.mean >= 1`) |
| stage | Étape de `curriculum.json` : un niveau de l'échelle de départs et sa règle de promotion |

## Table des constantes

Les valeurs ci-dessous sont dans le code ; le scénario JSON fournit le reste.

| Nom | Valeur | Unité | Fichier | Justification |
|---|---|---|---|---|
| `FeetToMeters` | 0,3048 | m/ft | Core/flight_types.hpp | Pied international exact (JSBSim travaille en pieds) |
| `ObservationSize` | 35 | — | Core/flight_types.hpp | Nombre de slots `ObservationIndex` (contrat) |
| `ContinuousActions` | 5 | — | Core/flight_types.hpp | Profondeur, ailerons, direction, gaz, frein |
| `CentrelineLookaheadMeters` | 300 | m | Core/flight_guidance.hpp | Convergence douce vers l'axe près du point d'aboutissement |
| `InterceptLookaheadMeters` | 1200 | m | Core/flight_guidance.hpp | Interception de l'axe prolongé loin de la piste |
| `MaximumInterceptAngleDegrees` | 30 | ° | Core/flight_guidance.hpp | Angle maximal entre la route commandée et l'axe |
| `GateRadiusMeters` | 300 | m | Core/flight_guidance.hpp | Rayon de passage d'une gate de route |
| `GateCorridorMeters` | 600 | m | Core/flight_guidance.hpp | Demi-largeur du couloir de passage au-delà du plan d'une gate |
| `MaximumGates` | 8 | — | Core/flight_types.hpp | Capacité fixe d'une route (circuit, attente) |
| `MaximumPathAngleDegrees` | 6 | ° | Core/flight_guidance.cpp | Pente commandée maximale (deux fois un plan à 3°) |
| `MaximumContactSinkMps` | 0,5 | m/s | Core/flight_guidance.cpp | Taux de chute visé au contact (toucher doux) |
| `ContactSinkFractionOfLimit` | 0,5 | — | Core/flight_guidance.cpp | Marge sur la limite structurale de chute |
| `FlareSpeedReachedAlongMeters` | −2000 | m | Core/flight_guidance.cpp | Vitesse d'arrondi atteinte 2 km avant le seuil |
| `DecelerationLengthMeters` | 700 | m | Core/flight_guidance.cpp | Décélération smoothstep entre −2,7 km et −2 km |
| `ApproachSpeedStallFactor` | 1,3 | — | Core/flight_aircraft_performance.hpp | Réserve de décrochage 1,3 Vs |
| `T6Performance` | 5500 lb, 176 ft², CLmax 1,47, volets 30° | — | Core/flight_aircraft_performance.hpp | T-6 JSBSim ; `FGTrim` utilisable |
| `Pc7Performance` | 4443 lb, 178,7 ft², CLmax 1,747, volets 30° | — | Core/flight_aircraft_performance.hpp | PC-7 JSBSim ; trim par vol simulé (`FlyTrim`) |
| `SeaLevelDensity` | 1,225 | kg/m³ | Core/flight_aircraft_performance.hpp | Atmosphère standard au niveau de la mer |
| `VerticalSpeedErrorScaleMps` | 2 | m/s | Core/flight_reward.hpp | Saturation du potentiel `VerticalSpeed` |
| `AirspeedErrorScaleMps` | 10 | m/s | Core/flight_reward.hpp | Saturation du potentiel `Speed` en vol |
| `TouchdownZoneLengthMeters` | 900 | m | Core/flight_reward.hpp | Zone de toucher OACI |
| `MaximumSpeedPenaltyFraction` | 0,5 | — | Core/flight_reward.cpp | Perte maximale du `Touchdown` pour excès de vitesse |
| `DirectionCostScale` | 0,5 | — | Core/flight_reward.cpp | Ramène 1 − cos(angle) ∈ [0, 2] dans [0, 1] |
| `MovingDirectionMinimumSquaredLength` | 0,5 | — | Core/flight_reward.cpp | Distingue un vecteur unitaire du vecteur nul |
| `InitialWheelClearanceMeters` | 2,5 | m | Core/flight_spawn.cpp | Hauteur initiale d'un départ au roulage avant pose |
| `StrutCompressionMeters` | 0,001 | m | Simulator/flight_environment.cpp | Évite la frontière ambiguë hauteur = 0 |
| `KnotsToMetersPerSecond` | 1852/3600 | (m/s)/kt | Simulator/jsbsim_aircraft.cpp | Nœud international |
| `EarthSemiMajor` / `EarthSemiMinor` | 6378137 / 6356752,314245179 | m | Simulator/jsbsim_aircraft.cpp | Ellipsoïde WGS84 |
| `ContractVersion` | 8 | — | Core/flight_config.cpp | Version de la sémantique observation/action/récompense |

Les échelles d'observation sont listées dans la table des observations ci-dessous.

## Table des récompenses

Les poids appliqués par `ppokit-run` (entraînement, reprise, évaluation, lecture) sont ceux
du `task.json` du projet, leur seule source (valeurs entre parenthèses) : `ppokit-run` les
donne à l'environnement avant le premier pas et les écrit au démarrage d'un entraînement.
La section `reward.weights` du scénario, qui fait partie du schéma figé par le contrat, ne
donne que les poids du simulateur utilisé sans `ppokit-run` (tests du Core et du
simulateur) ; elle ne décide d'aucun entraînement.

| Canal | Type | Phase | Formule (non pondérée) | Saturation |
|---|---|---|---|---|
| Path (4) | potentiel | vol + sol | vol : `tol / (tol + d)`, `tol = pathTolerance` (1500 m), `d` = distance au point d'aboutissement puis écart latéral et hauteur au-delà ; avec des gates restantes, distance à la gate suivante + branches restantes + même distance depuis la dernière gate ; sol : 1 | ∈ (0, 1] |
| Direction (2,012) | coût continu | vol | `−dt × (1 − cos(angle vitesse/commande)) / 2` par sous-pas | ∈ [−dt, 0] |
| VerticalSpeed (2) | potentiel | vol | `−min(|vz − vz_cible| / 2 m/s, 1)` ; sol : 0 | ∈ [−1, 0] |
| Speed (2) | potentiel | vol + sol | vol : `−min(|CAS − cible| / 10 m/s, 1)` ; sol : `1 − min(v / flareSpeed, 1)` | vol [−1, 0], sol [0, 1] |
| Touchdown (5) | événement | premier contact sûr | zone × aire × (1 − (chute/max)²) × (1 − 0,5 × excès de vitesse) | ∈ [0, 1] |
| Stop (10) | événement | arrêt confirmé | facteur d'aire du point de toucher | ∈ [0, 1] |
| Crash (−5) | événement | tout crash | 1 | — |

Les potentiels contribuent γ_sub·Φ(s') − Φ(s) par sous-pas, actualisés par γ_sub^k dans
l'action ; un état absorbant a un potentiel nul ; un Timeout garde le sien, et une action
tronquée en cours reçoit la correction (γ − γ_sub^exécutés)·Φ(s).

## Table des observations

Toutes les valeurs sont dans [−1, 1]. `SignedLog(x, r, M) = sign(x)·log(1 + |x|/r) / log(1 + M/r)`.

| # | Nom | Grandeur | Normalisation |
|---|---|---|---|
| 0 | along | distance au seuil | SignedLog, r = 100 m, M = 20 km |
| 1 | cross | écart latéral | SignedLog, r = 10 m, M = 5 km |
| 2 | height | hauteur au-dessus du pont | SignedLog, r = 5 m, M = 2 km |
| 3 | glide_path_error | hauteur − plan de descente | SignedLog, r = 5 m, M = 500 m |
| 4 | runway_remaining | (longueur − along) / longueur | borné |
| 5–7 | velocity_forward/right/up | vitesse relative au pont, axes piste | / 80, / 20, / 10 m/s |
| 8 | airspeed_error | CAS − CAS cible | / 10 m/s |
| 9 | vertical_speed_error | vz − vz cible | / 5 m/s |
| 10–12 | roll_sin, roll_cos, pitch_sin | attitude | sinus / cosinus |
| 13–14 | heading_sin, heading_cos | cap relatif à la piste | sinus / cosinus |
| 15–17 | roll/pitch/yaw_rate | vitesses angulaires | / 0,5 rad/s |
| 18–20 | target_direction_body_* | direction commandée, axes avion | vecteur unitaire |
| 21–23 | velocity_direction_body_* | direction de la vitesse, axes avion | vecteur unitaire |
| 24 | weight_on_wheels | poids sur les roues | 0 ou 1 |
| 25 | rollout | phase de roulage (active le frein) | 0 ou 1 |
| 26 | stop_progress | temps arrêté / stoppedHoldSeconds | borné |
| 27 | elapsed | temps simulé / maxSeconds | borné |
| 28 | gear_position | extension du train (1 = sorti verrouillé) | déjà bornée |
| 29 | gear_commanded | sortie du train commandée (verrouillée, masque l'action train) | 0 ou 1 |
| 30–34 | filtered_* | commandes filtrées appliquées | déjà bornées |

## Reprendre le code

| Je veux… | Où | Invariants et tests qui protègent la zone |
|---|---|---|
| Changer un poids de récompense | `task.json` du projet (page Task du Studio, hors entraînement) | `ValidateReward` (un poids refusé arrête le run avant le premier pas), `reward_tests` ; les modèles restent chargeables, l'entraînement suivant écrit le changement |
| Changer une formule de récompense | `Core/flight_reward.cpp` | **Change le modèle** : nouvelle `ContractVersion`, `reward_tests`, `simulator_tests` (ActionLevelPotential) |
| Ajouter/retirer une observation | `Core/flight_observation.*` | **Change le contrat** : `ObservationSize`, checkpoint, `ContractVersion`, `core_tests` |
| Modifier le guidage | `Core/flight_guidance.cpp` | `core_tests` (AimPointOnRunway, ApproachDirection, FlareTrajectory), signature (mission) |
| Modifier les critères de crash | `Core/flight_landing.cpp`, `Core/flight_mission.cpp` (`Crashed`) | `core_tests` (Landing, CrashDiagnostics), `simulator_tests` |
| Modifier les départs | `Core/flight_spawn.cpp`, `training.startScale` du scénario | ordre des tirages aléatoires, `core_tests` (Spawns, CurriculumSpawns, EvaluationStratification) |
| Modifier le curriculum | `projects/<avion>/curriculum.json` | `PPOKitRepositoryProjectsTests` (un stage par niveau, promotion), `visualiser_tests` (stage appliqué, état), génération versionnée du T-6 à republier |
| Toucher à l'adaptateur JSBSim | `Simulator/jsbsim_aircraft.cpp` | conventions d'unités/repères/signes, `simulator_tests` |
| Modifier PPO ou le réseau | `projects/<avion>/training.json`, `network.json` | tests de PPOKit ; un réseau modifié ne reprend plus les checkpoints |
| Changer la correspondance action → commandes | `Core/flight_policy.hpp` | **Change le contrat** : `simulator_tests`, `task_layout_tests` |
| Changer l'affichage | `Visualiser/flight_visualiser.cpp` | lecture seule de la ligne de monde ; `visualiser_tests` (build desktop) |

