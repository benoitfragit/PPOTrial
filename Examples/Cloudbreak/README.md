# Cloudbreak

Jeu vidéo 3D arcade d'avions, sur une dynamique JSBSim, entièrement piloté par PPOKit
(`ppokit-run`, `ppokit-studio`, `ppokit-viewer`). Une équipe de Bleus apprise en MAPPO
affronte des Rouges scriptés, puis, au dernier bloc du curriculum, le BEST bleu figé
(self-play), de 1v0 jusqu'à 9v9. C'est uniquement de la simulation de jeu, pour apprendre
PPO et MAPPO : aucun matériel réel, aucune donnée réelle.

Le cahier des charges est le prompt `claude/cloudbreak-prompt.md` du projet (version du
3 décembre 2026, relevée sur `master` au commit `309810d`).

## Avancement

| Jalon | Contenu | État | Vérifié |
|---|---|---|---|
| M0 | Squelette `ppokit-new`, CMake, JSBSim épinglé | fait | Release Linux : `ppokit-run train --updates 2` puis `play --episodes 1` sur une copie du projet |
| M1 | Math3D, ObsNorm, World3D, Aircraft3D, Sensors3D (lidar), hippodrome, configurations validées | fait | Debug et Release Linux, CTest entier (106 tests) : repère et signes, saturation douce, rayons, trim JSBSim tenu, reset identique bit à bit, erreurs de configuration nommant le champ, tour validé par portes |
| M2 | `task.json` `cloudbreak@1`, état du jeu, règles (patrouilles, wedge, mode engagé, succession, collisions, limites, tours), observation par camp, `network.json`, environnement sans rewards | fait | Debug et Release Linux, CTest entier (109 tests) : repère avion, symétrie des camps valeur par valeur, masques (P = 1, équipier perdu, sans ennemi), valeurs finies et bornées, même graine = même épisode bit à bit ; `ppokit-run train --updates 2` sur une copie |
| M3 | Rewards (un canal = une fonction des états avant et après le pas), stages du bloc A (`1v0-fly`, `1v0-patrol`, `2v0`, `3v0`), suite `validation`, smokes sous `ppokit-run`, `play` et `eval` à un stage choisi | fait | Debug et Release Linux, CTest entier (115 tests) : un test par canal, cohérence des rewards, checkpoints identiques avec 1 et 2 threads, reprise, évaluation, inférence, smoke de chaque stage ; TSan (2 environnements, 2 threads, 3v0) sans alerte ; smoke local : `1v0-fly` appris et promu en 15 updates |
| M4 | Visualiser 3D, trois caméras, replays génériques | à faire | |
| M5 | Workflow CI (smoke et entraînement reprenable) | à faire | |
| M6 | Ballistics, `RangeTable`, Combat, Lidar3D, `ScriptedPilot`, stages B | à faire | |
| M7 | Objectif au tir, `ZoneHazard`, types de Rouges, arène variable, stages C à E | à faire | |
| M8 | Self-play : `FrozenPolicyPilot`, objectif par camp, stages F | à faire | |

Non vérifié à ce stade : build Windows (MSVC), ouverture dans `ppokit-studio`,
`ppokit-viewer` (ces deux programmes ne se construisent que sous Windows dans ce dépôt).

## Journal des décisions

Choix pris sans validation, à relire (règle du §1 du prompt : valeur par défaut du §16, sinon
l'option la plus simple et réversible).

| # | Jalon | Décision | Raison |
|---|---|---|---|
| 1 | M0 | Option CMake `PPO_BUILD_CLOUDBREAK` (défaut : comme `PPO_BUILD_DESKTOP`), ajoutée à la racine comme `PPO_BUILD_FLIGHT_CONTROL` | Les builds existants (tests cœur sans JSBSim) ne changent pas ; Cloudbreak se construit avec ou sans le bureau |
| 2 | M0 | Poids dans `checkpoints/latest/` et `checkpoints/best/`, comme le T6 (`project.json` `"checkpoints"`) | `docs/models-and-projects.md` ; le squelette de `ppokit-new` écrit à plat dans `checkpoints/` |
| 3 | M0 | `checkpoints/best/stages/`, `checkpoints/opponent/` et `checkpoints/replays/` ignorés par Git dans le projet | §10 du prompt : seuls un LATEST et un BEST sont versionnés |
| 4 | M1 | Math3D porte une matrice de rotation, pas de quaternion | Aucun utilisateur : les angles sont observés en sin/cos (§6 du prompt, « ou ») ; pas d'abstraction sans second utilisateur |
| 5 | M1 | World3D n'a pas de grille spatiale | Capacités bornées (19 avions, 8 zones) : les requêtes parcourent tout ; une grille serait une abstraction sans besoin mesuré |
| 6 | M1 | Le lidar (Sensors3D) arrive dès M1 au lieu de M6 | Il fait partie du contrat d'observation de M2, son premier usage réel |
| 7 | M1 | Le trim de vol stabilisé est enregistré dans `aircraft/<nom>.json` ; il est trouvé par un vol en boucle fermée (`FlyLevelTrim`), jamais cherché pendant un épisode | `FGTrim` de JSBSim ne sait pas trimmer un turbopropulseur (constat déjà fait par FlightControl3D) ; un test vérifie que le trim enregistré tient le palier |
| 8 | M1 | Conventions de pilotage d'`Aircraft3D` : tangage + = nez haut, roulis + = aile droite basse, lacet + = nez à droite ; la conversion vers les signes de JSBSim est dans `Aircraft3D` seul | Une seule interface de commande lisible ; testée sur le T-6 et le PC-7 |
| 9 | M1 | Chaque reset repart de conditions initiales JSBSim vierges (`InitializeIC`) | Sans cela JSBSim déduit un vent résiduel de l'épisode précédent : le même départ différait au dernier bit, ce qui casse « même graine = même épisode » |
| 10 | M1 | Le chargement des modèles JSBSim est sérialisé par un verrou de processus | §16 : chargement des XML sérialisé ; les pas et les resets ne prennent aucun verrou |
| 11 | M1 | Le PC-7 de JSBSim plafonne vers 99 m/s à 1500 m (T-6 : 154 m/s) | Constat mesuré ; le PC-7 servira de type de Rouge plus lent (M7) |
| 12 | M2 | Le rôle (leader, équipier) est un champ du groupe d'observation `patrol` ; le critique centralisé passe par `team_critic` de `network.json` (ligne propre, moyenne et maximum de l'équipe, fractions), comme BluePatrol | Le schéma `ppokit.task/1` de `master` n'a ni `roles` ni `critic.perAgent` (le §5 du document de conception est historique) |
| 13 | M2 | L'action nulle tient le palier trimé : tangage = trim + action, puissance 0 = gaz du trim, ±1 = plein gaz ou ralenti ; filtre du premier ordre de 0,2 s ; lacet limité à 50 % | Une politique neuve vole déjà ; mêmes idées que la référence d'action de FlightControl3D |
| 14 | M2 | Champs ajoutés à l'observation pour pouvoir tenir l'hippodrome et le wedge : écart et direction de vol de l'hippodrome, progression du tour, place à tenir dans le wedge ; pour chaque équipier, « même patrouille » et « leader » | Le §6 du prompt liste « position relative de l'hippodrome » sans le détail ; sans ces champs le leader ne connaît pas le sens du tour ni l'équipier sa place |
| 15 | M2 | `gun.nose_range` : portée maximale de mon canon dans l'axe du nez, rapportée à une portée de référence (rempli en M6) | « P dans l'axe du nez » n'a pas de distance d ; c'est la lecture la plus simple |
| 16 | M2 | Sans stage appliqué par `ppokit-run`, l'environnement joue `default_stage` de `config/arena.json` | Il faut un stage quand le curriculum est coupé ; valeur réglable sans recompiler |
| 17 | M2 | La section `world` de `task.json` est déclarée dès M2 et remplie en M4 avec le visualiser | Le contrat des tailles est fixé une fois ; premier usage réel en M4 |
| 18 | M2 | Le temps d'un épisode est un nombre de pas (multiplié par 0,1 s), pas une somme | Une somme de 0,1 dérive : la limite de 5 s tombait un pas trop tard |
| 19 | M2 | Les tirages utilisent `UniformDraw` (mt19937 divisé par 2^32), pas `std::uniform_real_distribution` | Même épisode sous MSVC et GCC pour une même graine |
| 20 | M3 | Un Bleu reçoit les rewards d'un pas s'il a agi dans ce pas (vivant avant le pas) ; les canaux d'équipe vont à ces Bleus-là | « Bleus vivants » du §8 : au pas où le dernier Bleu tombe, il reçoit sa perte et la défaite |
| 21 | M3 | `ControlEffort` vaut −min(‖Δu‖², 1) par seconde | Le §8 demande à la fois « −‖Δu‖² » et une valeur dans [−1, 0] |
| 22 | M3 | Au stage `1v0-fly` (sans mission) les canaux de patrouille (`PatrolTracking`, `LapCompleted`, `FormationKeeping`) sont éteints et `Timeout` ne pénalise pas la limite de temps | « Le stage `1v0-fly` n'a pas de mission : il se juge sur la tenue du vol » ; tenir 60 s est le but |
| 23 | M3 | Une perte par modèle de vol non fini compte comme une sortie d'arène (`OutOfArena`) | Cas pathologique sans cause propre dans la liste des métriques |
| 24 | M3 | `config/rewards.json` porte le γ des potentiels ; un test vérifie qu'il est celui de `training.json` | L'environnement ne lit pas `training.json` ; un seul γ doit servir aux deux |
| 25 | M3 | Extension générique de `ppokit-run` : `play` et `eval` acceptent `--curriculum-stage NOM` (lu dans le curriculum du projet, appliqué par-dessus l'état sauvegardé) ; testé dans `PPOKitRunTests`, sans effet sans l'option | §16 : `play` et `eval` refusaient l'option |
| 26 | M3 | Promotion de `1v0-fly` sur une fenêtre de 40 épisodes d'entraînement (`flight_held` ≥ 0,8) ; des stages suivants par la suite `validation` (`success.rate` ≥ 0,75, 10 graines) | §9 du prompt ; seuils à confirmer à la calibration |
| 27 | M3 | Chaque stage du `curriculum.json` a son smoke CTest, généré depuis le fichier (`Cloudbreak_stage_smoke_<stage>`) | §14 : « un smoke passe à chaque stage » ; un stage ajouté est couvert sans rien écrire |
| 28 | M3 | **À relire avant le long entraînement** : avec γ = 0,995 à 10 Hz l'horizon est d'environ 20 s, alors qu'un tour d'hippodrome dure environ 2 min. `LapCompleted` et `MissionOutcome` ne se voient donc qu'en fin de tour, et les potentiels (`PatrolTracking`) ne poussent pas à avancer le long de la piste | Constat de conception, pas un bug : le test « le comportement attendu rapporte plus » n'est vrai en retour actualisé qu'une fois le tour à portée d'horizon. Pistes, sans décision prise : γ plus proche de 1 (le T6 est à 0,999), ou un signal de progression à valider par Benoît (aucun canal n'a été ajouté) |

## Carte des modules (état M3)

```
Examples/Shared/            briques 3D sans RL ni PPOKit
  Math3D      vecteurs, attitude, matrice de rotation, demi-tour entre les camps
  ObsNorm     (x - min) / (max - min) et saturation douce, sans clamp dur
  World3D     camps, arène, zones cylindriques, objectifs au sol, requêtes de rayons
  Aircraft3D  un avion JSBSim : seul endroit qui parle à JSBSim (pieds, NED, géodésie)
  Sensors3D   lidar 3D azimut x site sur une scène World3D
Examples/Cloudbreak/
  Game/         réglages validés, hippodrome, état (données simples), règles (fonctions de
                l'état), Game (avions JSBSim + règles dans l'ordre), payload d'un stage
  Observation/  les groupes de task.json du point de vue d'un camp
  Rewards/      un canal = une fonction (état avant, état après, réglages)
  Environment/  la DLL pour ppokit-run : seul assembleur (reset, pas, fins, rewards par canal,
                métriques, état sauvé)
  Tools/        cloudbreak_benchmark : pas par seconde de l'environnement
  projects/Cloudbreak/   le projet PPOKit : task.json (contrat cloudbreak@1), network.json,
                         training.json, curriculum.json, eval/, config/, aircraft/
```

Dépendances dans un seul sens : Shared ← Game ← (Observation, Rewards) ← Environment. Le Game
ne connaît ni observation ni reward ; l'observation et les rewards s'ignorent.

Repère monde : plan tangent (nord, est, haut) en mètres, origine au centre de l'arène, au
sol. Repère avion : (avant, droite, haut). Le camp rouge est l'image du camp bleu par un
demi-tour autour de l'axe vertical passant par l'origine ; un Rouge observe exactement ce
qu'observe un Bleu dans le jeu retourné (testé valeur par valeur).

Contrat `cloudbreak@1` : 382 valeurs d'observation par avion (vol 20, soi 7, patrouille 21,
canon 1, horloge 1, équipe 2, équipiers 8 × 10, ennemis 10 × 11, objectifs 2 × 6, lidar
8 × 16), 6 actions (tangage, roulis, lacet, puissance en gaussien ; `fire` et `engage` en
Bernoulli, `engage` active seulement si `engage_available`), 21 canaux de reward. Tout existe
dès le premier stage ; ce qu'un stage n'a pas est masqué.

## Prise en main

```
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_CLOUDBREAK=ON
cmake --build build/release --target ppokit-run ppokit_graph_network cloudbreak_environment
build/release/PPOKit/ppokit-run train --project Examples/Cloudbreak/projects/Cloudbreak
build/release/PPOKit/ppokit-run eval  --project Examples/Cloudbreak/projects/Cloudbreak
build/release/PPOKit/ppokit-run play  --project Examples/Cloudbreak/projects/Cloudbreak --curriculum-stage 3v0
```

`train` suit `curriculum.json` (bloc A à ce jalon : `1v0-fly`, `1v0-patrol`, `2v0`, `3v0`) et
écrit le LATEST dans `checkpoints/latest/` ; `--threads auto|N` règle la collecte. `play` et
`eval` jouent le stage où en est l'entraînement, ou celui nommé par `--curriculum-stage`.
Sous Windows, les mêmes commandes avec le build bureau (`build/release`), ou depuis
`ppokit-studio` en ouvrant `Examples/Cloudbreak/projects/Cloudbreak`.

### Smoke d'un stage

Un stage se vérifie sur une copie du projet, avec un petit rollout, sans toucher aux poids
du dépôt. CTest le fait pour chaque stage de `curriculum.json` :

```
ctest --test-dir build/release -R "Cloudbreak_stage_smoke|Cloudbreak_train_smoke" --output-on-failure
```

À la main : copier le projet, réduire `rollout_steps` dans `training.json`, puis
`ppokit-run train --project <copie> --fresh --curriculum-stage <stage> --one-curriculum-stage --updates 2`,
suivi de `ppokit-run train --project <copie> --resume --updates 1`.

### Mesures (conteneur Linux à 2 cœurs, Release)

`cloudbreak_benchmark --project <projet> --blue N --threads T` : pas de décision par seconde
du travail de l'environnement (snapshot, pas de jeu à 120 Hz, observations, rewards).

| Équipe | 1 thread | 2 threads (total) | Par environnement, en temps réel |
|---|---|---|---|
| 1v0 | 14 500 pas/s | 26 200 pas/s | × 1 450 |
| 3v0 | 6 500 pas/s | — | × 650 |
| 9v0 | 1 650 pas/s | 3 480 pas/s | × 165 |

Smoke local du premier stage (`training.json` du dépôt, 2 threads) : `1v0-fly` passe de
−19,6 à +1,8 de retour moyen et est promu à l'update 15 (environ 90 s).

Tests de l'exemple : `ctest --test-dir build/release -R "Shared|Cloudbreak"`.
