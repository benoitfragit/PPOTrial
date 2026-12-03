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
| M3 | Game, rewards et stages du bloc A, suites d'évaluation | à faire | |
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

## Carte des modules (état M2)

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
  Environment/  la DLL pour ppokit-run : seul assembleur (reset, pas, fins, métriques, état sauvé)
  projects/Cloudbreak/   le projet PPOKit : task.json (contrat cloudbreak@1), network.json,
                         training.json, curriculum.json, config/, aircraft/
```

Dépendances dans un seul sens : Shared ← Game ← Observation ← Environment. Le Game ne connaît
ni observation ni reward ; l'observation ne connaît pas les rewards.

Repère monde : plan tangent (nord, est, haut) en mètres, origine au centre de l'arène, au
sol. Repère avion : (avant, droite, haut). Le camp rouge est l'image du camp bleu par un
demi-tour autour de l'axe vertical passant par l'origine ; un Rouge observe exactement ce
qu'observe un Bleu dans le jeu retourné (testé valeur par valeur).

Contrat `cloudbreak@1` : 382 valeurs d'observation par avion (vol 20, soi 7, patrouille 21,
canon 1, horloge 1, équipe 2, équipiers 8 × 10, ennemis 10 × 11, objectifs 2 × 6, lidar
8 × 16), 6 actions (tangage, roulis, lacet, puissance en gaussien ; `fire` et `engage` en
Bernoulli, `engage` active seulement si `engage_available`), 21 canaux de reward. Tout existe
dès le premier stage ; ce qu'un stage n'a pas est masqué.

## Construire et lancer (état M2)

```
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_CLOUDBREAK=ON
cmake --build build/release --target ppokit-run ppokit_graph_network cloudbreak_environment
build/release/PPOKit/ppokit-run train --project Examples/Cloudbreak/projects/Cloudbreak --updates 2
```

À ce jalon un Bleu vole dans l'arène (stage `1v0-fly`), observe et agit, sans reward encore :
la chaîne projet, DLL, réseau et `ppokit-run` est complète. Tests de l'exemple :
`ctest --test-dir build/release -R "Shared|Cloudbreak"`.
