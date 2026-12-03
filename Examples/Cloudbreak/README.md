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
| M2 | `task.json` `cloudbreak@1`, observation par camp, `network.json` | à faire | |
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

## Carte des modules (état M1)

```
Examples/Shared/            briques 3D sans RL ni PPOKit
  Math3D      vecteurs, attitude, matrice de rotation, demi-tour entre les camps
  ObsNorm     (x - min) / (max - min) et saturation douce, sans clamp dur
  World3D     camps, arène, zones cylindriques, objectifs au sol, requêtes de rayons
  Aircraft3D  un avion JSBSim : seul endroit qui parle à JSBSim (pieds, NED, géodésie)
  Sensors3D   lidar 3D azimut x site sur une scène World3D
Examples/Cloudbreak/
  Game/       réglages validés (arena.json, aircraft/*.json), hippodrome et validation d'un tour
  projects/Cloudbreak/   le projet PPOKit et ses configurations
```

Repère monde : plan tangent (nord, est, haut) en mètres, origine au centre de l'arène, au
sol. Repère avion : (avant, droite, haut). Le camp rouge est l'image du camp bleu par un
demi-tour autour de l'axe vertical passant par l'origine.

## Construire et lancer (état M1)

```
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_CLOUDBREAK=ON
cmake --build build/release --target ppokit-run ppokit_graph_network cloudbreak_environment
build/release/PPOKit/ppokit-run train --project Examples/Cloudbreak/projects/Cloudbreak --updates 2
```

À ce jalon l'environnement est encore la tâche du squelette `ppokit-new` (un point qui
rejoint une cible) : il sert à vérifier la chaîne projet, DLL et `ppokit-run`. Les briques
et les réglages sont testés seuls : `ctest --test-dir build/release -R "Shared|Cloudbreak"`.
