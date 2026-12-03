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
| M1 | Math3D, World3D, Aircraft3D, ObsNorm, configurations validées | à faire | |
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

## Construire et lancer (état M0)

```
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_CLOUDBREAK=ON
cmake --build build/release --target ppokit-run ppokit_graph_network cloudbreak_environment
build/release/PPOKit/ppokit-run train --project Examples/Cloudbreak/projects/Cloudbreak --updates 2
```

À ce jalon l'environnement est encore la tâche du squelette `ppokit-new` (un point qui
rejoint une cible) : il sert à vérifier la chaîne projet, DLL et `ppokit-run`.
