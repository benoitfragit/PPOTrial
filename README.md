# PPOTrial

Quatre mini-jeux en C++17 où des avions apprennent, par essais et erreurs, à voler, à se poser et à défendre une zone en équipe.
Un agent seul apprend avec l'algorithme PPO, une équipe avec MAPPO.

Le dépôt est la vitrine de [PPOStudio](https://benoitfragit.github.io/ppostudio-production/), l'outil qui entraîne ces agents, les
évalue et les montre. Des modèles déjà entraînés sont livrés avec chaque jeu : on peut les regarder jouer tout de suite.

| ![Un T-6 s'approche, se pose et s'arrête sur la piste](docs/images/flightcontrol3d/t6-landing.gif) | ![Trois Bleus contre trois Rouges dans Cloudbreak](docs/images/cloudbreak/copilot-3v3.gif) |
|---|---|
| **FlightControl3D** (3D) : un avion se pose et s'arrête sur une piste qui change de place à chaque partie. [Guide en anglais](docs/flightcontrol3d/README.md) | **Cloudbreak** (3D) : un réseau tient le manche, un autre donne ses consignes à l'équipe, face à des adversaires scriptés. [Guide en anglais](docs/cloudbreak/README.md) |
| ![Quatre Bleus défendent leur zone contre quatre Rouges](docs/images/bluedefense/blue-patrol.gif) | ![Un avion bleu contourne deux zones interdites et rejoint sa cible](docs/images/airspace/rlmission.gif) |
| **BlueDefense** (2D) : une équipe de 1 à 9 Bleus patrouille et protège un objectif. [Guide](docs/adapter-agent-blue.md) | **Airspace** (2D) : un avion doit rejoindre sa cible malgré un adversaire et des zones interdites. [Réglages](docs/configuration-guide.md) |

## Compiler et lancer

Il faut un PC 64 bits (x64), CMake 3.24 ou plus récent, Git et un accès à Internet pour la première configuration. Sous Windows, ajouter
Visual Studio 2022 avec le C++. Sous Linux, PPOStudio demande Ubuntu 22.04, Debian 12 ou plus récent, et g++ 11 ou plus récent.

### Windows

Une seule fois, à la racine du dépôt :

```powershell
cmake -S . -B build/release -G "Visual Studio 17 2022" -A x64
```

Ensuite, un double-clic suffit. Le lanceur compile ce qui a changé, met à jour [`install/release`](#le-dossier-installrelease), puis
ouvre le Studio :

| Lanceur | Ce qu'il ouvre |
|---|---|
| `Lancer_PPOKit_Studio.bat` | l'accueil du Studio, ou le projet donné en argument |
| `Lancer_FlightControl3D_Curriculum_Release.bat` | l'atterrissage du T-6 |
| `Lancer_FlightControl3D_PC7_Curriculum_Release.bat` | l'atterrissage du PC-7 |

### Linux

```sh
cmake --preset release
cmake --build --preset release -j 4
cmake --install build/release
```

La dernière commande remplit [`install/release`](#le-dossier-installrelease). Relancer les deux dernières après chaque modification du
dépôt. Pour ouvrir le Studio sur un jeu :

```sh
cd install/release
export PATH="$PWD/bin:$PATH"
ppokit-studio Examples/FlightControl3D/projects/T6
```

### Le dossier `install/release`

```text
install/release/
├── bin/                     le Studio, ppokit-run et la vue des jeux
├── Examples/                une copie de chaque projet, avec ses DLL
└── include/, lib/, share/   de quoi créer un jeu en C++ depuis le Studio
```

C'est là qu'on joue, qu'on entraîne et qu'on change les réglages : le dépôt, lui, ne bouge pas. Le dossier se suffit à lui-même : on peut
le déplacer.

- **Réinstaller ne fait rien perdre.** Les fichiers intacts suivent le dépôt ; ceux que vous avez changés, à la main, dans le Studio ou en
  entraînant, restent, et la commande les nomme.
- **Revenir à la version livrée** : supprimer le fichier, le dossier `checkpoints/` ou toute la copie du projet, puis réinstaller.
- **Garder un réglage dans Git** : recopier le fichier dans le projet du dépôt. Pour un modèle, y remplacer tout le dossier
  `checkpoints/` ([pourquoi](docs/models-and-projects.md#un-entraînement-écrit-dans-la-copie-installée)).

### La version de PPOStudio

La configuration télécharge PPOStudio dans `build/release/ppostudio` et vérifie son empreinte ; sa version est fixée dans
[cmake/PPOStudio.cmake](cmake/PPOStudio.cmake). Pour utiliser un PPOStudio déjà installé, ajouter `-DPPO_PPOSTUDIO_DIR=<dossier>` ; pour
prendre ses archives dans un dossier, `-DPPO_PPOSTUDIO_PACKAGES=<dossier>`.

## Les projets

Ce qui s'ouvre dans le Studio est un **projet** : un dossier avec les réglages, le réseau de neurones et les modèles d'un agent. Ses
sources sont dans le dépôt, sa copie prête à jouer est au même endroit dans `install/release`.

| Jeu | Projets |
|---|---|
| FlightControl3D | `Examples/FlightControl3D/projects/T6` et `PC7` |
| MultiAircraft | `Examples/MultiAircraft/projects/Fleet` : un seul réseau pour plusieurs avions. [Guide en anglais](docs/multiaircraft/README.md) |
| Cloudbreak | `Examples/Cloudbreak/projects/Cloudbreak` (l'équipe) et `CloudbreakPilot` (le pilote) |
| BlueDefense | `Examples/BlueDefense/projects/BluePatrol` |
| Airspace | `Examples/Airspace/projects/RLMission` et `RLSNA` |

Ils ont tous la même arborescence. **[Les projets : où trouver quoi](docs/projets.md)** dit quel fichier ouvrir pour changer un réglage,
une récompense, le réseau ou une règle du jeu.

## Regarder, évaluer, entraîner

Dans le Studio, tout se lance avec les boutons en haut à droite. Les commandes de toute la documentation se tapent dans
`install/release`, où les programmes sont dans `bin/` :

| Action | Studio | Commande |
|---|---|---|
| Regarder jouer le meilleur modèle | **Play** | `ppokit-run play --project <projet> --realtime` |
| Mesurer un modèle | **Evaluate** | `ppokit-run eval --project <projet>`, plus `--best` pour le meilleur |
| Continuer l'entraînement | **Train** | `ppokit-run train --project <projet>` |
| Repartir de zéro | **Launch settings…**, **Start** : **From scratch**, puis **Train** | `ppokit-run train --project <projet> --fresh` |

Pour mesurer les agents de Cloudbreak, il faut aussi donner l'étape : [voir ici](docs/projets.md#cloudbreak--deux-projets-côte-à-côte).

**Play** ouvre aussi la vue du jeu. En ligne de commande, il faut l'ouvrir d'abord ; par exemple, sous Linux :

```sh
ppokit-viewer --view Examples/FlightControl3D/projects/T6/runtime/flight_visualiser.so --port 47000 &
ppokit-run play --project Examples/FlightControl3D/projects/T6 --realtime
```

La vue et le port de chaque jeu sont [dans ce tableau](docs/projets.md#les-dll-de-runtime).

`train` écrit dans le dossier `checkpoints/` du projet installé, et une seule évaluation suffit souvent à y remplacer le meilleur modèle.
Pour retrouver les modèles livrés, supprimer ce dossier et réinstaller. Les entraînements livrés ne se reprennent pas tous de la même
façon : [le tableau des sept projets](docs/projets.md#les-sept-projets) dit comment.

## Tests

```sh
cmake --preset tests
cmake --build --preset tests -j 4
ctest --preset tests
```

`ctest --preset tests -L Cloudbreak` ne lance que les tests d'un exemple. Le préréglage `debug` compile et teste dans `build/debug`.

Les tests vérifient les règles du jeu, les observations, les récompenses et le chargement des modèles livrés. Ils ne disent pas si un
agent joue bien : cela se mesure avec `eval`, sur des graines que l'entraînement ne voit pas.

## Documentation

- [Index de la documentation](docs/README.md) : chaque page en une ligne.
- [AGENTS.md](AGENTS.md) : les règles à suivre pour modifier le code.

## Licence

**Tous droits réservés.** Ce dépôt se lit, mais ne s'utilise pas, ne se copie pas et ne se redistribue pas sans l'accord écrit de
l'auteur, même sans but commercial : voir [LICENSE](LICENSE). Pour demander une autorisation,
[ouvrez une issue](https://github.com/benoitfragit/PPOTrial/issues/new). Les données de tiers gardent leur licence :
[THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
