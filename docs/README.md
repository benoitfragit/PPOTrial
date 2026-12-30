# Documentation PPOTrial

Ce dossier rassemble la documentation courante et les sources Doxygen. Git
conserve l'historique des documents remplacés.

Le dépôt présente quatre démonstrateurs : **RLMission**, PPO en 2D ; **Blue
MAPPO**, MA-PPO en 2D ; **FlightControl3D**, PPO en 3D ; et **Cloudbreak**, un
pilote PPO et un copilote MAPPO en 3D.

## Guides illustrés (en anglais)

- [FlightControl3D](flightcontrol3d/README.md): how a PPO agent learns to land, why each choice was made, results and
  videos. [Reference](flightcontrol3d/reference.md): every file, port and setting.
- [Cloudbreak](cloudbreak/README.md): the game and how the two agents share the work.
  - [The pilot](cloudbreak/pilot.md): PPO, hands on the stick.
  - [The copilot](cloudbreak/copilot.md): MAPPO, the head of the team.
  - [Build its network in Studio](cloudbreak/build-the-network.md): the same network, drawn with the mouse.
  - [Training and running it](cloudbreak/training.md)

## Commencer ici

- **[Les projets : où trouver quoi](projets.md)** : arborescence, réglages, DLL, modèles, commandes
- [Architecture visuelle des réseaux Blue](architecture/blue-network-architecture.md)
- [Adapter l'agent Blue](adapter-agent-blue.md) : entrées, sorties, réseaux,
  rewards, configuration et points d'entrée du code
- [Configurer PPOTrial](configuration-guide.md)
- [Lancer BlueDefense](blue-defense-example.md)

## Architecture et contrats

- [MAPPO à effectifs variables](mappo-variable-teams.md)
- [Séquenceur de patrouille à dix waypoints](architecture/blue-patrol-waypoint-sequencer.md)
- [Curriculum MAPPO V3 et observation V10](blue-mappo-v3.md)
- [Conception PPOKit : framework commun aux trois exemples, backend rl_tools, codegen et studio](architecture/ppokit-framework-design.md)
- [Projets, agents et modèles : qui possède quoi](models-and-projects.md)
- [Contrats génériques des agents](agent-contracts.md)
- [Noyau RL générique](generic-rl-core.md)
- [Entités partagées du monde](shared-world-entities.md)

## Exploitation

- [Entraînement MAPPO distant](remote-mappo-training.md)

## Référence Doxygen

Les sources de la documentation Doxygen sont dans [`doxygen/`](doxygen/).
La sortie HTML locale `generated/` n'est pas versionnée. Depuis la racine du
dépôt, elle se régénère avec :

```powershell
tools/generatedoc.ps1 -NoOpen
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
