# Documentation de PPOTrial

Pour compiler et lancer un jeu, lire d'abord le [README du dépôt](../README.md).

## Pour tous les jeux

| Page | Ce qu'on y trouve |
|---|---|
| [Les projets : où trouver quoi](projets.md) | quel fichier ouvrir pour changer un réglage, une récompense, le réseau ou une règle ; les commandes ; les DLL et les vues |
| [Les modèles : LATEST, BEST et leur origine](models-and-projects.md) | qui écrit et qui lit chaque modèle, comment reprendre un entraînement, d'où viennent les modèles livrés |

## Jeu par jeu

| Jeu | Page | Ce qu'on y trouve |
|---|---|---|
| FlightControl3D | [Guide](flightcontrol3d/README.md) (en anglais) | comment un avion apprend à se poser, et pourquoi chaque choix a été fait |
| | [Référence](flightcontrol3d/reference.md) (en anglais) | les fichiers, les observations, les récompenses, le curriculum et l'entraînement sur GitHub |
| Cloudbreak | [Présentation](cloudbreak/README.md) (en anglais) | les règles du jeu, les adversaires, le code, les outils et les tests |
| | [Le pilote](cloudbreak/pilot.md) (en anglais) | l'agent qui tient le manche, entraîné avec PPO |
| | [Le copilote](cloudbreak/copilot.md) (en anglais) | l'agent qui dirige l'équipe, entraîné avec MAPPO |
| | [Construire son réseau](cloudbreak/build-the-network.md) (en anglais) | le réseau du copilote, dessiné bloc par bloc dans le Studio |
| | [Entraînement](cloudbreak/training.md) (en anglais) | le curriculum, l'entraînement sur GitHub et les mesures de référence |
| | [Journal des décisions](cloudbreak/journal.md) | les 187 décisions numérotées que cite le code |
| BlueDefense | [Adapter l'agent Blue](adapter-agent-blue.md) | ce que voit et commande une équipe, ses réseaux, ses récompenses, et quels fichiers changer |
| | [Entraînement sur GitHub](remote-mappo-training.md) (en anglais) | les workflows de BluePatrol, ce qu'ils produisent et leurs limites |
| Airspace et BlueDefense | [Régler les exemples 2D](configuration-guide.md) | la scène, les avions, les zones et les réglages communs |

## Le reste

| Page | Ce qu'on y trouve |
|---|---|
| [AGENTS.md](../AGENTS.md) (en anglais) | les règles à suivre pour modifier le code |
| [THIRD_PARTY_ASSETS.md](../THIRD_PARTY_ASSETS.md) (en anglais) | les bibliothèques et les modèles d'avion faits par d'autres, avec leur licence |
| [L'ancien rangement](ancien-rangement.md) | où sont passés les fichiers et les réglages d'avant la réorganisation |

## La référence du code

Sous Windows, `generatedoc.bat` fabrique avec [Doxygen](https://www.doxygen.nl/) un site qui décrit chaque classe et chaque fonction,
puis l'ouvre. Il est écrit dans `docs/generated/`, que Git ignore. Doxygen doit être installé ; Graphviz ajoute les schémas.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
