# PPOKit — état courant

Mise à jour : 2 décembre 2026, après le nettoyage de cohérence qui a suivi la PR #118.

Ce fichier dit où en est PPOKit, en peu de lignes. Le journal daté de la consolidation
(PR #105 et #118 : ce qui a été fait, lot par lot, et pourquoi) est dans
[`docs/audits/ppokit-consolidation-2026-11.md`](../docs/audits/ppokit-consolidation-2026-11.md).
Le rangement des modèles est décrit dans
[`docs/models-and-projects.md`](../docs/models-and-projects.md).

## Ce qui est en place

- **Un seul runner.** RLMission, RLSNA, BluePatrol, T6 et PC7 déclarent le learner commun
  `ppokit_graph_network` et sont entraînés, évalués et joués par `ppokit-run`, depuis le
  Studio, la ligne de commande ou la CI. `ppokit-new` génère une DLL d'environnement et un
  projet consommé par `ppokit-run`, sans exécutable PPO propre.
- **Deux modèles versionnés par projet.** Le LATEST (`latest/training.ppokit` et
  `latest/policy.ppokit`) est ce qu'un entraînement reprend et écrase ; le BEST (`best/`,
  politique et checkpoint d'entraînement) est remplacé par une meilleure évaluation.
  L'inférence joue le BEST s'il existe, sinon le LATEST. BluePatrol range les siens sous
  `checkpoints/shared/`, les autres projets sous `checkpoints/`.
- **Une génération publiée d'un bloc.** Learner, politique, état d'environnement, état de
  curriculum et poids de récompense sont publiés ensemble (`generation.json`,
  `ppokit.generation/2`). `--fresh`, `--resume`, Pause, Resume et Stop passent par ce même
  chemin.
- **Un seul curriculum par projet.** `CurriculumEngine` est l'unique machine d'état
  (promotion par épisodes, par évaluation indépendante ou par budget d'updates,
  répétitions déterministes, état versionné lié à la configuration). Le projet déclare son
  fichier de curriculum ; les workflows Blue en sont des clients (`common_plan.py` traduit
  les profils en configuration, sans décision au runtime).
- **Un BEST par gate.** Sous curriculum, le BEST suit la gate en cours d'apprentissage ; le
  BEST de chaque gate quittée est conservé entier dans `best/stages/<gate>/`. Le workflow
  de validation d'inférence lit ces dossiers.
- **Un seul protocole de contrôle.** Le Studio supervise `ppokit-run` par la session UDP
  `udp/1` : pause, reprise, arrêt avec sauvegarde, poids de récompense appliqués à la
  frontière d'update, environnement observé. Le journal `metrics.jsonl` reste l'historique
  du run ; le Studio le relit sur disque.
- **Un format par fichier.** Checkpoints `ppokit.artifact/1` (avec `semantic_v1` pour les
  graphes), manifestes de BEST `ppokit.best/2`, générations `ppokit.generation/2`. Aucun
  format antérieur n'est lu.
- **Éditeur de réseau générique.** RLMission et RLSNA l'utilisent pour leurs graphes acteur
  et critique ; un changement structurel rend explicitement incompatible un checkpoint
  existant, un graphe inchangé conserve son empreinte.

## Retiré par le nettoyage de cohérence (2 décembre)

- Le contrôle par fichiers (demande d'arrêt et boîte aux lettres des poids écrites à côté
  du journal) et le canal TCP annoncé par `live.json` (`LiveServer`, `LiveClient`,
  `LiveControl`), qu'aucun runner n'ouvrait plus.
- La lecture des manifestes de BEST et de génération des schémas précédents, et la
  commande de migration des en-têtes de checkpoints avec son test.
- L'ancien rôle de production dans la CI et le `.gitignore`, la trace de conversion de
  BluePatrol, les CSV de comparaison de l'audit d'intégration.
- Le LATEST de BluePatrol s'appelle `training.ppokit`, comme dans les autres projets
  (octets inchangés).

## Limites connues

- Un artefact CI BluePatrol antérieur au renommage du LATEST n'est plus reprenable par
  les workflows : repartir d'un run postérieur, ou de zéro.
- Chaque agent garde deux descriptions de son réseau : celle compilée ou lue par l'agent
  du simulateur (`Agents/*/graph.json`, `graph_blocks.json`) et celle du projet
  (`network.json`). Les réunir touche le contrôleur rouge RLMission : non fait.
- Les visualiseurs Airspace et BlueDefense dupliquent quelques fonctions de tracé, et les
  tests de PPOKit leurs aides (`Check`) : mise en commun non faite.

## Limite intentionnelle

Les budgets `max_seconds` sont des limites de client par invocation ; ils n'entrent pas
dans la décision mathématique de promotion et ne prétendent pas mesurer une convergence.
La qualification d'un modèle reste une évaluation indépendante multi-seed.
