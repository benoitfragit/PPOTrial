# PPOKit — journal de la consolidation (novembre – 2 décembre 2026)

> Journal daté de la mutualisation PPOKit : branche `design/ppokit-framework` (PR #105,
> mergée le 30 novembre 2026), puis lot 10 (PR #118, 2 décembre). Il était tenu dans
> `PPOKit/PROGRESS.md` et y a été remplacé par un état courant court. Il décrit ce qui a
> été fait à chaque étape, avec les noms de l'époque (`prod`, `eval`, `initial_training`,
> `latest.ppokit`, libtorch, `FlightControlHeadless`…) : ce sont des faits d'historique,
> pas l'état du dépôt. L'état courant est dans [`PPOKit/PROGRESS.md`](../../PPOKit/PROGRESS.md)
> et [`docs/models-and-projects.md`](../models-and-projects.md).

Dernière mise à jour du journal : 2 décembre 2026.

## Le BEST suit la gate du curriculum, un BEST conservé par gate (30 novembre)

Constat sur le run CI BlueAgent `46305806907` (1v0 → 4v4 depuis zéro, 4 h, 1878 updates,
gates 1v0, 2v0, 1v1 et 2v1 franchies) : le dernier « new BEST » datait de l'update 130. La
suite classe par `score.mean`, le score de 1v0 (97,66) n'est plus jamais atteint aux gates
suivantes : le BEST restait une politique 1v0 alors que le LATEST apprenait 2v2. Sur
l'ancien master, il y avait un champion par gate (`champion_checkpoints.py`).

- `eval::EvaluationReport::curriculum` : la gate (position dans le plan, nom) où la
  campagne a été jouée, écrite dans le rapport (`"curriculum"`) donc dans le manifeste du
  BEST. Absente sans curriculum : les rapports existants sont inchangés à l'octet.
- `eval::RanksAbove` : la gate passe avant les critères `"best"`. Gate ultérieure : au-dessus ;
  gate antérieure : jamais ; même gate : les critères. Un candidat du curriculum reprend un
  BEST sans gate ; un candidat sans gate est classé par les critères seuls.
- `eval::OfferBest` : quand le BEST change de gate, le BEST de la gate quittée est d'abord
  copié entier et vérifié dans `best/stages/<gate>/` (`StageBestDirectory`, `ReadStageBest`).
  Si la copie échoue, le BEST n'est pas remplacé. `BestRunFiles` rend ce dossier : `--fresh`
  l'archive.
- Tests : `PPOKitEvaluationTests` (règles de classement), `PPOKitBestStoreTests`
  (`BestOfEachStage`), `PPOKitRunTests` (`BestFollowsTheCurriculumStage` : entraînement réel
  sur deux gates, BEST imbattable de la première gate remplacé à la seconde, conservé dans
  `best/stages/first`, archivé par `--fresh`).
- Non fait : pas d'option `ppokit-run play --stage` ; un BEST de gate se joue par
  `--policy checkpoints/.../best/stages/<gate>/policy.ppokit`. L'artefact du run
  `46305806907` contient encore le BEST 1v0 sans gate : à la reprise, la première campagne
  du curriculum le remplace.

## LATEST et BEST versionnés, comme sur master (29 novembre, HEAD initial `d62eaa8`)

Demande : revenir au rangement de master, étendu aux cinq projets. Un projet versionne deux
modèles, LATEST et BEST. Train repart du LATEST et l'écrase ; une évaluation meilleure
remplace le BEST, qui garde le modèle et l'optimiseur ; l'inférence joue le BEST s'il
existe, sinon le LATEST ; `prod` devient `best`, `eval` devient `latest`.
Description de référence : `docs/models-and-projects.md`.

**Pourquoi on s'en était éloigné** (constaté dans l'historique) :

- `69c0919` (27 novembre, migration vers PPOKit) : le magasin de BEST générique ne gardait
  que la politique évaluée. Le BEST 870 du T-6 de master (learner complet, 1,88 Mo) était
  devenu une référence figée de 294 Ko, les nouveaux BEST allaient dans un dossier non
  versionné, et `prod` d'Airspace n'était plus écrit par aucune promotion.
- `94db090` (B07) : le LATEST versionné de T6, RLMission et RLSNA était devenu un
  checkpoint « initial » lu seulement, les runs écrivant dans un dossier ignoré par Git.

**Moteur**

- `eval/best_store` : une promotion garde la politique évaluée et le checkpoint
  d'entraînement publié avec elle, sous des noms fixes (`best/policy.<ext>`,
  `best/training.<ext>`), décrits par `best/<suite>.json` (SHA-256 des deux). Copies
  vérifiées à côté des fichiers en place, manifeste remplacé atomiquement, puis renommage ;
  une promotion interrompue après le manifeste est terminée par le lecteur ou l'écrivain
  suivant, une promotion interrompue avant laisse le BEST précédent entier. Les manifestes
  antérieurs (politique nommée par son contenu, `ppokit.best/1`) restent lus.
- Un projet garde un seul BEST : `ppokit-run` refuse deux suites qui déclarent `"best"`.
  **Fonction retirée** : un BEST par suite. Aucun projet du dépôt ne s'en servait ; les
  tests qui en déclaraient plusieurs n'en déclarent plus qu'une.
- `ppokit-run play` sans `--best`, `--model` ni `--policy` : le BEST s'il existe, sinon le
  LATEST. `eval` est inchangé (LATEST par défaut).
- Un en-tête de politique à l'update 0 (politique convertie d'une archive) n'est plus
  comparé à l'update du manifeste du BEST.

**Projets et poids**

- T6, PC7, RLMission, RLSNA : `checkpoints/latest/{training,policy}.ppokit` et
  `checkpoints/best/`. BluePatrol : `checkpoints/shared/latest/` (inchangé) et
  `checkpoints/shared/best/`. Les `models.json` (rôles PROD, EVAL, HISTORICAL_BEST), le
  dossier `Examples/Airspace/models/` et les `references/` sont retirés.
- Aucun fichier de poids réécrit : 13 contenus distincts avant, les 13 mêmes après (SHA-256),
  déplacés par `git mv` ou copiés. Le checkpoint d'entraînement du BEST du T6 et de
  BluePatrol est celui du LATEST, dont l'acteur est vérifié identique à la politique BEST.
- PC7, RLMission, RLSNA : BEST sans checkpoint d'entraînement (il n'y en a jamais eu dans le
  dépôt pour ces politiques). `prod` et `eval` d'Airspace ont des poids différents ;
  l'optimiseur versionné est celui de `eval`, donc du LATEST.
- Manifestes BEST : rapport d'une campagne réellement jouée par `ppokit-run eval` sur chaque
  politique avant la migration ; rejouée après (`eval --best`), elle redonne les mêmes
  épisodes pour les cinq projets.
- Contrôleur rouge (autorisé par Benoît) : seuls changent les deux noms de dossier
  (`"prod"` → `"best"`, `"eval"` → `"latest"`), le dossier compilé des modèles et la valeur
  par défaut de `ppo::reflection::CreateAgent`. Preuve de non-régression : l'évaluation de
  BluePatrol contre RLMission redonne `score.mean` 73,5549 à l'identique, et les notes
  d'Airspace restent 465,70 et 5485,93.

- `.gitattributes` : `*.ppokit -text`. Les modèles sont vérifiés par SHA-256 (manifestes
  BEST, générations publiées) : leurs fins de ligne ne sont jamais converties, quel que soit
  le réglage `core.autocrlf` du poste.
- CI du premier push (`d970040`) : deux tests de fumée réécrits échouaient sous Windows
  seulement, sur le séparateur de chemin attendu dans la sortie (`latest/policy.ppokit`) ;
  corrigé dans le commit suivant. Les workflows « Blue Defense - Inference Validation » et
  « Resume Progressive Blue Defense », déclenchés par le push, sont passés.

- `"initial_training"` (B07) est retiré : la clé de `project.json`, `ResumableCheckpoint`,
  le rôle `INITIAL`, la garde `RequireApartFromImmutableArtifacts` et leurs tests. Plus aucun
  projet ne garde ses runs à part ; Train reprend `LatestCheckpoint()`, comme avant B07. Le
  point B07 du tableau ci-dessous décrit donc un mécanisme qui n'existe plus.

**Constaté, non modifié**

- Une politique rouge absente n'est pas une erreur : `MakeMissionPolicy` rend un agent sans
  politique et l'épisode se joue quand même (BluePatrol tombait à 67,03 sans le signaler).
  Le contrôleur rouge est gelé : à décider.
- Sur les politiques versionnées, le LATEST d'Airspace se classe au-dessus du BEST
  (RLMission 0,11 contre 0,09 de cibles détruites, RLSNA 0,94 contre 0,93) : la première
  campagne d'un entraînement le promouvra.

**Restant**

- CI BlueAgent : les trois workflows ne connaissent plus `prod`. Ils vérifient et jouent le
  BEST (adversaire rouge, acteur commité du test de fumée), ne publient plus de dossier
  `prod/` dans leurs artefacts, et ignorent celui d'un artefact antérieur à la reprise. Les
  deux workflows d'entraînement (déclenchement manuel, Windows) n'ont pas été exécutés.
- Scripts à `prod` supprimés (avec l'accord de Benoît) : `tools/ci/mappo_curriculum.py`,
  `mappo_process_watchdog.py`, `adaptive_curriculum/progressive_gate.py`,
  `champion_checkpoints.py`, `dispatch_next_gate.py` et leurs tests. Ils modélisaient la
  promotion `prod/` + `.score` de PPO.exe et un lanceur gate par gate qu'aucun workflow
  n'exécutait plus. Il reste ce que la CI utilise : `gate_schedule.py` (`validate_gates`,
  `select_curriculum`, repris tels quels), `common_plan.py` et `rehearsal_profiles.py`, avec
  16 tests. La phrase « anciens algorithmes Python de gates conservés comme oracles » de la
  section « Compatibilité conservée » ne vaut donc plus. `common_plan.py` produit le même
  fichier qu'avant, octet pour octet, sur 60 combinaisons (taille d'équipe, profil, zones,
  disposition de l'objectif, seuil).
- `tools/ci/blue_checkpoint.py` : la commande `adopt` (renommage des anciens fichiers de
  `latest/` et `prod/`, avec leur `.score`) et `locate` sont retirés, sans appelant ; `check`,
  la seule commande des workflows, est inchangée.
- Workflows : les étapes qui lançaient `test_mappo_curriculum.py` et deux chemins d'artefacts
  que plus rien ne produisait (`adaptive-gate-result.json`, `adaptive-gates/`) sont retirés.
- Les artefacts CI antérieurs du T6 rangent leur checkpoint à la racine de `checkpoints/` :
  pour les reprendre, déplacer `latest.ppokit` et `policy.ppokit` dans `checkpoints/latest/`
  (`training.ppokit`, `policy.ppokit`).

## Type d'une action éditable dans le Studio (29 novembre)

Décision de Benoît : le Studio peut modifier `task.json` pour le type d'une action. Cela
ferme le RESTANT « Distributions configurables » du lot 5.

- `editor/task_actions` (sans GUI) : `WithActionKind` réécrit le groupe d'action pour sa
  nouvelle tête (continue, on/off, choix) en retirant les clés que seule l'ancienne tête
  accepte ; une action qui devient continue sans bornes reçoit `[-1, 1]` avec `clip`, un
  choix son nombre de catégories. Le résultat passe par le parseur de `ppokit-run`
  (`ParseTaskSchema`) : le Studio n'enregistre jamais une tâche que l'entraînement refuserait.
  Le reste du fichier garde son contenu et l'ordre de ses clés ; le fichier est remis en
  forme (indentation de 2) à la première modification.
- Studio, page Task : un sélecteur « Kind » par action, grisé pendant un run. Une
  confirmation nomme les modèles enregistrés qui ne conviendront plus, rappelle que la
  bibliothèque d'environnement doit être recompilée et que l'acteur a besoin d'une tête du
  nouveau type ; « Change » écrit `task.json` et recharge le projet. Refusé tant que d'autres
  réglages ne sont pas enregistrés (le rechargement les perdrait).
- Garde-fous, déjà dans le moteur et maintenant testés pour ce cas : `ppokit-run` refuse de
  démarrer tant que l'acteur garde la tête de l'ancien type (« the task has no Gaussian
  action »), puis tant que l'environnement n'est pas recompilé (« compiled task contract
  differs from task.json ») ; les checkpoints de l'ancien type sont refusés par leur
  identité (hash de forme de la tâche).
- Tests : `PPOKitTaskActionsTests`, `PPOKitRunTests` (`ActionKindChange`),
  `project_window_tests` (`ActionKindEditing`, headless).
- Limite : le test du Studio appelle `ChangeActionKind` et lit la page rendue ; le clic sur
  le sélecteur et la confirmation n'ont pas été joués. Validation graphique : RESTANT, comme
  pour le reste du Studio. Le Studio ne modifie pas le code de l'environnement : c'est à lui
  de lire l'action selon son nouveau type.

## Correctifs ciblés de fiabilité B01–B07 (29 novembre, HEAD initial `f4585c6`)

Sept points d'audit, traités sans refonte : constat reproduit dans le code de `f4585c6`
avant toute modification, correction minimale, test déterministe. À la demande, un seul
commit porte les sept points (les cinq lots recommandés y sont réunis). **HEAD de départ**
`f4585c6`, **HEAD d'arrivée** : le commit qui porte ce rapport. Statuts : ceux de la section
suivante, plus DÉJÀ CORRIGÉ. « Testé » veut dire exécuté.

| Point | Constat | Cause | Correctif | Test exécuté, résultat | Statut |
|---|---|---|---|---|---|
| B01 | Reproduit : deux logits `1e8F` donnaient log p = 0, gradients et entropie faux ; aussi en double à `3e38F` et `FLT_MAX` ; un décalage commun des logits changeait les résultats | `logZ = max + log(somme)` : log 2 arrondi contre le grand logit | Forme centrée `(l − max) − log(Σ exp(l − max))` en double, calculée une fois par décision (`CategoricalNormalization`) et partagée par log p, entropie, gradients, tirage | `PPOKitActionDistributionTests` : nouveaux cas rouges sur `f4585c6` (logits `1e8F`, `3e38F`, `±FLT_MAX`, float et double), verts après ; PPO et MAPPO mixtes (`PPOKitCategoricalPolicyTests`) | VALIDÉ |
| B02 | Reproduit : entropie et gradient d'entropie NaN en float pour `3e38F, −3e38F` (`0 × −inf`) | Différence de logits calculée en float ; `p log p` évalué à p = 0 | Différences en double ; limite `p log p = 0` explicite ; un log p hors du type de retour vaut `−inf` (documenté, jamais borné) ; le tirage ne rend plus une catégorie de probabilité nulle ; MAPPO refuse tout gradient d'acteur non fini avant l'optimiseur | Mêmes tests (float et double, masques, une seule catégorie, deux composantes) ; `PPOKitHostedTrainerTests` : une moyenne `−inf` envoyait un gradient NaN aux modèles sur `f4585c6`, refusée après | VALIDÉ |
| B03 | Reproduit : référence `Critic()` prise avant `Value`, paramètre modifié après : valeur périmée | L'oubli de la valeur avait lieu à l'obtention de la référence, pas à la mutation | Une fois le critic exposé en écriture, plus aucune valeur n'est gardée ; `ActorProbes()` / `CriticProbes()` sondent sans exposer ; l'acteur ne peut pas périmer la valeur (le critic évalue ses propres copies des blocs partagés) | `PPOKitGraphLearnerTests` : mutation par référence gardée comparée à un forward direct, update, load, blocs partagés, une évaluation par état en collecte (`CriticEvaluations`) ; `PPOKitAllocationTests` | VALIDÉ |
| B04 | Reproduit : `--fresh` archivait l'ancien run avant le curriculum, les options, l'environnement (5 refus sur 5 le déplaçaient) | `ArchiveFormerRun` appelé en tête de `Train` | Tout ce qui peut refuser le run est fait avant ; l'archivage est le dernier geste avant l'ouverture du journal, et l'ancien run est remis en place si elle échoue (`RestoreArchivedRun`) | `PPOKitRunTests` (empreintes SHA-256 de `checkpoints/` avant/après chaque refus, fresh valide, reprise) ; `PPOKitPublicationTests` | VALIDÉ |
| B05 | Vérifié : `--no-curriculum` ne transportait pas la progression (divergence documentée, pas un bug) | Transport réservé à l'interrupteur du projet | Tout run repris sans curriculum transporte la progression, quelle que soit la façon de le couper ; `--fresh` l'oublie | `PPOKitRunTests` : actif → `--no-curriculum` → interrupteur → réactivation (stage, compteurs, fenêtre, état publié), plan modifié, fresh, projet sans curriculum | VALIDÉ |
| B06 | Annulation reproduite sur le KL affiché (plus de 1 % d'erreur à log r = 1e-3) ; valeur non finie infirmée (log r borné à ±20, objectif non fini refusé avant) ; la garde `targetKl` utilise `−log r`, non concernée | `max(0, r − 1 − log r)` en float | Primitive commune `core::ApproximateKl` évaluée et sommée en double ; un log r NaN reste NaN au lieu de 0 | `PPOKitHeadsTests` (référence par série en long double, de 1e-10 à la borne) ; `PPOKitHostedTrainerTests` (moyenne sur les lignes apprenables, 6 chiffres) | VALIDÉ |
| B07 | Vérifié par `git ls-files` et la résolution des chemins : destinations d'entraînement versionnées pour T6 (`checkpoints/latest.ppokit`, `policy.ppokit`), RLMission et RLSNA (`training.ppokit`), BluePatrol (`checkpoints/shared/latest/*.ppokit`) ; PC7 : aucune | Le même chemin servait de source de reprise et de destination | `"initial_training"` : checkpoint historique lu seulement ; le run écrit ailleurs (non versionné) ; refus de toute destination qui est ou contient un modèle immuable | `PPOKitRunTests`, `PPOKitProjectTests`, `PPOKitRepositoryProjectsTests`, `Airspace_ppokit_run_smoke`, `PPOKitPublishedModels_*` | VALIDÉ pour T6, RLMission, RLSNA ; NON APPLICABLE pour PC7 ; RESTANT pour BluePatrol (décision requise) |

### Détail par point

**B01, B02 — distribution catégorielle** (`heads/categorical.hpp`, `heads/action_distribution.hpp`).
Les logits sont des float ; la différence de deux float finis est toujours finie en double,
donc toute la distribution est calculée en double puis convertie. Conversions : probabilités,
entropie et gradients tiennent dans tout type flottant ; un log p inférieur au plus petit
`Scalar` fini devient `−inf`. Ce `−inf` ne peut pas corrompre une mise à jour : à la collecte
le rollout refuse un log p non fini, à l'update le surrogate borne le log-ratio et donne à
l'échantillon un gradient nul. Un logit non fini donne NaN, refusé par les gardes existantes.
Contrats inchangés : mode déterministe, masques, représentation des actions, tirages des
autres familles, refus d'un état sans catégorie autorisée. Différence numérique voulue :
les log p catégoriels en float (MAPPO) sont désormais l'arrondi du calcul en double, à
environ 1e-7 près des anciens ; aucun des cinq projets livrés n'a de tête catégorielle.
Les distributions gaussienne et Bernoulli ne sont pas modifiées.

**B03 — valeur gardée du critic** (`graph/graph_learner.hpp`). Chemins de mutation examinés :
`Update`, `LoadTraining`, `LoadPolicy` (oublient la valeur), `ReserveBatch` (ne change aucun
paramètre), `Critic()` (référence non traçable : la valeur n'est plus jamais gardée),
`Actor()` (sans effet sur le critic : les copies des blocs partagés ne sont rafraîchies que
par un update ou un load). Le gain de collecte est conservé sur les chemins de production :
la DLL réseau n'expose jamais le critic, et `command_line.hpp` sonde par `CriticProbes()`.
Valeurs nominales identiques bit à bit (la valeur gardée est celle d'un forward).

**B04 — ordre de `Train`** (`tools/ppokit_run.cpp`). Avant l'archivage : learner, reprise,
plan de curriculum et stages, options, environnement, état, stage appliqué, poids,
observateurs. Interaction vérifiée : l'environnement est construit alors que l'ancien run
est encore en place, puis reçoit l'état vide, qui est le contrat de l'ABI pour un run neuf ;
aucun environnement du dépôt ne lit un fichier que l'archive déplace (le T-6 lit
`checkpoints/ppokit_curriculum_level.txt`, qui n'en fait pas partie). Verrou d'écriture,
`RecoverPublication` et publication inchangés. Un échec de déplacement est déjà annulé par
`ArchiveRun`.

**B05 — désactivation du curriculum.** Seul usage de `--no-curriculum` hors tests : l'étape
« Train MAPPO without GUI » de `mappo-blue-defense-windows.yml` (entrée
`curriculum_enabled` à faux). Elle ne dépend pas de l'oubli : un run avec curriculum qui
reprend ensuite cet artefact continue son stage si le plan est le même, et repart du
premier stage avec un message si le plan a changé — la règle de pause existante. Aucune
option ajoutée ; règles de promotion et curriculums natifs T6/PC7 non touchés.

**B06 — KL de MAPPO** (`runtime/hosted_trainer.hpp`, `core/kl.hpp`). Seule la statistique
`approximateKl` change (télémétrie : journal, Studio) ; clipping, signe de l'objectif, lignes
apprenables, normalisation et garde KL sont inchangés, et aucun poids ne diverge (tests
bit à bit existants verts). Le learner mono-agent utilisait déjà la primitive : ses valeurs
sont inchangées.

**B07 — modèles versionnés.** `schema::ResumableCheckpoint` donne à `ppokit-run`, au Studio
et à la CI le même checkpoint de départ : celui du run, sinon l'initial ; un run publié qui
a perdu son checkpoint reste une erreur. Le premier run charge l'initial (octets, update et
états Adam intacts, sans conversion) et publie sa génération dans ses propres fichiers.
`--fresh` n'archive que les fichiers du run. Avant tout run, la politique du projet est
l'acteur du checkpoint initial (rôle affiché `INITIAL`, fichier nommé) ; pour le T6 ses
tenseurs sont identiques, octet pour octet, à ceux de `checkpoints/policy.ppokit`. Le Studio
nomme le fichier que `ppokit-run` chargera. Manifestes modifiés : T6 (`"root":
"checkpoints/local"`), RLMission et RLSNA (`"training": "../../models/<X>/latest/training.ppokit"`) ;
ces dossiers sont ignorés par Git. Aucun fichier `.ppokit` déplacé, renommé, supprimé ou
réécrit.

### Décision requise et risques résiduels

- **BluePatrol (B07, RESTANT).** Ses destinations restent les fichiers versionnés
  `checkpoints/shared/latest/{latest,policy}.ppokit`. Les séparer est prêt côté moteur (une
  clé de `project.json`), mais les workflows `mappo-training-windows.yml`,
  `mappo-blue-defense-windows.yml` et `mappo-inference-validation-windows.yml` restaurent,
  valident et publient ces chemins exacts, avec `tools/ci/blue_checkpoint.py`. Les modifier
  sans pouvoir les exécuter (Windows, déclenchement manuel) aurait été spéculatif : la
  migration de Blue et de ses trois workflows est à décider et à faire ensemble.
- **Artefacts CI du T6 antérieurs à ce commit.** Restaurés par `resume_run_id`, leur
  `checkpoints/latest.ppokit` sert de checkpoint initial : poids, update et Adam sont repris,
  mais pas leur état d'environnement, leur BEST ni leur journal, qui étaient rangés hors de
  `checkpoints/local/`. Les artefacts produits à partir de ce commit reprennent entièrement.
- **Après l'archivage.** Seule l'ouverture du journal remet l'ancien run en place en cas
  d'échec. Un run qui échoue plus tard (premier épisode) a démarré : l'ancien run reste dans
  `checkpoints/archive/`, jamais perdu.
- `"initial_training"` est une clé nouvelle de `ppokit.project/1` : un `ppokit-run` plus
  ancien refuse ces `project.json` (clé inconnue).
- `CriticEvaluations()` n'a d'appelant que dans les tests (preuve de la réutilisation de la
  valeur) : écart assumé à la règle « pas d'interface sans appelant ».

### Qualification

Linux, GCC 13.3, sans bureau, uniquement dans `build/release` et `build/debug`.

- **Release** (`PPO_BUILD_DESKTOP=OFF`, `PPO_BUILD_CORE_TESTS=ON`, `PPO_BUILD_WORLD=ON`,
  `PPO_BUILD_FLIGHT_CONTROL=ON`, JSBSim compris) : build complet de référence sur `f4585c6`
  (91/91 avant l'ajout de l'exemple de vol), puis builds incrémentaux ; CTest final
  **101/101** au HEAD d'arrivée, dont `FlightControl_t6_evaluation_smoke` (le T-6 évalué
  depuis son checkpoint initial retrouve le record de master : 19 arrêts sur 20, 546,87 m),
  `PPOKitPublishedModels_{T6,PC7,RLMission,RLSNA,BluePatrol}`, `Airspace_ppokit_run_smoke`.
- **Debug** (mêmes options, sans `PPO_BUILD_FLIGHT_CONTROL`) : build complet, CTest final
  **91/91**. Les tests de l'exemple de vol n'ont pas été exécutés en Debug sous Linux.
- `tools/ppokit/verify.sh release` avec `PPOKIT_STUDIO_DEPS` : CTest, les 2 tests Blue hors
  build par défaut et les **7 tests headless du Studio** (sources du Studio compilées avec
  `-Wall -Wextra`, sans avertissement). Ce ne sont pas des validations graphiques réelles.
- Python : `tools/flight/test_curriculum_ci.py` (3 tests). Les autres tests Python de
  `tools/ci` ne sont pas concernés (aucun workflow ni script modifié) et n'ont pas été relancés.
- **Non exécuté** : Windows/MSVC, le Studio interactif, les workflows d'entraînement
  (Blue, T6, PC7), la CI GitHub du commit (à lire sur la PR après le push).

Empreintes SHA-256 des 14 fichiers `.ppokit` versionnés relevées avant le chantier et
comparées après les tests : identiques ; `git status` ne montre aucun `.ppokit` modifié ni
aucun fichier non suivi. Aucun fichier supprimé lors des nettoyages précédents n'a été
restauré. Aucun réentraînement.

Deux passes sur le diff du chantier (`f4585c6..HEAD`). 1, fonctionnelle et mathématique :
formules catégorielles redérivées (log p centré, `−p (log p + H)`, somme nulle des
gradients), bornes de l'entropie, conversions, état de la valeur gardée sur chaque chemin
de mutation, ordre des opérations destructrices de `Train`, compteurs du curriculum en
pause, lignes de la moyenne du KL. 2, architecture et intégration : C++17, aucune allocation
ajoutée sur les chemins par pas, aucun format de checkpoint ni ABI modifié
(`TeamUpdateStatistics` et `PpokitUpdateStatistics` inchangés), moteur de graphes et batch
non touchés, mêmes chemins pour Studio, CLI et CI. Limite : le diff complet de la PR face à
`master` n'a pas été relu, seulement celui du chantier.

## Consolidation finale (chantier du 29 novembre, HEAD initial `1fd8c47`)

Statuts : VALIDÉ (preuve disponible), CORRIGÉ — NON VALIDÉ (modification faite,
qualification manquante), NON APPLICABLE, RESTANT, BLOQUANT. « Testé » veut dire exécuté,
pas seulement compilé.

| Lot | Périmètre | Statut |
|---|---|---|
| 1 | Corrections et robustesse PPO/MAPPO | VALIDÉ (tests Linux Debug et Release, CI Windows et Ubuntu) |
| 2 | Distributions et têtes catégorielles | VALIDÉ (moteur, schémas, palette et inspecteur du Studio testés headless) |
| 3 | Performance du moteur | VALIDÉ (mesures avant/après, test d'allocations) |
| 4 | Curriculum optionnel | VALIDÉ (moteur, CLI, scaffold, interrupteur du Studio testé headless) |
| 5 | Finalisation du Studio | CORRIGÉ — NON VALIDÉ pour l'usage interactif réel (tests headless et rendus hors écran : VALIDÉ) ; choix du type de sortie hors `task.json` : RESTANT, décision attendue |
| 6 | Nettoyage sources, modèles et ressources | VALIDÉ (examen outillé, 2 fichiers supprimés, script de vérification réparé) |
| 7 | Qualification finale | VALIDÉ sauf validation graphique interactive : RESTANT (poste Windows requis) |

### Rapport final

**HEAD initial** `1fd8c47`. **HEAD final** : le dernier commit de la branche
`design/ppokit-framework` (celui qui porte ce rapport). Dernier HEAD dont la CI a été lue
verte en entier : `a117854`. Diff du chantier : 82 fichiers, +7 362 / −1 001 lignes ;
aucun fichier `.ppokit` dans le diff.

**Commits par lot** (un commit par étape, tous sur la PR #105, aucune fusion) :

- Lot 2 : `a72a45d`, `b3f5880`.
- Lot 1 : `fb5145f`, `4384f0d` (mise à jour MAPPO interrompue).
- Lot 4 : `05d687f`, `a117854` (progression conservée pendant la désactivation).
- Lot 3 : `1312b05`.
- Lot 6 : `9345dcf`, puis le commit de nettoyage final (en-tête mort, script de
  vérification).
- Lot 5 : `d77c8f8`, `8ca3516`, `d0025ed`, `a539ed3`, `d151d5a`, `9925d88`, `2a667c5`,
  `2317449`, puis le message de tête manquante.
- Lot 7 : `0cc1ca5`, `2f43a85`, `bf53aa0`, puis ce rapport.

**Anomalies réellement constatées et corrigées** (détail dans les sections des lots) :
perte de l'acteur diluée par les lignes non apprenables ; objectif ou erreur de valeur non
finis envoyés aux modèles MAPPO ; réglages MAPPO NaN acceptés ; déréférencement nul de
`LogStd` sans tête gaussienne ; mise à jour MAPPO interrompue laissant des poids à moitié
mis à jour ; critic évalué deux fois par état collecté ; allocations à chaque mise à jour
PPO ; curriculum impossible à désactiver durablement, puis progression perdue à la
réactivation ; doublon du `task.json` Blue ; `tools/ppokit/verify.sh` cassé par ce doublon
retiré et déjà en retard sur le Studio ; commentaire de `editor::Process` décrivant un
ancien fichier d'arrêt ; test d'apprentissage mixte dépendant des tirages de la
plateforme.

**Décisions d'architecture** : une seule distribution d'action
(`heads::ActionDistribution`) consommée par PPO et MAPPO, sans formule de famille dans
les trainers ; têtes catégorielles strictement additives (hachages inchangés pour les
tâches existantes) ; curriculum piloté par une clé de `project.json` lue par
`ppokit-run`, donc même règle pour Studio, CLI et CI, sans nouvel orchestrateur ; retour
arrière d'une mise à jour offert par les modèles (`BeginUpdate` / `RollbackUpdate`) et
utilisé seulement s'ils l'offrent ; pages de réglages du Studio dessinées par un
formulaire générique qui ne connaît aucun nom de champ (logique sans GUI dans
`ppokit::editor`, testée sur toutes les plateformes).

**Trois passes de revue sur le diff du chantier** (`1fd8c47..HEAD`, 6 654 lignes
ajoutées de C++) :

1. Fonctionnelle et mathématique. Formules catégorielles relues et redérivées
   (log-sum-exp, entropie, gradient de l'entropie `−p_k (log p_k + H)`), masque vide
   refusé avant toute lecture hors bornes ; banc A/B relancé sur le HEAD final : sortie
   identique bit à bit à `1fd8c47` (PPO mixte et MAPPO avec agents absents ou détruits).
   VALIDÉ.
2. Architecture et qualité C++. Recherche outillée sur chaque ligne ajoutée : aucun
   `TODO`/`FIXME`, aucun `const_cast` ni `reinterpret_cast`, aucun tirage non
   déterministe, un seul `catch (...)` (le retour arrière, qui relance) ; noms retirés
   (`DrawEditableValue`, onglet Curriculum, `stopTimeoutSeconds_`, copie Blue de
   `task.json`) sans référence restante ; tout nouveau fichier porte son en-tête
   Doxygen ; sources du Studio compilées sans avertissement avec `-Wall -Wextra`.
   VALIDÉ. Limite : la relecture ligne à ligne a été faite lot par lot au moment de
   chaque commit, pas une seconde fois d'une traite sur les 7 000 lignes.
3. Intégration et non-régression. Chaque test est enregistré dans CMake et chaque
   source est construite (vérifié par script) ; 91/91 CTest en Release et en Debug ;
   tests headless du Studio ; matrice des cinq exemples ci-dessous ; CI lue job par job.
   VALIDÉ. Le diff complet de la PR face à `master` (699 fichiers, +93 273 / −26 909)
   contient tout le framework antérieur au chantier : il n'a pas été relu ici, seul le
   diff du chantier l'a été.

**Builds et tests réellement exécutés.** Linux, GCC 13, sans bureau
(`PPO_BUILD_DESKTOP=OFF`, `PPO_BUILD_CORE_TESTS=ON`, `PPO_BUILD_WORLD=ON`) :
`build/release` et `build/debug`, 91/91 tests chacun sur le HEAD final. Builds complets :
2 (Release de référence sur `1fd8c47`, Debug) ; ensuite uniquement des builds
incrémentaux ciblés, non comptés un à un. `tools/ppokit/verify.sh release` avec
`PPOKIT_STUDIO_DEPS` : CTest, tests Blue hors build par défaut, et les 7 tests headless
du Studio (dont l'environnement Blue réel) construits dans
`build/release/manual_checks`. CI GitHub : 6 passages avant ce
rapport ; `0cc1ca5` trois échecs (corrigés, voir lot 7), puis `2f43a85`, `bf53aa0`, `d151d5a`, `9925d88` et `a117854` entièrement
vertes : `core` (Ubuntu, Windows, avec les tests Python), `flight` (Ubuntu et Windows,
Debug et Release, JSBSim), `desktop` (Windows/MSVC, Debug et Release, Studio et ses
tests headless).

Écart à `AGENTS.md`, signalé : deux compilations jetables ont été faites hors de
`build/` (la bibliothèque réseau de `1fd8c47` pour la comparaison d'inférence, et un
outil de rendu hors écran du Studio). Rien n'en est versionné ; les tests du Studio
passent désormais par `verify.sh`, qui construit dans `build/release`.

**Definition of Done**

| Critère | Statut | Preuve ou raison |
|---|---|---|
| *Architecture* | | |
| Un seul moteur commun PPO/MAPPO | VALIDÉ | `GraphLearnerCore` et `HostedTrainer` partagent `PpoUpdateEngine`, le surrogate, la GAE et `ActionDistribution` |
| Composants modulaires | VALIDÉ | `core`, `heads`, `graph`, `runtime`, `schema`, `editor`, `studio` ; l'éditeur ne dépend pas du GUI |
| Moteur de graphes générique | VALIDÉ | les cinq projets chargent `ppokit_graph_network` ; `PPOKitPublishedModels` |
| Pas de moteur spécifique redondant | VALIDÉ sur les chemins de production | les learners historiques (Flight, rl_tools, import Blue) restent hors production, pour parité et import, décision antérieure non modifiée |
| Nouvel environnement sans toucher au cœur | VALIDÉ | `ppokit-new` génère `reach` (comparé au dépôt par `CompareScaffold`) |
| *Qualité algorithmique* | | |
| PPO vérifié mathématiquement | VALIDÉ | revue du lot 1, banc A/B bit à bit |
| MAPPO vérifié mathématiquement | VALIDÉ | idem, agents absents et détruits |
| Distributions uniformisées | VALIDÉ | `PPOKitActionDistributionTests` |
| Têtes catégorielles fonctionnelles | VALIDÉ | `PPOKitCategoricalPolicyTests` (PPO et MAPPO, masques, sérialisation), vert sur 3 plateformes |
| Graphes mixtes | VALIDÉ | mêmes tests, tête gaussienne + Bernoulli + catégorielle |
| Stabilité numérique | VALIDÉ | log-sum-exp, gardes non finies, tests aux logits extrêmes |
| Corrections de bugs | VALIDÉ | un test de régression par correction |
| *Performance* | | |
| Chemins critiques analysés | VALIDÉ | lot 3 |
| Allocations et copies inutiles corrigées | VALIDÉ | 72 → 0 allocation par mise à jour PPO ; MAPPO 0 en régime établi (`PPOKitAllocationTests`) |
| Mesures courtes | VALIDÉ | collecte PPO 2,40 → 1,70 µs/pas ; mise à jour inchangée |
| Pas de régression non justifiée | VALIDÉ | banc d'équipe dans le bruit de mesure avec le retour arrière |
| Usage CPU performant | VALIDÉ dans la limite des mesures | pas de SIMD ni de parallélisme ajoutés ; aucun gain revendiqué sans mesure |
| *Studio* | | |
| GUI principal finalisé | CORRIGÉ — NON VALIDÉ | toutes les pages revues et testées headless ; jamais utilisé en interactif |
| Organisation visuelle claire | CORRIGÉ — NON VALIDÉ | navigation par étapes, Overview sans lignes traversantes ; jugé sur rendus statiques |
| Look and feel uniforme | CORRIGÉ — NON VALIDÉ | même bloc de titre et même formulaire sur toutes les pages ; police de substitution dans les rendus |
| Environment et Curriculum intégrés | VALIDÉ (headless) | `PPOKitStudioFormTests`, `PPOKitStudioProjectTests` |
| Édition des réseaux | VALIDÉ (headless) | `PPOKitStudioViewTests` ; `networkEditable` ouvert sur les cinq projets |
| Distributions configurables | RESTANT en partie | les trois têtes sont dans la palette, leur inspecteur dit les actions produites et une tête manquante nomme les actions qui la demandent ; le type d'une action reste déclaré par l'environnement dans `task.json`, que le Studio ne modifie pas : décision attendue |
| Tooltips et validations | VALIDÉ (headless) | infobulles des paramètres, chemins JSON, messages de validation |
| Train, Stop, Resume, Inference | VALIDÉ (headless) | tests avec le vrai `ppokit-run` : arrêt UDP, arrêt pendant l'inférence, second lancement refusé ; l'en-tête dit d'où Train repart |
| Modèles chargés identifiables | VALIDÉ (headless) | rôle, update, SHA-256 et fichier lus dans la sortie du programme |
| Aucune fonctionnalité perdue | VALIDÉ pour ce qui est testé | l'onglet Curriculum de Training (doublon de la page Curriculum) est retiré ; le délai d'arrêt est passé dans Launch settings |
| Validation graphique | RESTANT | poste Windows avec affichage requis |
| *Curriculum* | | |
| Réellement optionnel | VALIDÉ | `CurriculumIsOptional` |
| Entraînement standard | VALIDÉ | idem |
| Entraînement avec curriculum | VALIDÉ | `PPOKitRunTests`, `PPOKitCurriculumTests` |
| Désactivation sans perte | VALIDÉ | stages et progression conservés (`CurriculumProgressSurvivesAPause`) |
| BEST et checkpoints indépendants | VALIDÉ | mêmes chemins dans les deux modes, testés |
| Cohérence Studio, moteur, CI | VALIDÉ | une seule clé lue par `ppokit-run` |
| Curriculum natif T6/PC7 | NON APPLICABLE | porté par l'environnement, pas par `ppokit-run` ; l'interrupteur ne s'y affiche pas |
| *Non-régression* | | |
| RLMission, RLSNA, BlueAgent | VALIDÉ | poids, inférence avant/après, chargement, environnement réel |
| FlightControl3D T6 et PC7 | VALIDÉ | poids et inférence ici ; environnement JSBSim par la CI `flight` |
| Poids historiques préservés | VALIDÉ | 14 fichiers `.ppokit`, SHA-256 inchangés |
| Checkpoints compatibles | VALIDÉ | `PPOKitPublishedModels` |
| Inférences comparées | VALIDÉ | 15 artefacts, 120 inférences identiques |
| Reprise d'entraînement | VALIDÉ | reprise testée sur `reach` et par l'ABI sur les modèles publiés ; aucune reprise longue des cinq modèles n'a été lancée |
| Aucun réentraînement | VALIDÉ | aucun poids écrit |
| Aucun changement silencieux | VALIDÉ | banc A/B ; les changements de comportement sont listés par lot |
| *Nettoyage* | | |
| Code mort supprimé | VALIDÉ dans le périmètre examiné | voir lot 6 |
| Ressources inutilisées | VALIDÉ | aucune trouvée sans référence |
| Doublons traités | VALIDÉ | un supprimé, les autres justifiés et listés |
| Organisation des modèles | VALIDÉ | `docs/models-and-projects.md` |
| Dossiers `Agents` et `projects` examinés | VALIDÉ | idem |
| Dépendances et CMake | VALIDÉ | toute source construite, tout test enregistré |
| Documentation actualisée | VALIDÉ | README PPOKit, docs d'architecture, ce fichier |
| Aucun fichier supprimé restauré | VALIDÉ | diff : 18 ajouts, 2 suppressions, 62 modifications |
| *Qualification* | | |
| Code relu plusieurs fois | VALIDÉ | à chaque lot, puis trois passes outillées |
| Diff global relu | VALIDÉ pour le chantier | pas pour les 93 000 lignes antérieures de la PR |
| Builds requis | VALIDÉ | Linux Debug et Release ; MSVC par la CI |
| Tests pertinents | VALIDÉ | 91/91, tests Python par la CI |
| CI finale verte | VALIDÉ sur `a117854` | celle du HEAD final est à lire sur la PR |
| Aucun test contourné | VALIDÉ | un test rendu robuste aux tirages, sans affaiblir ce qu'il vérifie |
| Respect de `AGENTS.md` | VALIDÉ avec un écart signalé | compilations jetables hors `build/` (ci-dessus) |
| Commits autonomes | VALIDÉ | un sujet par commit |
| Builds maîtrisés | VALIDÉ | 2 builds complets, 6 passages de CI avant ce rapport |
| Aucun point bloquant dissimulé | VALIDÉ | aucun BLOQUANT ; les RESTANT sont ci-dessous |

**Restant et impossible à vérifier ici**

- Validation graphique réelle du Studio (clics, survols, redimensionnement, police et
  rendu Windows) : RESTANT, à faire sur un poste Windows.
- Choix du type de sortie d'une action depuis le Studio : RESTANT, lié à une décision sur
  la modification de `task.json` par le Studio.
- Pages T6 et PC7 avec leur environnement chargé : non exécutées ici (JSBSim non
  construit) ; la CI `desktop` exécute les tests du Studio.
- Risques résiduels : KL approché de MAPPO en float (formule historique) ; après une mise
  à jour interrompue le trainer n'est pas prévu pour reprendre ; `--no-curriculum` ne
  transporte pas la progression du curriculum (comportement antérieur conservé).

### Lot 2 — têtes catégorielles et distribution d'action commune

- `heads/categorical.hpp` : log-probabilité par log-sum-exp, entropie, gradients,
  tirage par CDF inverse, mode déterministe, masque d'actions lu dans l'observation.
- `heads/action_distribution.hpp` : distribution jointe d'un vecteur d'action (gaussien,
  Bernoulli, catégoriel, règles d'activité). `GraphLearnerCore` (PPO) et `HostedTrainer`
  (MAPPO) ne consomment que `Sample`, `Mode`, `LogProbability` et `Differentiate`.
- `task.json` : `"head": "categorical"`, `"categories"`, `"mask"` ; `graph.json` :
  `categorical_head`. `TeamGraphModels` accepte une tête par famille.
- Studio : la palette propose la tête catégorielle ; une tête sélectionnée liste en
  clair les actions qu'elle produit (`editor::HeadActionLines`) ; le panneau des actions
  n'affiche plus de bornes pour les actions qui n'en ont pas.
- Compatibilité : ajout strictement additif. Sans groupe catégoriel, empreintes de
  forme et sémantique, sorties, ordre des actions et tirages aléatoires sont inchangés.
  Aucun fichier de poids ou checkpoint n'est modifié.

Preuves : CTest Release headless Linux 87/87 (85 d'origine + `ActionDistribution`,
`CategoricalPolicy`) ; banc A/B contre `1fd8c47` (même scénario compilé avec les en-têtes
d'avant et d'après) : poids et statistiques identiques au bit près pour PPO mixte
gaussien + Bernoulli (log-std appris et dépendant de l'état, activités, garde KL,
clipping de gradient) et pour MAPPO avec agents absents et détruits. Non vérifié : build
Windows/MSVC, build Debug, exécution graphique du Studio (ses sources modifiées ne sont
vérifiées que par compilation syntaxique GCC), CI GitHub.

### Lot 1 — revue mathématique du moteur et corrections

Relu dans le code actuel, sans anomalie : GAE et returns (`core/gae.hpp`,
`ComputeTrajectoryAdvantages`), terminaison contre troncature (le bootstrap est gardé à
la troncature, la trace coupée ; `ppokit-run` et `RolloutCollector` évaluent le critic
sur l'observation finale avant le reset), surrogate clippé et son gradient, garde KL,
normalisation des avantages sur les lignes apprenables, Adam et clipping de norme,
anciennes log-probabilités relues depuis le rollout, lignes absentes et détruites MAPPO,
sauvegarde et reprise. Le clipping de la valeur n'existe dans aucune configuration
(`PpoSettings` n'en déclare pas) : NON APPLICABLE.

Anomalies constatées et corrigées, chacune avec son test :

- PPO mono-agent : la perte de l'acteur et le KL de la garde étaient moyennés sur toutes
  les lignes du minibatch, y compris celles marquées non apprenables, alors que MAPPO
  moyenne sur les seules lignes apprenables. La moyenne porte désormais sur les lignes
  apprenables, et un minibatch sans aucune ne fait plus avancer l'Adam de l'acteur.
  Sans effet quand toutes les lignes sont apprenables (tous les projets actuels).
- MAPPO : un objectif ou une erreur de valeur non finis sont refusés avant tout envoi de
  gradient aux modèles (les modèles rl_tools n'avaient aucune garde) ; `TeamPpoSettings`
  refuse un coefficient d'entropie ou un clip NaN, infini ou négatif.
- `GraphLearnerCore::LogStd` sans tête gaussienne déréférençait un pointeur nul : erreur
  explicite.
- Commentaire Doxygen de `Actor()` attaché par erreur à `Updates()`.

- MAPPO : une mise à jour interrompue par une exception (valeur non finie, hook de l'hôte)
  ne laisse plus de trace dans les modèles graphe : `TeamGraphModels::BeginUpdate` /
  `RollbackUpdate` (sur `Adam::UpdateBackup`, déjà utilisé par le learner mono-agent)
  remettent poids, log-écarts-types et optimiseurs dans l'état d'avant la mise à jour ;
  la mise à jour n'est pas comptée et ses statistiques sont effacées. `HostedTrainer`
  n'utilise ce retour arrière que si les modèles l'offrent (`HasUpdateRollback`) : des
  modèles hôtes sans ces deux fonctions gardent le comportement antérieur. Vérifié :
  sortie du banc A/B identique bit à bit à `1fd8c47`, aucune allocation en régime établi
  (`PPOKitAllocationTests`), coût non mesurable sur le banc d'équipe (70 à 85 ms pour
  20 scénarios avec ou sans, dans le bruit de la machine).

Risque résiduel signalé, non modifié : le KL approché affiché par MAPPO garde sa formule
historique en float. Après une mise à jour interrompue, le rollout reste plein et le
générateur aléatoire du client a avancé : le trainer n'est pas prévu pour reprendre.

### Lot 3 — performance du cœur PPO/MAPPO

Méthode : un même scénario (acteur et critic MLP 2 x 16, têtes gaussienne et Bernoulli,
rollout de 2048 pas, 4 époques, minibatch 64 ; équipe MAPPO de 3 agents) compilé avec les
en-têtes de `1fd8c47` puis avec ceux du lot, GCC 13 `-O2 -ffp-contract=off`, meilleur
temps de 10 exécutions sur une machine partagée à 2 cœurs (bruit de l'ordre de 3 %).
Un compteur sur `operator new` mesure les allocations.

| Chemin | Avant | Après |
|---|---|---|
| Collecte PPO (Decide + valeur suivante + Append) | 2,40 µs/pas | 1,70 µs/pas |
| Update PPO, par échantillon et par époque | 2,60 µs | 2,60 µs |
| Allocations par update PPO (8 minibatchs) | 72 | 0 |
| Scénario MAPPO complet (5 rollouts et updates) | 69,5 ms | 71,2 ms (dans le bruit) |
| Allocations MAPPO en régime établi | présentes | 0 |

- Collecte : le critic était évalué deux fois sur le même état (valeur suivante d'un
  pas, puis valeur de la décision suivante). `GraphLearnerCore::Value` garde sa dernière
  réponse pour une observation identique au bit près ; un update, un chargement ou
  l'accès aux graphes l'oublient. Résultats inchangés au bit près.
- Update : `Graph::ZeroGradients` reconstruisait un vecteur de paramètres à chaque
  minibatch ; il réutilise son stockage.
- `allocation_tests` vérifie l'absence d'allocation en régime établi (collecte, update et
  inférence PPO avec les trois familles de têtes ; rollout et update MAPPO).
- La refonte des distributions (lot 2) n'a pas ralenti les chemins mesurés.

Examiné et laissé tel quel : le produit scalaire des couches denses n'est pas
réordonné, car l'ordre des sommes fait partie de la reproductibilité au bit près
des modèles existants. Le lot 8 le vectorise sans changer cet ordre.

### Lot 8 — lots (batch) dans le moteur de graphes

Le moteur de graphes traite plusieurs lignes par passe (`Graph::Reserve`, puis
`Forward(entrées, lignes)`), avec un nombre de lignes variable d'une passe à l'autre.
Un lot calcule ce que ses lignes calculent une par une, dans le même ordre, bit à bit :
les modèles, les checkpoints et les reprises d'entraînement sont inchangés.
Description : `docs/architecture/ppokit-graph-blocks.md`, section « Lots (batch) ».

- `GraphLearnerCore` découpe chaque minibatch en lots (`ReserveBatch`, 64 lignes par
  défaut) ; `TeamGraphModels` fait de même pour MAPPO (`BatchRows`).
- La couche dense garde l'ordre de ses sommes et lit une copie transposée des poids :
  la boucle sur les sorties est contiguë et le compilateur la vectorise.
- Les composants DLL gardent leur ABI : un appel par ligne, un cache par ligne.

Méthode de mesure : en-têtes de `68b8a76` puis ceux du lot, GCC 13
`-O3 -ffp-contract=off`, meilleur temps de 5 exécutions sur une machine partagée à
2 cœurs. Non mesuré sous MSVC.

| Mise à jour PPO | Avant | Après |
|---|---|---|
| T-6 (MLP 2 x 128, rollout 2048, 4 époques, minibatch 256) | 445 ms | 272 ms |
| BluePatrol MAPPO (9 agents, 256 pas d'équipe, 4 époques, minibatch 256) | 4 030 ms | 1 740 ms |

La collecte mono-agent ne change pas (une observation par décision).

Preuve d'égalité avec l'ancien moteur : quatre mises à jour sur des données
synthétiques pour T-6, PC-7, RLMission, RLSNA, BluePatrol et les projets de test,
avec plusieurs tailles de minibatch ; poids, états Adam, statistiques, sondes et
actions identiques au bit près. Les tests du dépôt comparent un lot à ses lignes une
par une (blocs, graphe, composants, entraînement complet, modèles d'équipe).

Non développé : un produit matriciel réordonné (BLAS) à la place de
`Dense::ForwardRows`. Il ne serait plus bit à bit et resterait une option.

### Lot 9 — revue d'entraînement des exemples (29 novembre)

Revue sans modification du dépôt, puis corrections. Méthode : `ppokit-run train` sur une
copie de chaque projet (les fichiers versionnés ne sont pas touchés), en Release, GCC 13.

| Exemple | Essai | Avant | Après |
|---|---|---|---|
| reach | 5 updates depuis zéro | passe | passe |
| T-6 | reprise à 870, taille réelle | passe | passe (validation 0,95 à 1) |
| PC-7 | depuis zéro (seule la politique 610 est livrée) | passe | passe |
| BluePatrol sans curriculum | reprise à 5250 | passe | passe |
| BluePatrol, Train du Studio (`--until-curriculum`) | reprise à 5250 | plantage à la première promotion | 11 changements d'étape (1v0 à 4v2) en 420 s |
| BluePatrol, curriculum V3 de la CI | depuis zéro | plantage à l'update 30 | 168 updates en 420 s, étapes et répétitions |
| RLMission | reprise à 127, 80 updates | BEST à 0 % de cibles détruites | BEST à 52 % |
| RLSNA | reprise à 888 | poids de rewards perdus à la campagne | poids conservés |

Anomalies corrigées, chacune avec un test qui échoue sans le correctif :

- Curriculum et équipe. Une étape peut reconstruire le monde avec une autre équipe
  (BlueDefense). Après une promotion par évaluation, `ppokit-run` appliquait l'étape à
  l'environnement d'entraînement puis continuait l'épisode en cours : `Blue step without
  PrepareExternalStep`. Après un changement d'étape à une update (budget, répétition),
  l'environnement repartait bien, mais le learner d'équipe gardait les membres de
  l'ancien épisode : `agent 1 appeared during an episode` quand l'équipe grandit, des
  membres « détruits » fantômes quand elle rétrécit. Désormais, après tout changement
  d'étape, l'épisode en cours est abandonné : reset de l'environnement, learner prévenu
  (`ppokit_team_learner_restart_episode`, ABI réseau 3, `TeamGraphLearner::RestartEpisode`),
  et le journal n'ajoute plus les récompenses de l'épisode abandonné au suivant
  (`RewardLedger::AbandonEpisode`). Le contrat est écrit dans `environment_abi.h` : une
  étape s'applique toujours entre deux épisodes. Tests : `PPOKitRunTests`
  (`TeamCurriculumChangesTheTeam`, équipe de 2, 1 puis 3 agents, par budget et par
  évaluation), `PPOKitTeamGraphLearnerTests`, `PPOKitRunLogTests`.
- État du curriculum lu par le Studio. Après une promotion par évaluation,
  `curriculum-status.json` restait sur l'ancienne étape jusqu'à la sauvegarde suivante ;
  il est écrit avec la génération qui publie la promotion (même test).
- Poids de rewards d'Airspace. Chaque environnement créé relançait le chargement global
  des réglages (`Serializer::Load`), qui réécrivait aussi les poids de l'agent déjà en
  entraînement : un réglage fait depuis le Studio était perdu à la campagne d'évaluation
  suivante, alors que le journal gardait les nouveaux poids. Un scénario ne charge plus
  que les réglages de ses propres agents (`Serializer::LoadSince`). Tests :
  `SerializerLoadTests`, `AirspaceTrainingRewardTests` (RLMission et RLSNA).
- BEST de RLMission et RLSNA. Le BEST se classait sur `score.mean`, la note de
  l'évaluateur historique, dont le terme de durée grandit quand un cas finit tôt, y compris
  par la destruction du joueur. Il se classe maintenant sur les cibles détruites, puis les
  pertes, puis la note (`eval/campaign.json`). La formule de la note, identique à celle de
  master, n'est pas modifiée. Test : `PPOKitRepositoryProjectsTests`.

Aucun fichier `.ppokit` n'est modifié. Vérifié : 101/101 CTest en Release, suites Python
de `tools/ci` et `tools/flight`, cibles touchées sous ASan et UBSan en Debug. Non
vérifié ici : build Windows/MSVC (CI), Studio graphique, convergence sur de longues durées.

Signalé, non modifié : la pénalité d'échec de mission au dernier pas reste non payée dans
Airspace (P0-05 de l'audit d'intégration) ; l'entraînement réécrit les fichiers versionnés
`checkpoints/latest.ppokit`, `policy.ppokit` et `models/*/training.ppokit` des projets
(les références PROD, EVAL et BEST historiques ne bougent pas).

### Lot 5 — Studio

Le Studio ne peut pas être exécuté avec un affichage dans l'environnement de travail. Ses
vues sont vérifiées de trois façons : les tests headless du dépôt (ImGui sans rendu, avec
le vrai `ppokit-run`), exécutés ici par `tools/ppokit/verify.sh` et sous Windows par la
CI ; la compilation sans avertissement (`-Wall -Wextra`) ; des rendus hors écran des vues
réelles, regardés sur `reach`, RLMission, BluePatrol et T6. Aucune de ces preuves ne vaut
une utilisation réelle : clics, survols, redimensionnement et rendu Windows restent à
valider sur un poste.

Organisation générale :

- navigation regroupée selon les étapes du travail : « 1 Set up » (Environment, Task,
  Network), « 2 Train » (Training, Curriculum, Evaluation), « 3 Follow » (Run, Console) ;
- chaque page s'ouvre sur le même bloc de titre (titre, une phrase) ;
- Overview : grille de 5 colonnes où chaque flèche relie deux boîtes voisines (9 flèches
  courtes) ; les trois longues lignes qui traversaient le schéma sont remplacées par une
  ligne dans leur boîte ; les textes trop longs se terminent par « ... » ;
- en-tête : projet courant, état, modèle réellement chargé (rôle, update, SHA-256,
  fichier, lus dans la sortie de `ppokit-run`) et, à côté de « Launch settings… », d'où
  le prochain Train repart (« Latest checkpoint: update 870. Train continues from it by
  default. », reprise exigée, départ de zéro, ou pas encore de checkpoint).

Uniformisation des éditeurs sur le modèle de Training :

- Environment et Curriculum affichaient leurs fichiers en arbre JSON brut. Ils sont
  dessinés par un formulaire commun (`studio/settings_form`, mise en page décidée sans
  GUI par `editor/settings_layout`) : valeurs simples en lignes, listes d'entrées
  semblables (stages, gates, entités) en tableaux, le reste en groupes titrés, libellés
  en mots. Des entrées trop différentes gardent en colonnes les champs qu'elles partagent
  et disent les autres sur la même ligne. Un champ n'est modifiable que là où le
  propriétaire du fichier l'autorise, comme avant (l'environnement pour le scénario, les
  règles du runner pour les gates) ; ce qu'une cellule ne fait que résumer reste lisible
  et modifiable sous le tableau. Aucun nom de champ n'est connu du formulaire : il vaut
  pour tout projet.
- Curriculum : la progression est dite en phrases (« Stage 1 of 2: near », règle de
  promotion, fenêtre en cours, dernière décision), le stage en cours est marqué dans le
  tableau, et un fichier de progression inconnu est dit inconnu au lieu d'être lu comme
  un stage. La page du curriculum natif (T6, PC7) a le même titre que les autres.
- Training : l'onglet Curriculum, doublon de la page Curriculum, est retiré.
- Le délai d'arrêt gracieux quitte la page Environment pour « Launch settings… », que
  tous les projets ont maintenant (un projet à programme propre n'y a que ce réglage).

Réseaux et distributions :

- palette et inspecteur : tête catégorielle, actions produites dites en clair ;
- une tête manquante est signalée avec les actions qui la demandent (« missing a
  bernoulli_head node: the task's on/off actions (gear) need one ») ;
- `networkEditable` vaut déjà `true` (ou sa valeur par défaut) dans les cinq projets ;
  les paramètres PPO affichés proviennent de `core/ppo_parameter_specs.hpp`, la table que
  lit aussi le moteur.

Cycle de vie (Train, Stop, Resume, Evaluate, Inference), relu sans défaut trouvé : le
programme lancé vit dans un job Windows fermé avec le Studio (ou, sous Linux, dans son
groupe de processus avec signal de mort du parent) : pas de processus orphelin ; Stop
passe par la session UDP, laisse finir la mise à jour et la publication, puis force
l'arrêt après le délai réglable, avec un délai propre à la phase de sauvegarde ; un
second lancement est refusé tant que le premier tourne. Ces chemins sont couverts par
`PPOKitProcessTests`, `PPOKitSessionControlTests` et les tests de la fenêtre projet.

RESTANT : la validation graphique réelle, et le choix du type d'une sortie depuis le
Studio (voir le rapport final).

### Lot 7 — qualification (29 novembre)

Builds et tests réellement exécutés (Linux, GCC 13, sans bureau : `PPO_BUILD_DESKTOP=OFF`,
`PPO_BUILD_CORE_TESTS=ON`, `PPO_BUILD_WORLD=ON`, la configuration de `core-tests.yml`) :

- `build/release` : 1 build complet de référence sur `1fd8c47` (85/85 tests), puis des
  builds incrémentaux ; état final 91/91.
- `build/debug` : 1 build complet, puis des builds incrémentaux ; état final 91/91.
- Python (relancés sur le code final) : 81 tests `tools/ci`, 69
  `tools/ci/adaptive_curriculum`, 3 `tools/flight`.
- Hors dépôt, pour comparaison seulement : la bibliothèque réseau de `1fd8c47` a été
  compilée dans un dossier temporaire (voir ci-dessous).

Matrice de non-régression. « Inférence » : chaque artefact publié est chargé par l'ABI
réseau de production avec la bibliothèque `ppokit_graph_network` d'avant (`1fd8c47`) et
d'après, puis interrogé en mode déterministe sur 8 observations tirées d'une graine fixe ;
les actions sont comparées à l'identique (tolérance nulle : même arithmétique attendue).
Les projets sont lus sur une copie sans observateur visualiseur, acteur, critic et poids
intacts. 15 artefacts, 120 inférences : toutes identiques.

| Exemple | Poids (SHA-256 inchangés) | Inférence avant/après | Chargement et reprise par l'ABI | Environnement réel |
|---|---|---|---|---|
| RLMission | VALIDÉ (3 fichiers) | VALIDÉ (EVAL, PROD, LATEST) | VALIDÉ (`PPOKitPublishedModels`, smoke `ppokit-run`) | VALIDÉ (DLL construite ici) |
| RLSNA | VALIDÉ (3 fichiers) | VALIDÉ (EVAL, PROD, LATEST) | VALIDÉ (idem) | VALIDÉ |
| BlueAgent MAPPO | VALIDÉ (3 fichiers) | VALIDÉ (PROD, politique, LATEST) | VALIDÉ (idem) | VALIDÉ |
| FlightControl3D T6 | VALIDÉ (3 fichiers) | VALIDÉ (BEST 870, politique, LATEST) | RESTANT (test lié à la DLL JSBSim) | RESTANT (JSBSim non construit ici) |
| FlightControl3D PC7 | VALIDÉ (1 fichier) | VALIDÉ (BEST 610) | RESTANT (idem) | RESTANT |

Le banc A/B du lot 2 complète la matrice côté entraînement : mêmes poids et mêmes
statistiques qu'avant, au bit près, après plusieurs updates PPO et MAPPO.

Premier passage de la CI GitHub sur `0cc1ca5` : trois échecs, corrigés dans le commit
suivant. (1) `PPOKitCategoricalPolicyTests` échouait sous Ubuntu et Windows sur la seule
vérification de l'action gaussienne : avec un pas de 0,01 sans garde KL, la moyenne
gaussienne divergeait selon les tirages, qui diffèrent d'une plateforme à l'autre. Le
test utilise maintenant un pas de 0,003 et la garde KL, réglages vérifiés sur 40 graines
(écart maximal 0,08 pour 0,2 exigé) ; aucun code du moteur n'a changé. (2) Le test du
Studio appelait encore `CreateProject` à deux arguments. (3) Le CMake du Studio visait
toujours l'ancienne copie de `task.json` de l'agent Blue. Les sources du Studio ont
compilé et lié sous MSVC (`ppokit-studio.exe` produit en Debug).

CI GitHub sur `2f43a85` : tous les jobs sont verts — `core` (Ubuntu et Windows),
`flight` (Ubuntu et Windows, Debug et Release, avec JSBSim : les tests T6 et PC7 liés à
l'environnement réel y passent), `desktop` (Windows/MSVC, Debug et Release : Studio,
viewer et tests headless du Studio) et les deux validations de scripts. Les lignes
« RESTANT » de T6 et PC7 dans la matrice ci-dessus sont donc couvertes par la CI.

CI GitHub sur `bf53aa0`, `d151d5a`, `9925d88` et `a117854` : tous les jobs verts, lus un
par un. `9925d88` porte le formulaire de réglages et ses tests headless, exécutés sous
Windows/MSVC en Debug et en Release.

État final local : 91/91 tests CTest en Release et en Debug.

RESTANT : la validation graphique réelle du Studio (aucune exécution avec affichage n'a
été faite, ni ici ni en CI).

### Lot 6 — organisation des modèles et nettoyage

Les dossiers `Agents`, `projects` et `Airspace/models` ont été examinés avec leurs
références (CMake, code, tests, workflows, scripts) : voir `docs/models-and-projects.md`,
qui fixe la source de référence de chaque fichier et l'emplacement des poids des cinq
exemples.

- Doublon retiré : `Examples/BlueDefense/Agents/BluePatrol/task.json`, copie du
  `task.json` du projet BluePatrol. La compilation, l'embarquement dans le backend Blue
  et les tests lisent maintenant le fichier du projet. 1 fichier supprimé (3 009 octets),
  6 références mises à jour.
- Copies conservées et désormais gardées par un test : `task.json` des agents rouges
  d'Airspace, que leurs contrôleurs gelés chargent depuis leur dossier source.
- Recherche d'orphelins outillée (en-têtes qu'aucune source n'inclut, sources absentes de
  tout CMake, scripts que rien ne nomme, y compris par nom de module Python) : un seul
  fichier mort, `Examples/BlueDefense/Agents/BluePatrol/Core/defenderbackend.hpp`
  (12 lignes, une constante jamais lue, commentaire devenu faux), supprimé. Les autres
  candidats sont utilisés : tests Python trouvés par motif, modules importés par nom,
  tests Flight construits par une boucle CMake. `Examples/Airspace/.../data/sam.hpp`
  n'a pas d'utilisateur dans le dépôt mais est documenté comme alias de compatibilité
  (`docs/shared-world-entities.md`) : conservé.
- `tools/ppokit/verify.sh` (vérification Linux, tests Blue et tests headless du Studio
  hors build par défaut) lisait la copie supprimée du `task.json` Blue et ignorait les
  vues et tests ajoutés au Studio : réparé, il construit maintenant toutes les vues et
  tous les tests de `PPOKit/studio` dans `build/release/manual_checks`.
- Fichiers de contenu identique restants, tous justifiés : `task.json` des agents rouges
  d'Airspace (contrôleurs gelés, égalité gardée par un test) ; `network.json` de T6 et
  PC7 (deux projets, un réseau chacun) ; politique T6 et sa référence BEST 870 (sortie de
  travail que l'entraînement réécrit, et référence immuable à empreinte attendue) ; cinq
  CSV d'audit de parité identiques parce que tous les tenseurs y sont exacts au bit.
- Bilan chiffré : 2 fichiers supprimés, 0 déplacé, 18 ajoutés (code, tests, deux
  documents) ; code simplifié : quatre champs de `PolicyLayout` en un, formules de
  distribution des deux trainers remplacées par `ActionDistribution`, arbre JSON du
  Studio (trois fonctions) remplacé par le formulaire commun, copie locale de
  l'infobulle retirée, onglet en double retiré ; −1 001 lignes pour +7 362. Taille des
  fichiers suivis hors historique : 21 011 574 octets (661 fichiers) à `1fd8c47`,
  21 299 788 octets (677 fichiers) au HEAD final, dont 15 044 013 octets de poids
  inchangés ; la hausse (+288 Ko) est celle du code, des tests et de la documentation
  ajoutés.
- Aucun fichier supprimé lors des nettoyages précédents n'a été restauré ; aucun poids
  ni checkpoint n'a été modifié, déplacé ou supprimé.

### Lot 4 — curriculum optionnel

Le moteur de curriculum commun (`CurriculumEngine`, exécuté par `ppokit-run`) était déjà
facultatif côté exécution (`--no-curriculum`), mais un projet qui le déclarait ne pouvait
pas le désactiver durablement, et `ppokit-new` l'activait toujours. Aucun nouvel
orchestrateur n'a été créé.

- `project.json` : clé `"curriculumEnabled"` (vrai si absente : les projets historiques
  gardent leur fonctionnement). À `false`, `ppokit-run train` lance un entraînement
  standard et l'annonce ; `curriculum.json` et ses stages restent en place. Évaluations,
  BEST, LATEST, checkpoints, reprise et inférence empruntent le même chemin dans les deux
  modes. La clé est refusée sans `externalCurriculum` : un curriculum porté par
  l'environnement (`nativeCurriculum`, T6 et PC7) n'est pas exécuté par `ppokit-run`.
- `schema::SetCurriculumEnabled` ne réécrit que cette clé du manifeste.
- `ppokit-new <nom> [--curriculum]` et le Studio (« Enable curriculum » à la création,
  désactivé par défaut) : le curriculum de départ est toujours écrit, activé seulement
  sur demande. L'exemple `reach` versionné reste généré avec `--curriculum`.
- Studio : interrupteur « Enable curriculum » dans la section Curriculum, grisé pendant
  un run. Le bouton Train n'a pas de logique propre : il lance `ppokit-run`, qui lit la
  clé — Studio, CLI et CI appliquent donc la même règle.

- Progression conservée pendant la désactivation : un run standard qui reprend une
  génération porteuse d'un état de curriculum le republie tel quel, marqué
  `"curriculum_paused_since": <update>` dans l'enveloppe `ppokit.run-training-state/1`.
  À la réactivation, `ppokit-run` restaure cet état et décale le début du stage du nombre
  d'updates entraînés sans curriculum (`CurriculumEngine::SkipUpdates`) : ils ne comptent
  ni pour un budget d'updates ni pour le calendrier de répétition. Un plan modifié
  pendant la pause repart de son premier stage avec un message, sans bloquer ; un plan
  modifié en cours de curriculum reste refusé à la reprise, comme avant. `--no-curriculum`
  (run mono-scénario explicite) ne transporte rien, comme avant. Une génération sans état
  de curriculum donne exactement la même enveloppe qu'avant.

### Lot 10 — un seul curriculum, oracles de migration retirés (2 décembre)

Un projet avait trois façons de décrire un curriculum : le fichier déclaré par
`project.json` (exécuté par `ppokit-run`), une section du scénario portée par
l'environnement (`nativeCurriculum`, T6 et PC7) et la section `"curriculum"` de
`training.json` (qu'aucun projet livré n'utilisait et que `ppokit-run` n'exécutait
pas). Il n'en reste qu'une : le fichier de curriculum du projet.

- T6 et PC7 : `curriculum.json` (13 stages, un par niveau de l'échelle de départs du
  scénario, charge utile `{"level": n}`), promotion sur une fenêtre de 30 épisodes
  partis en vol (métrique `airborne_stopped`, sans valeur pour un départ au roulage),
  mêmes seuils qu'avant (0,92 et 0,6), dernier stage jamais quitté
  (`"auto_advance": false`). La DLL `flight_environment` ne porte plus de curriculum :
  elle reçoit le stage (`ApplyCurriculumStage`) et s'entraîne sur la tâche complète
  sans stage. Le scénario garde l'échelle de départs (`training.startScale`), sans les
  réglages de promotion.
- Le LATEST versionné du T6 est une génération publiée (update 870, dernier stage),
  produite par `PublishGeneration` sur des poids inchangés ; elle remplace
  `checkpoints/ppokit_curriculum_level.txt`. Les BEST versionnés du T6 et du PC7
  nomment le dernier stage dans leur manifeste.
- Avec plusieurs environnements en parallèle, la progression est désormais unique
  (elle était tenue par chaque environnement).
- Retirés : la clé `nativeCurriculum` ; la section `"curriculum"` de `training.json`
  (refusée avec l'endroit où déclarer les stages), `runtime::Curriculum`, l'éditeur de
  stages du Studio (`curriculum_editing`, `curriculum_view`) ; la ligne de commande en
  processus `tools/command_line.hpp`, gardée comme oracle.
- Oracles de migration retirés : l'ancien pipeline rl_tools de FlightControl3D
  (`FlightLearner`, `FlightSession`, `FlightControlHeadless`, magasin de modèles) et
  ses tests, le test de parité Adam/rl_tools, le `graph.json` compilé du T6 et les deux
  convertisseurs Blue (`blue_checkpoint_import`, `blue_shared_backend_import`). Le
  calcul de trim reste accessible par l'outil `flight_trim`.
- Le taux d'un drapeau d'épisode ignore les épisodes qui ne le mesurent pas (NaN),
  comme la promotion par épisodes le faisait déjà.
- Limite : un artefact CI d'un entraînement T6 ou PC7 antérieur à ce lot ne porte pas
  de progression de curriculum ; repris, il attache le curriculum à son premier stage
  (ou à celui donné par `--curriculum-stage`).

## État fonctionnel

- Le moteur `CurriculumEngine` est l’unique machine d’état de curriculum pour
  les promotions par épisodes, évaluations indépendantes ou budgets d’updates.
  Il gère les répétitions déterministes, les raisons de décision, l’avancement,
  la complétion et un état versionné lié par empreinte à toute la configuration.
- `ppokit-run` exécute ce moteur pour Studio, CLI et CI. Une génération publie
  ensemble learner, politique, état d’environnement, état de curriculum et
  poids de récompense. `--fresh`, `--resume`, Pause, Resume et Stop empruntent
  ce même chemin.
- Les workflows Blue sont des clients du moteur. `common_plan.py` traduit les
  profils historiques en configuration canonique sans prendre de décision au
  runtime. Le workflow de reprise ne réécrit plus un état externe.
- RLMission et RLSNA utilisent l’éditeur générique pour leurs graphes acteur et
  critique. Les nœuds partagés acteur/critique sont synchronisés dans une seule
  transaction Undo/Redo ; encodeurs, ensembles, masques, attention et pooling
  sont validés. Un changement structurel rend explicitement incompatible un
  checkpoint historique, tandis qu’un graphe inchangé conserve son empreinte.
- RLMission, RLSNA, BluePatrol, T6 et PC7 déclarent le learner de production
  commun `ppokit_graph_network`. `ppokit-new` génère une DLL d’environnement et
  un projet consommé par `ppokit-run`, sans executable PPO propre.

## Qualification historique (27 novembre, avant nettoyage)

Les tests déterministes couvrent les décisions et reprises du curriculum, les
profils Blue historiques, l’édition/rechargement RLMission et RLSNA, Undo/Redo,
la compatibilité de checkpoints, les projets du dépôt et le scaffold `reach`.

- Configuration CMake régénérée dans les seuls répertoires x64 autorisés
  `build/debug` et `build/release`.
- Build Release de la solution complète : toutes les cibles produites sauf le
  remplacement du `ppokit-run.exe` nominal, maintenu ouvert par une autre tâche.
  Le même projet a été lié sans erreur sous
  `build/release/PPOKit/Validation/ppokit-run-final.exe`. Les cibles modifiées
  ont également été reconstruites en Debug avec un runner de validation isolé.
- CTest Release : 113/113 tests sélectionnés passent, plus
  `BlueDefenseSharedBackendImportSmoke` exécuté séparément hors sandbox (le
  test crée volontairement un lien physique), soit 114 tests qualifiés ; le
  golden trace Flight sans fixture locale reste marqué `Skipped` comme avant.
- CTest Debug : les tests 1–85 passent après reconstruction des DLL ABI 7 ;
  l’oracle `BlueDefenseGeneralizedLearnerTests` passe directement et la tranche
  87–113 est exécutée séparément. Les trois tests touchés par la relecture
  finale (`Curriculum`, `RepositoryProjects`, `Run`) repassent en Debug et
  Release avec les binaires finaux.
- Python 3.12 : 80/80 tests `tools/ci`, 93/93 tests
  `tools/ci/adaptive_curriculum` et 6/6 tests de déclenchement de workflows.
- Le scénario Studio headless réel passe avec Train, Pause/Resume, Stop,
  évaluation et inférence via le runner commun.

## Compatibilité conservée

- L’ancien projet BluePatrol, sa DLL `blue_network` et ses trois checkpoints
  historiques ont été retirés, puis les convertisseurs Blue (lot 10).
- `FlightControlLearner`, `FlightControlRuntime` et `FlightControlHeadless`
  ont été retirés (lot 10).
- Les anciens modèles Airspace au format texte et les outils de qualification et
  de conversion Flight ont été retirés. Les modèles PPOKit livrés n’ont pas été
  modifiés. Les chemins Blue historiques encore utilisés par la CI et les
  lecteurs nécessaires aux reprises restent présents.
- Les anciens algorithmes Python de gates sont conservés comme oracles de
  non-régression ; aucun workflow de production ne les appelle pour décider un
  stage ou une promotion.

## Limite intentionnelle

Les budgets `max_seconds` sont des limites de client par invocation ; ils
n’entrent pas dans la décision mathématique de promotion et ne prétendent pas
mesurer une convergence. La qualification d’un modèle reste une évaluation
indépendante multi-seed.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
