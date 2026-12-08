# PPOKit

Framework commun des exemples PPOTrial : PPO/MAPPO, observations,
récompenses, artefacts, évaluation, inférence et studio.

Il héberge trois démonstrateurs : RLMission (PPO 2D), Blue MAPPO
(MA-PPO 2D) et FlightControl3D (PPO 3D). RLSNA est un exemple PPO 2D
complémentaire du monde Airspace.

> Conception :
> [`docs/architecture/ppokit-framework-design.md`](../docs/architecture/ppokit-framework-design.md).
> Les constats de migration et leurs validations sont conservés dans
> [`docs/audits/ppokit-integration/`](../docs/audits/ppokit-integration/README.md).
> La phase corrective courante est consignée dans
> [`docs/audits/ppokit-stabilization-2026-11-27.md`](../docs/audits/ppokit-stabilization-2026-11-27.md).
> La qualification finale de la mutualisation est décrite dans
> [`docs/audits/ppokit-mutualization-final-2026-11-27.md`](../docs/audits/ppokit-mutualization-final-2026-11-27.md)
> et son état synthétique dans [`PROGRESS.md`](PROGRESS.md).

## Disponible aujourd'hui

### Un projet = un dossier

Un dossier de projet PPOKit décrit l'entraînement, l'évaluation et l'inférence.
Il peut aussi référencer des DLL, des paramètres ou des modèles partagés hors
de ce dossier, comme le font les démonstrateurs du dépôt.

```
reach/
  project.json          nom du projet et programme qui l'exécute (train / eval / play)
  task.json             observation, actions, canaux de récompense, scénario
  network.json          acteur et critique (blocs et fils) ; network.layout.json : positions
  training.json         réglages PPO et GAE, sondes
  curriculum.json       stages, critères, évaluations et répétitions (facultatif)
  eval/*.json           évaluations sur seeds indépendants
  components/           DLL utilisateur (.dll / .so) offertes dans l'éditeur de réseau
  checkpoints/          latest.ppokit, policy, metrics.jsonl (ignoré par git)
```

### Le studio en un clic

`Lancer_PPOKit_Studio.bat` (ou `ppokit-studio` sans argument) ouvre l'écran
de départ : « Open a project » (sélecteur de dossier natif sous Windows, ou un
chemin tapé), « New project » (nom + emplacement), et les projets récents.
`ppokit-studio <dossier>` ouvre directement un projet. Le studio ne parcourt
pas le disque : c'est l'utilisateur qui choisit le dossier.

Dans un projet :

- **Overview** : où en est le projet. Un seul bloc, « Last training » : la date et la
  durée du dernier entraînement (« Open run » ouvre ses courbes), la courbe du reward moyen
  par épisode, puis trois chiffres : **BEST** (la métrique qui le classe et son update),
  **LATEST** (l'update d'où Train repart) et la dernière évaluation. Une ligne de
  curriculum (étape, progression, seuil de passage) s'ajoute seulement si le projet a un
  curriculum activé. Un projet jamais entraîné n'affiche rien.
- **Network** : l'éditeur de blocs (zoom à la molette ou par les loupes, « Fit »,
  déplacement au bouton du milieu).
  - « + Add block » ouvre à droite le panneau **Blocks** : les blocs y sont rangés par
    familles repliables, avec une recherche. On en glisse un sur le graphe ; lâché sur
    un fil, il s'insère entre les deux blocs. Les DLL de `components/` sont dans la
    famille « Custom » ; « Add a DLL... » en copie une dans le projet.
  - Un clic sélectionne un bloc ou un fil ; Suppr, le bouton **Remove** ou un clic droit
    puis « Remove » le retire, un bloc partant avec ses fils.
  - Un double-clic sur un bloc ouvre ses réglages dans le même panneau, à la place de
    Blocks. « ← » revient à ce que le panneau montrait avant, page par page (Échap fait
    de même) ; « × » le ferme.
  - Tirer d'une broche à une autre câble ; pendant le tirage, les broches atteignables
    sont mises en évidence et les autres estompées.
  - Ctrl+Z / Ctrl+Y annulent et rétablissent tout ; **Save** (Ctrl+S) porte un point
    ambre tant qu'il reste des changements, comptés sous le graphe. En quittant sans
    enregistrer, la question « Save the network before leaving? » les liste en clair.
- **Environment** : ce que l'environnement laisse régler dans `scenario.json`, sur une
  colonne et groupé comme le fichier (un groupe par objet, les listes d'entités en
  tableaux). « Find a setting… » filtre par nom ou par groupe. Une valeur modifiée porte
  « changed » et « Reset » (retour à la valeur enregistrée) ; l'en-tête compte les
  changements non enregistrés et porte **Revert** et **Save**. L'environnement valide
  chaque valeur et tout le scénario avant l'écriture ; son refus s'affiche en clair. Le
  reste du fichier, en lecture seule, est derrière « Show the whole file ».
- **Task** : trois sections qui répondent à trois questions, en lecture seule sauf le type
  d'une action et les poids des récompenses : « The agent sees » (groupes, tailles,
  contenu), « The agent controls » (actions, sélecteur de type, composantes, avec
  l'avertissement sur les checkpoints) et « It is rewarded for » (canaux et leurs poids :
  un poids modifié est enregistré dans `task.json` quand on quitte son champ, et les champs
  sont verrouillés tant qu'un processus tourne). Le fichier, les modules, les paramètres de
  scénario et les métriques d'épisode sont derrière « Show details ».
- **Training** : les paramètres PPO et GAE, sur une colonne. Une ligne d'état dit si les
  valeurs vont ensemble, ou quoi changer. Puis les cinq réglages principaux (learning
  rate, horizon, données par update, exploration, environnements en parallèle), chacun
  avec sa phrase d'explication et son état : « default », ou la valeur par défaut et
  « Reset » quand le fichier la fixe. Les autres sont derrière « Show advanced
  settings », résumés sur une ligne tant qu'ils sont repliés.
- **Curriculum** (optionnel) : le curriculum que `ppokit-run` exécute, c'est-à-dire le
  fichier déclaré par `project.json` (`"externalCurriculum": "curriculum.json"`).
  - La case « Use a curriculum » écrit `curriculumEnabled` ; décochée, la page ne garde
    que l'explication, et les stages comme la progression sont conservés.
  - Une ligne d'état dit où en est l'entraînement (stage en cours, règle, dernière
    décision). Les stages sont en ligne, reliés par des flèches ; celui en cours porte
    « now » et s'affiche d'abord. Le stage choisi dit sa règle de promotion en une phrase
    (« Moves on when 80 % of 50 episodes succeed. ») et montre ce qu'il règle dans
    l'environnement ; « For every stage » porte les valeurs communes du fichier.
  - Les stages se modifient dans le fichier ; pour le calendrier de gates de Blue, seuils,
    durées et options restent modifiables ici, avec Revert et Save dans l'en-tête.
  - Un fichier que `ppokit-run` refuserait est signalé avec son message, dans la page et
    dans le menu.
  - Sans curriculum déclaré, la page dit où en déclarer un. Un projet n'a qu'un
    curriculum, ce fichier : un `training.json` qui contiendrait des stages est refusé
    par `ppokit-run` et signalé dans Training, avec l'endroit où les déclarer.
- **Evaluation** : un onglet par suite et « + Add suite ». Les résultats d'abord (le BEST,
  la dernière évaluation à la demande, puis les campagnes du journal, la plus récente en
  tête : valeurs de chaque condition, « passed » ou la condition manquée en clair), puis
  les règles en phrases à compléter : scénarios joués et graine, conditions de réussite
  (« + condition »), fréquence pendant l'entraînement, condition de fin, critères du BEST
  dans l'ordre (« Change »). **Evaluate now**, **Revert** et **Save** sont dans l'en-tête.
- **Run** : le sous-titre résume le run (update, durée, stage du curriculum, succès et
  seuil), **Open viewer** est dans l'en-tête, une ligne dit si le run va bien, et la
  dernière ligne de la console ferme la page (« Open console »). Quatre onglets :
  - **Rewards** : le retour par épisode et ce que dit sa tendance ; « Where the return
    comes from » (une ligne par canal : part, récompense par épisode, poids du run en
    lecture seule) ; l'historique des poids (un run repris après une modification de
    `task.json`) et les courbes par canal derrière des liens.
  - **Learning** : trois questions, le verdict d'abord puis les courbes avec leur seuil :
    « Is the policy changing at a safe pace? » (KL approché, clip fraction), « Is it still
    exploring? » (entropie), « Does the critic predict the return? » (variance expliquée,
    value loss). Chaque nombre porte son sens (« 0.009 · within target 0.02 ») ; un
    verdict qui demande de changer un réglage ouvre Training sur ce réglage. La policy
    loss et les autres statistiques sont derrière « Show policy loss ».
  - **Probes** : le réseau et la statistique en choix segmentés, une ligne d'état ou une
    remarque par bloc, une courbe par bloc.
  - **Settings** : les réglages du run, en lecture seule.
- **Console** : la sortie du programme lancé, en police à chasse fixe. Les onglets All,
  Evaluations et Warnings portent leur compte, un champ cherche dans les lignes,
  « Follow the end » garde la dernière ligne en vue, **Copy** copie les lignes affichées
  et **Clear** vide la console. Une évaluation réussie ou un BEST promu s'affiche en
  vert, un avertissement en ambre (`editor/console_lines.hpp`).

Le menu suit les étapes du travail en trois groupes (« Set up », « Train », « Follow ») et
chaque page s'ouvre sur le même bloc de titre. Une section dont la configuration pose
problème (un fichier illisible, un réseau qui ne valide pas) porte un point ambre dans le
menu : son infobulle donne le message, et le même message est la première ligne de la vue.
Le détail technique d'un fichier illisible est écrit dans **Console**.

Les boutons **Train**, **Evaluate** et **Play** (l’inférence) de la barre du haut enregistrent le projet puis démarrent la commande de `project.json`. Pendant qu’un programme tourne, ils laissent la place à **Pause** et **Stop**. Le Studio cherche l’exécutable dans le projet, dans le registre du build puis dans le PATH. Avec `ppokit-run`, **Pause**, **Resume** et **Stop** passent par une session UDP locale. L’entraînement termine l’update en cours et publie atomiquement le learner, la politique, l’état de l’environnement et l’état du curriculum. En évaluation et en inférence, Stop prend effet au pas de simulation et une campagne inachevée ne publie aucun résultat. Le Studio observe la sortie réelle du processus, ferme le viewer qu’il a ouvert pour ce run et permet de régler le délai avant arrêt forcé (30 s par défaut, dans **Launch settings…**). **Kill** termine immédiatement le processus.

Le curriculum affiché dans **Curriculum** est celui du moteur commun : stage de
promotion et stage actif de répétition, progression de la fenêtre ou du budget,
critère, dernière évaluation indépendante et raison du maintien ou de la
promotion. Les mêmes décisions sont prises depuis Studio, CLI et CI. `--fresh`
repart du stage demandé ou du premier stage ; `--resume` restaure exactement la
génération publiée et refuse une configuration de curriculum différente.
Curriculum désactivé (`"curriculumEnabled": false`), l'entraînement standard conserve
la progression publiée ; le réactiver reprend au même stage, et les updates entraînés
sans lui ne comptent pour aucun stage. Si le plan a été modifié pendant ce temps, il
repart de son premier stage et le dit.

Pour superviser une commande lancée dans un terminal, ouvrir **Run → Connect a command-line run**, copier l’argument privé `--control` et le joindre à la commande. Le terminal reste propriétaire du processus. Les projets générés par le SDK déclarent `"controlProtocol": "udp/1"`, le seul protocole de contrôle : `ppokit-run` accepte `--control`, et un exécutable externe qui ne le parle pas est simplement lancé puis arrêté par le Studio, sans supervision.

#### Protocole de contrôle UDP v1

Les deux sockets sont non bloquantes et liées à `127.0.0.1`. Le Studio réserve son port avant le lancement, génère un identifiant aléatoire de 128 bits et fixe le port du worker au premier HELLO valide. L’argument est omis du journal de la console. Un datagramme contient au plus 1 200 octets, dont un en-tête de 44 octets en ordre réseau.

| Octets | Champ |
|---|---|
| 0–3, 4–5, 6–7 | Magic `PPKC`, version 1, type |
| 8–23 | Identifiant de session |
| 24–31, 32–39, 40–43 | Numéro de séquence, séquence acquittée, longueur exacte de la charge |

Les types 1 à 7 sont HELLO, HELLO_ACK, HEARTBEAT, STATUS, PAUSE, RESUME et STOP ; les types 9 à 12 sont ACK, NACK, STOPPED et ERROR. Le type 8 n'est plus utilisé : il changeait les poids des récompenses pendant un run, et `task.json` est maintenant leur seule source. ERROR contient le diagnostic terminal. STATUS transporte un octet représentant Starting, Running, Paused, Stopping, Saving ou Stopped (0 à 5). ACK distingue la réception de l’application effective. NACK donne le motif du refus. Une commande en vol est retransmise toutes les 120 ms et dédupliquée par séquence. STOP est prioritaire. Le heartbeat est émis toutes les 250 ms. Après 3 s sans superviseur, un worker en pause reprend. Chaque tick lit au plus 16 datagrammes. L’état du processus système confirme la fin, même si le dernier datagramme se perd.

Un run montre d'abord s'il va bien : son état (« training, last update 12 s
ago » ou « stopped »), son temps d'entraînement total (reprises comprises) et
une ligne de santé en clair (« Going well. », ou ce qu'il faut regarder en
premier). Les verdicts viennent de fonctions pures et testées
(`editor/run_health.hpp`) : retour par épisode et sa tendance, précision du
critic (variance expliquée), changement de politique comparé à la cible KL,
échantillons clippés, pas d'acteur sautés. Ce sont des repères pour savoir où
regarder, pas des preuves : seule une évaluation sur des seeds indépendants
dit qu'une politique a appris.

Les sondes marchent pour les trois : FlightControl3D et Blue MAPPO sondent
leurs réseaux toutes les 10 updates (Blue : blocs du graphe acteur, attention
comprise, et couches du critic ; Flight : couches des MLP rl_tools), les
exemples selon `training.json`. Elles ne font que lire : une update sondée
donne exactement les mêmes poids (testé au bit près).

### FlightControl3D et Blue MAPPO sont des projets

`Examples/FlightControl3D/projects/T6`, `PC7` et `Examples/BlueDefense/projects/BluePatrol`
s'ouvrent dans le studio comme les autres et tournent sous `ppokit-run`. Ils lisent
`scenario.json` dans le projet (`"settings"` de `project.json`) et gardent leurs
checkpoints dans `checkpoints/` ; Blue lit aussi `blue_patrol_training.json`.
Son projet principal utilise le réseau partagé éditable `ppokit_graph_network` et
les checkpoints convertis dans `checkpoints/shared/`.

Dans Studio, les réglages numériques et booléens de l'environnement Blue sont
modifiables et validés par son chargeur avant sauvegarde. Son curriculum V3 et
le calendrier progressif de la CI sont des configurations du même moteur
`CurriculumEngine`. La CI ne décide plus des promotions : elle génère au besoin
une configuration canonique puis appelle `ppokit-run`, comme le Studio et la CLI.

BluePatrol s'entraîne et s'évalue avec `ppokit-run` : DLL d'environnement
`blue_environment` (le monde de BlueDefense, P bleus contre N rouges), DLL réseau
d'équipe `ppokit_graph_network` (le learner partagé et les checkpoints convertis),
suite `eval/validation.json` (la campagne de son fichier d'entraînement),
Visualiseur `blue_visualiser` (vue 2D de dessus dans ppokit-viewer : ce que la
mini-carte tactique de l'ancien PPO.exe montrait, plus les lidars et les explosions de sa vue 3D).
Son inférence est un `ppokit-run play` de l'acteur de production, épisode après
épisode ; le studio ouvre alors ppokit-viewer sur le monde, et son Stop interrompt l’inférence au prochain pas de simulation.

**Launch settings...** ouvre un panneau défilant par-dessus la zone de travail. Les choix restent actifs pour les lancements de cette fenêtre ; **Done** ou un clic à l’extérieur ferme le panneau. Pour Train, choisir le mode du projet, **Resume checkpoint** ou **From scratch**, puis le budget du projet, un nombre d’updates supplémentaires ou une update cible absolue. Une reprise explicite exige un checkpoint. From scratch archive le run précédent. Les choix d’évaluation et d’inférence sont indépendants ; les références détaillées sont regroupées sous **Policy reference details**. Pour un projet muni d’un Visualiseur, Train ouvre automatiquement sa vue. Celle-ci montre les épisodes collectés à la vitesse de l’entraînement ; elle peut rester figée pendant l’optimisation et les sauvegardes, puis reprendre à la collecte suivante. Le bouton **Open viewer** de la section Run permet de la rouvrir pendant le run.

La page **Task** montre le contrat de la tâche. Le type de chaque action s’y choisit (**Kind** : continuous, on/off, choice) ; une confirmation liste les modèles enregistrés qui ne conviendront plus et rappelle que la bibliothèque d’environnement doit être recompilée et que l’acteur a besoin d’une tête du nouveau type. `ppokit-run` refuse de démarrer tant que ce n’est pas fait.

Les sélecteurs **Evaluation policy** et **Inference policy** mémorisent chacun le choix du lancement dans la fenêtre du projet. Le choix par défaut suit `project.json`, y compris depuis une commande CLI sans sélecteur. Un `--model` ou un `--policy` explicite peut le remplacer. **LATEST** ouvre l’acteur du dernier entraînement. **BEST** ouvre le BEST du projet (`checkpoints/best`). Sans sélection, l’inférence joue le BEST s’il existe et l’acteur du dernier entraînement sinon ; l’évaluation évalue l’acteur du dernier entraînement. **Custom file** ouvre le chemin choisi. Les rôles immuables supplémentaires sont déclarés dans `models.json`. Le runner vérifie le digest de chaque référence, y compris lorsqu’on la sélectionne par son chemin. La console affiche le rôle, le chemin résolu, l’update connue, le SHA-256, le contrat et les modules réellement chargés. Le rapport d’évaluation conserve l’origine de la référence. En ligne de commande, utiliser `--model LATEST`, `--model HISTORICAL_BEST` ou un autre rôle déclaré.

Le T-6 et le PC-7 (`Examples/FlightControl3D/projects/T6`, `PC7`) sont des projets
`ppokit-run` : DLL d'environnement `flight_environment`, DLL réseau `ppokit_graph_network`,
Visualiseur `flight_visualiser` (la scène 3D, le profil et les panneaux de
FlightControl3D dans ppokit-viewer), suite `eval/validation.json` (validation et BEST).
Le projet T-6 embarque le BEST 870 de master `c8282b8`, au dernier stage de son curriculum.
Son contrat `t6texan2@8-centreline1200` conserve le guidage de cette génération.
Les scénarios historiques du T-6 340 et du PC-7 610 utilisent l'interception à 2 000 m et le
niveau 11. L’entraînement du PC‑7 démarre vierge. Le Studio peut immédiatement jouer le BEST 610 issu du run 45460292649. Le fichier de référence pour le scénario actuel porte explicitement le contrat à 1 200 m. Les octets des tenseurs correspondent au paquet historique à 2 000 m.
Leur curriculum est le `curriculum.json` du projet, exécuté par `ppokit-run` : un stage
par niveau de l'échelle de départs du scénario (`training.startScale`), que la DLL
reçoit par `apply_curriculum_stage` (`{"level": n}`). Un stage est franchi sur une
fenêtre d'épisodes commencés en vol (métrique `airborne_stopped`, sans valeur pour un
départ au roulage) ; le dernier stage, la tâche complète, n'est jamais quitté
(`"auto_advance": false`). L'état de la DLL (niveau, flux aléatoire des départs) et
la progression du curriculum sont sauvegardés avec chaque checkpoint
(`checkpoints/generation.json`, `checkpoints/environment_state/<update>.json`) et
repris avec lui ; `train --fresh` (ou un entraînement sans checkpoint) archive l'ancien
run dans `checkpoints/archive/run-<date>/` et repart du premier stage. Le LATEST
versionné du T-6 est une telle génération, au dernier stage. Sans curriculum
(`"curriculumEnabled": false`), la DLL s'entraîne sur la tâche complète.

```
ppokit-run train --project Examples/FlightControl3D/projects/T6            # reprend le T-6
ppokit-run eval  --project Examples/FlightControl3D/projects/T6
ppokit-run play  --project Examples/FlightControl3D/projects/T6 --realtime          # le BEST, sinon LATEST
ppokit-run train --project Examples/BlueDefense/projects/BluePatrol --updates 100
ppokit-run eval  --project Examples/BlueDefense/projects/BluePatrol --best
ppokit-run train --project Examples/FlightControl3D/projects/PC7           # premier entraînement du PC-7
ppokit-run play --project Examples/BlueDefense/projects/BluePatrol --realtime --step-seconds 0.004
ppokit-viewer --view <build>/Examples/BlueDefense/Release/blue_visualiser.dll --port 47001
```

Les projets T6 et PC7 déclarent `"runProfile": "environment/1"`. Leur DLL lit
le scénario avec le même parseur que FlightControl3D. En entraînement,
`maxUpdates` donne la cible absolue et `checkpointEvery` la fréquence de
publication. `--updates N` ajoute N mises à jour, `--until-update N` fixe une
cible absolue et `--save-every N` remplace la fréquence. `--resume` exige le
checkpoint du projet. `--fresh` archive le run précédent. En inférence, le
profil choisit les seeds, la taille de la campagne et les départs sur toute la
difficulté. L'évaluation joue jusqu'au niveau du stage en cours.

#### Replays d'évaluation

`ppokit-run eval --replay` enregistre les épisodes de la campagne : après chaque pas, les
groupes `world` de `task.json`, un port par groupe sous le nom du groupe. Le fichier est
écrit à côté du rapport (`checkpoints/evaluation_<suite>.ppkr`). Sans l'option, rien ne
change. Une tâche sans section `world` n'a rien à enregistrer : l'option est refusée.

```
ppokit-run eval --project <projet> --replay
ppokit-viewer --view <visualiseur> --replay <projet>/checkpoints/evaluation_validation.ppkr
```

`ppokit-viewer --replay FICHIER` rejoue le fichier dans la vue du Visualiseur, sans
écouter de port : Espace met en pause et reprend, Droite et Gauche avancent et reculent
d'une image, Haut et Bas doublent et divisent la vitesse, Début recommence.
`--replay-rate N` donne le nombre de pas montrés par seconde à vitesse 1 (10 par défaut).
Une vue rejoue ce qu'elle montre en direct quand ses ports `world` portent les noms des
groupes de `task.json` ; un port qu'elle attend et que le replay n'a pas (rewards, actions)
est simplement absent. Le format du fichier est décrit dans
`include/ppokit/view/replay.hpp` : les suites de zéros des trames y sont comptées plutôt
qu'écrites, parce que les lignes `world` sont surtout des emplacements vides.

L'extension optionnelle est décrite dans
`include/ppokit/environment/run_profile.h`. Un projet qui la déclare exige
les deux symboles versionnés de sa DLL. Les projets sans profil conservent
leurs valeurs de lancement.

### Démarrer un projet : `ppokit-new`

```
ppokit-new lander --into Examples        # écrit Examples/lander/, qui s'entraîne déjà
```

Ajouter `add_subdirectory(Examples/lander)` au build (le studio connaît alors
sa DLL `lander_environment`), puis ouvrir `Examples/lander` dans le studio,
ou en ligne de commande :

```
ppokit-run check --project Examples/lander   # valide task, network, training, curriculum, eval/
ppokit-run train --project Examples/lander   # 100 updates ; relancer continue (--fresh repart)
ppokit-run eval  --project Examples/lander   # seeds indépendants, code 0 si les seuils tiennent
ppokit-run play  --project Examples/lander   # rejoue la politique et affiche chaque épisode
```

Le projet généré fournit une petite DLL d'environnement conforme au SDK, un
graphe acteur/critique éditable et un `curriculum.json`. Il ne crée aucun
learner ou exécutable PPO parallèle : `ppokit-run` fournit entraînement,
évaluation, inférence, journal, reprise exacte et contrôle Studio.
`PPOKit/examples/reach` est la sortie de `ppokit-new reach`, gardée identique
par un test.

### `PPOKit::Artifacts` — fichiers d'artefacts transactionnels

Un lecteur ne voit jamais un checkpoint à moitié écrit :

```cpp
#include "ppokit/artifacts/atomic_file.hpp"

struct PolicyWriter
{
    Policy const& policy;
    void operator()(std::ostream& stream) const { policy.Write(stream); }
};

// `model.txt.tmp` est écrit, puis remplace `model.txt` ; en cas d'échec,
// l'ancien fichier reste intact et une ArtifactWriteError décrit la cause.
ppokit::artifacts::WriteFileAtomically("models/model.txt", PolicyWriter{policy},
    ppokit::artifacts::AtomicWriteOptions{}, "MyExample checkpoint");

// Pour garder la génération précédente à côté (`model.txt.previous`) :
auto const options = ppokit::artifacts::AtomicWriteOptions::KeepingPrevious(".previous");
```

CMake : `target_link_libraries(<cible> PRIVATE PPOKit::Artifacts)`.

### `PPOKit::Core` — briques PPO (header-only)

```cpp
#include "ppokit/core/gae.hpp"
#include "ppokit/core/ppo_surrogate.hpp"
#include "ppokit/heads/gaussian.hpp"

// GAE, en remontant la trajectoire : `terminated` coupe le bootstrap,
// `truncated` (limite de temps) le garde mais arrête la trace.
advantage = ppokit::core::GaeStep(reward, value, nextValue, advantage, gamma, lambda, terminated, truncated);

// Politique gaussienne, axe par axe (un axe inactif est simplement sauté).
logPi += ppokit::heads::GaussianAxisLogDensity(sample, mean, logStd);

// Surrogate PPO clippé, puis règle de chaîne vers les sorties de l'acteur.
auto const surrogate = ppokit::core::EvaluateClippedSurrogate(logPi, oldLogPi, advantage, clip);
auto const gradient = ppokit::heads::GaussianAxisLogDensityGradient(sample, mean, logStd);
double const dLossDMean = surrogate.logProbabilityGradient * gradient.mean;
```

CMake : `target_link_libraries(<cible> PUBLIC PPOKit::Core)`.

FlightControl3D et BlueDefense utilisent exactement ces fonctions.

### `PPOKit::Schema` et `ppokit-codegen` — décrire une tâche dans `task.json`

Un fichier `task.json` décrit la forme de ce que l'agent observe et fait :
groupes d'observation (champs nommés, vecteurs, ensembles d'entités masqués),
entrée du critique, groupes d'actions, canaux de récompense. Exemples complets :
[`Examples/FlightControl3D/task.json`](../Examples/FlightControl3D/task.json),
[`Examples/BlueDefense/projects/BluePatrol/task.json`](../Examples/BlueDefense/projects/BluePatrol/task.json).

```json
{
  "schema": "ppokit.task/1",
  "name": "my_task",
  "observation": {
    "own":    { "fields": ["speed", "heading_error"] },
    "lidar":  { "size": 61 },
    "tracks": { "set": { "capacity": 10, "features": 13, "mask": "last" } }
  },
  "actions": { "motion": { "head": "gaussian", "names": ["turn", "acceleration"], "bounds": [-1, 1], "map": "clip" } },
  "rewards": { "Progress": {}, "Crash": { "label": "Crash penalty", "weight": 10 } }
}
```

CMake génère un en-tête de layout à chaque modification du fichier :

```cmake
ppokit_generate_task_layout(TARGET my_target TASK task.json HEADER my_task_layout.hpp)
```

```cpp
#include "my_task_layout.hpp"
using Layout = ppokit::tasks::my_task::TaskLayout;
float const lidarFirst = observation[Layout::Observation::Lidar::Offset];
static_assert(Layout::Action::Size == 2);
```

Une faute dans le fichier est signalée avec son chemin exact :

```
ppokit-codegen: task.json: observation.tracks.set.capacty: unknown key (accepted: capacity, features, fields, mask)
```

#### Poids des récompenses : `task.json` et rien d'autre

`"weight"` d'un canal de `rewards` (1 sans la clé) est le poids de ce canal. `task.json` en
est la seule source, pour PPO comme pour MAPPO :

- `ppokit-run` donne ces poids à chaque environnement qu'il crée (entraînement, évaluation,
  play), pour un run qui démarre comme pour un run qui reprend, et vérifie que
  l'environnement les applique (`ppokit_environment_set_weights` puis
  `ppokit_environment_weights`). Un environnement qui en garde d'autres est refusé, avec le
  nom du canal.
- Rien ne les change pendant un run, et aucune option ne les remplace. Pour changer un
  poids : modifier `task.json` (à la main, ou dans la page Task du studio hors exécution),
  puis lancer ou reprendre.
- Au démarrage, l'entraînement écrit les poids canal par canal (« Reward weights
  (task.json) »). Les poids enregistrés avec un checkpoint (`generation.json`, le journal,
  le manifeste d'un BEST) ne sont que des traces : à la reprise ils sont comparés à ceux de
  `task.json`, la différence est affichée (« was 0.2 in the checkpoint ») et inscrite au
  journal (événement `weights`), jamais restaurée. `eval` et `play` affichent la même
  différence. Les checkpoints d'avant cette règle restent lisibles.
- L'en-tête généré transporte les poids de `task.json` au moment de la compilation
  (`Reward::DefaultWeights`) : ce sont les valeurs de départ d'un environnement utilisé hors
  de `ppokit-run` (tests, outils), jamais un second réglage.
- Les poids ne font pas partie du contrat de la tâche : les modifier garde les modèles
  chargeables et ne demande aucune recompilation.

### Réseaux décrits dans `graph.json`

`graph.json` décrit l'acteur et le critique. Leurs tailles d'entrée et de sortie
viennent de `task.json`, donc les deux fichiers ne peuvent pas se contredire.
Un réseau fourni par ailleurs reste possible (`"model": "external"`). C'est
le cas de l'acteur à attention de BlueDefense, décrit en blocs dans
`graph_blocks.json` (`ppokit.graph/2`, voir `docs/architecture/ppokit-graph-blocks.md`).

```json
{
  "schema": "ppokit.graph/1",
  "actor":  { "model": "mlp", "hidden": { "layers": 2, "width": 128 }, "activation": "tanh",
              "log_std": "state_independent" },
  "critic": { "model": "mlp", "input": "observation", "hidden": { "layers": 2, "width": 128 },
              "activation": "tanh" }
}
```

```cmake
ppokit_generate_networks(TARGET my_target TASK task.json GRAPH graph.json HEADER my_networks.hpp)
```

```cpp
#include <rl_tools/operations/cpu_mux.h>   // d'abord les opérations rl_tools
#include "my_networks.hpp"
using Actor = ppokit::tasks::my_task::networks::Actor::Network<Index, BatchSize>;
```

Les types générés sont exactement ceux que les exemples écrivaient à la main :
le critique de BlueDefense est le même type rl_tools.

Équipe (MAPPO) : le backend commun `ppokit_graph_network` entraîne aussi une
tâche d'équipe (`"agents": {"max": N}` avec N > 1). La section `team_critic`
de `network.json` dit comment il construit l'entrée du critique centralisé à
partir d'un bloc vecteur de l'acteur, calculé pour chaque membre de l'équipe :
sa ligne (nulle une fois détruit), la moyenne et le maximum sur les vivants,
puis les vivants et les membres rapportés à N. Chaque partie remplit un groupe
de `"critic"` de `task.json` :

```json
"team_critic": { "features": "critic_features", "own": "critic.own", "mean": "critic.team_mean",
                 "max": "critic.team_max", "living_fraction": "critic.living_fraction",
                 "team_fraction": "critic.team_fraction" }
```

Les membres d'un épisode sont les agents présents à son premier pas ; une
ligne jamais présente est ignorée (ni action ni mise à jour). Exemple :
`tests/fixtures/team_graph`.

### Entraîner une tâche : collecte, rollout et learner PPO

En mode *Owned*, l'exemple écrit seulement sa tâche (`Reset`, `Step`) et
PPOKit mène la boucle. Le learner rl_tools s'appuie sur les réseaux générés
depuis `graph.json` :

```cpp
#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/nn/operations_cpu_mux.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_generic.h>
#include "my_networks.hpp"
#include "ppokit/backend/rltools/gaussian_mlp_learner.hpp"

using Learner = ppokit::backend::rltools::GaussianMlpLearner<networks::Actor, networks::Critic>;
Learner learner(settings);                      // PpoSettings : gamma, lambda, clip, learning rates…
Learner::Buffer buffer(2048);                   // alloué une fois
ppokit::runtime::RolloutCollector<MyTask, Learner, Learner::Buffer> collector(task, learner);
for (int update = 0; update < 100; ++update)
{
    collector.Collect(buffer);                  // épisodes enchaînés, troncatures bootstrapées
    auto const statistics = learner.Update(buffer);   // pertes, KL, clip fraction, variance expliquée
}
auto const action = learner.Mean(observation);  // politique déterministe
```

Exemple complet : `PPOKit/tests/backend_learner_tests.cpp` (couloir jouet
résolu en 30 updates, de façon reproductible à partir du seed).

### Régler PPO : section `ppo` de `train.json`

Les hyper-paramètres PPO se règlent dans `train.json`, sans recompiler. Un
paramètre absent garde sa valeur par défaut :

```json
{
  "schema": "ppokit.train/1",
  "ppo": { "gamma": 0.995, "rollout_steps": 4096, "actor_learning_rate": 1e-4 }
}
```

```cpp
#include "ppokit/schema/train_schema.hpp"
auto const plan = ppokit::schema::LoadTrainingPlan("train.json");
Learner learner(plan.ppo.Settings());            // PpoSettings
Learner::Buffer buffer(plan.ppo.RolloutSteps());
```

Paramètres : `gamma`, `lambda`, `rollout_steps`, `environments` (copies de
l'environnement qui collectent ensemble, voir plus bas), `minibatch`, `epochs`,
`sequence_length` (pas consécutifs qu'apprend un réseau à mémoire, bloc `gru` ;
16 par défaut, sans effet sur un réseau sans mémoire),
`actor_learning_rate`, `critic_learning_rate`, `clip`, `target_kl` (0 : coupé),
`entropy_coefficient`, `value_coefficient` (poids de la perte de valeur,
utilisé quand le critique partage des couches de l'acteur),
`max_gradient_norm` (0 : coupé ; norme globale maximale des gradients d'un pas
d'optimiseur, comme `clip_grad_norm_` de torch ; réseaux en graphe seulement,
les autres learners refusent une valeur non nulle),
`initial_log_std`, `seed` (catalogue unique, avec
bornes et défauts : `ppokit/core/ppo_parameters.hpp`). Une erreur nomme la
clé et dit quoi corriger : `train.json: ppo.gama: unknown PPO parameter (did
you mean 'gamma'?)`, `ppo.clip: 3 is outside [0.01, 1]`.

Collecter sur plusieurs environnements : `"environments": 4` fait avancer
quatre copies de l'environnement, chacune avec sa graine et ses épisodes.
`rollout_steps` reste le nombre de pas d'une mise à jour, partagé également
(un partage inégal est refusé : `ppo.environments: 3 environments cannot share
1000 rollout steps equally: use rollout_steps 999 or 1002, or a number of
environments that divides the rollout`). `ppokit-run train --threads auto|N`
(dans le studio : réglages de lancement, « Collection threads ») choisit le
nombre de threads qui font avancer ces copies. `auto`, le défaut, mesure les
premiers pas sur un thread, puis prend le plus petit du nombre
d'environnements et du nombre de cœurs seulement si les pas coûtent assez
pour que des threads fassent gagner du temps (`ppokit-run` dit son choix) ;
un environnement très bon marché reste donc sur un thread. Le nombre de
threads ne change pas le résultat, et avec un environnement l'entraînement
est celui d'avant, bit pour bit. Les threads ne font gagner du temps que sur
la part passée dans l'environnement. Les copies
n'avancent en parallèle que si la DLL d'environnement le déclare (`static
constexpr bool ParallelInstances = true;` dans la classe, à n'écrire que si
un pas ne modifie aucune donnée globale ou statique ; l'environnement de
FlightControl3D le déclare) ; sinon elles avancent l'une après l'autre et
`ppokit-run` le dit. Pendant l'entraînement, les blocs Visualiseur regardent
un seul environnement : la liste à côté du bouton de la vue le choisit.
L'évaluation et l'inférence utilisent un environnement. Seuls les réseaux en
graphe collectent sur plusieurs environnements. Détail :
`docs/architecture/ppokit-framework-design.md`, §18.11.

Arithmétique d'Adam (réseaux en graphe) : section `optimizer`, facultative.
`"adam": "reference"` (défaut, epsilon 1e-8) divise les moments par
1 - beta^t ; `"adam": "rltools"` fait les opérations dans l'ordre de
`rl_tools::nn::optimizers::Adam` (epsilon 1e-7 par défaut), pour qu'un
learner en graphe reprenne bit à bit les pas d'un learner rl_tools.
`"epsilon"` remplace l'epsilon par défaut :

```json
{ "schema": "ppokit.train/1", "optimizer": { "adam": "rltools" } }
```

Dans le studio : section « Training » d'un projet (fichier `training.json`).
Paramètres groupés (retours, données par update, taille de
pas, exploration, reproductibilité), infobulle sur chacun (rôle, valeurs
typiques, symptômes, défaut et bornes), curseur logarithmique pour les
learning rates, boutons /2 et x2 pour les tailles, bouton « Use default »,
annuler/rétablir (Ctrl+Z / Ctrl+Y), Ctrl+S. Sous les paramètres, des
remarques en clair : horizon impliqué par gamma, travail d'une update,
minibatch plus grand que le rollout, learning rate très grand… ; un
paramètre concerné par un avertissement est surligné. Le reste du fichier
(la section `optimizer`) est conservé tel quel ; seuls les paramètres choisis
sont écrits.

### Composants DLL boîte noire

Un composant est un bloc calculé par une DLL : PPOKit ne connaît que ses ports
et ses capacités. On l'écrit en C++ avec le SDK (un seul en-tête, aucune
dépendance) :

```cpp
#include "ppokit/component/sdk.hpp"
class Scale final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("scale", 1);
        manifest.Input("x", {"N"}).Output("y", {"N"});   // "N" : fixé par le câblage
        manifest.Trainable();                           // l'optimiseur de PPOKit met à jour ses paramètres
        manifest.Number("initial", 1.0, -10.0, 10.0);   // réglage de graph.json, avec défaut et plage
        return manifest;
    }
    Scale(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& shapes, std::uint64_t seed);
    void Forward(ppokit::sdk::Call const& call) override;
    void Backward(ppokit::sdk::GradientCall const& call) override;   // car Trainable()
    float* Parameters(std::size_t& count) override;
};
PPOKIT_COMPONENTS(Scale)                                // exporte la table C
```

CMake : `add_library(scale MODULE scale.cpp)` +
`target_link_libraries(scale PRIVATE PPOKit::ComponentSdk)`. Dans
`graph.json` :

```json
"components": ["scale"],
"actor": { "nodes": { "scaled": { "type": "component:scale@1", "config": { "initial": 2 } }, ... },
           "edges": [ ["state", "scaled"], ["scaled", "trunk"], ... ] }
```

`"scale"` trouve `scale.dll` ou `libscale.so` à côté de `graph.json` ; dans un
projet, la référence est `"components/scale.dll"`. Un
ensemble (`[N, F]`) est accompagné de son masque, déclaré par `Mask(...)` et
relié tout seul. Règles vérifiées à la lecture, avec un message qui dit quoi
faire : un composant sans gradient doit venir avant tout bloc entraînable ;
port, réglage ou version inconnus listent ce qui existe ; une exception de
la DLL remonte avec son texte (« forward failed: sensor offline »). Pour
l'instant, dans un graphe : une sortie float par composant, et pas de
composant à état (leurs sorties devraient être stockées dans le rollout).
Studio : famille « Custom » du panneau Blocks. Les bibliothèques de
`components/` y sont listées (« Use »), « Add a DLL... » en copie une dans le
projet ; réglages du manifeste dans le panneau du bloc (double-clic).

### Suivre un run : `metrics.jsonl` et le studio

Le journal de run garde, update après update, les statistiques PPO et un
résumé des récompenses par canal (par pas brut et pondéré, par épisode,
cumul). Pour les nouveaux journaux, `episode_return_mean` est la moyenne des
retours effectivement transmis au learner sur les épisodes terminés de chaque
agent. Les contributions par canal restent mesurées avant un éventuel bornage
du total par la tâche. Une ligne JSON est écrite par événement.

```cpp
#include "ppokit/runtime/run_log.hpp"
ppokit::runtime::RewardLedger ledger(weights, 1);          // un flux par agent
collector.Track(&ledger);                                  // la tâche peut exposer LastRewardChannels()
ppokit::runtime::RunLogWriter journal("run/metrics.jsonl", {"my_task", channels, PpoSettingsValues(settings)});
// à chaque update :
journal.WriteUpdate({update, elapsedSeconds, ppokit::runtime::PpoMetrics(statistics), ledger.Summarize()});
```

La colonne « Weight » de l’onglet **Rewards** montre les poids du run, en lecture seule. Les poids d'un run sont ceux de `task.json` à son démarrage ou à sa reprise : l'en-tête du journal les porte, et une reprise après une modification de `task.json` ajoute un événement `weights` (`RunLogWriter::Resume`), que l'historique des poids et les traits verticaux des courbes montrent. Le manifeste de génération conserve le vecteur appliqué, comme trace.

Sondes du réseau : avec `"probes": { "every": 10 }` dans `train.json` (ou la
case « Probe the network blocks » des réglages du studio), une update sur
dix mesure chaque bloc de l'acteur et du critique : dispersion et moyenne
des sorties, part d'unités mortes (ReLU à zéro), part d'unités saturées
(|x| ≥ 0,99), taille du gradient reçu. L'onglet « Probes » du tableau de
bord trace ces mesures par bloc et dit en clair ce qui cloche (« 90 % of
the outputs of 'trunk' are exactly zero… », « Almost no gradient reaches
'encoder'… »). Sondes coupées : coût nul (un test de pointeur par
échantillon, aucune allocation) ; elles ne changent jamais l'entraînement.

```cpp
#include "ppokit/graph/probes.hpp"
ppokit::graph::GraphProbes actorProbes(learner.Actor()), criticProbes(learner.Critic());
if (ppokit::schema::ProbesDue(plan.probeEvery, update)) learner.SetProbes(&actorProbes, &criticProbes);
auto const statistics = learner.Update(buffer);
learner.SetProbes(nullptr, nullptr);
journal.WriteProbes({update, "actor", actorProbes.Summary()});
```

`RunLogWriter::Resume(path, header, updates)` continue le journal d'un run
repris (l'historique au-delà de l'update reprise est retiré). Flight et Blue
écrivent ce journal pendant l'entraînement. Le studio le montre dans la section
« Run » d'un projet (`checkpoints/metrics.jsonl` : courbes par canal,
statistiques PPO, paramètres, avec une infobulle par nom).

### Checkpoints versionnés

Un checkpoint PPOKit commence par une ligne d'identité (`ppokit.artifact/1`) :
type (`training` pour reprendre, `policy` pour l'inférence), tâche et
réseaux (hashes et résumé lisible), nombre d'updates, seed, date.

```cpp
auto const identity = ppokit::schema::ArtifactIdentityOf(task, graphs);
learner.SaveTraining("model/latest.ppokit", identity);   // à une frontière d'update, atomique
learner.LoadTraining("model/latest.ppokit", identity);   // la reprise donne les mêmes poids, au bit près
learner.SavePolicy("model/policy.ppokit", identity);     // l'acteur seul
```

Un checkpoint d'une autre tâche ou d'un autre réseau est refusé en disant
ce qui a changé (« the actor had blocks state:input, trunk:mlp,
policy:gaussian_head; graph.json now has ... (added: extra:dense) »). Un
fichier abîmé laisse le learner intact.

```
ppokit-artifact inspect model/latest.ppokit          # ce qu'il contient
ppokit-artifact check model/latest.ppokit task.json graph.json   # se charge-t-il ?
```

Flight et Blue gardent leurs formats actuels, qu'ils lisent directement
(les modèles en cours se reprennent tels quels).

### Évaluer une politique sur des seeds indépendants

Une suite d'évaluation est un fichier :

```json
{
  "schema": "ppokit.eval/1",
  "suite": "corridor_smoke",
  "seeds": [1001, 1002, 1003],
  "episodes": 2,
  "policy": "deterministic",
  "gates": { "success_rate": ">= 1.0", "mean_length": "<= 8" }
}
```

```cpp
#include "ppokit/eval/evaluator.hpp"
auto const suite = ppokit::eval::LoadEvaluationSuite("eval/smoke.json");
ppokit::eval::RequireDisjointSeeds(suite, trainingSeeds);   // refuse un seed d'entraînement
auto const report = ppokit::eval::Evaluate(suite, MakeTask, learner, maximumSteps);
std::cout << report.ToJson();                               // métriques, gates, épisodes
```

Métriques intégrées : `mean_return`, `success_rate` (épisodes terminés),
`truncation_rate`, `mean_length`. La politique n'est jamais échantillonnée
pendant l'évaluation, ce qui laisse intact le générateur aléatoire de
l'entraînement. CMake : `PPOKit::Evaluation`.

### Scénarios et curriculum

`task.json` déclare ce qui varie d'un épisode à l'autre :

```json
"scenario": {
  "wind_kt":   { "type": "float", "range": [0, 25], "default": 0 },
  "start":     { "type": "enum", "values": ["rolling", "airborne"], "default": "airborne" },
  "gusts":     { "type": "bool", "default": false },
  "opponents": { "type": "int", "range": [0, 10] }
}
```

Le code généré donne un `Scenario` typé (`Layout::Scenario::From(values)`) à la
tâche qui lit ces valeurs.

Le curriculum d'un projet est un seul fichier, `curriculum.json`, déclaré par
`project.json` (`"externalCurriculum": "curriculum.json"`) et exécuté par
`ppokit-run`, du plus facile au plus difficile :

```json
{
  "schema": "ppokit.curriculum/1",
  "id": "reach-distance",
  "stages": [
    { "name": "near", "payload": { "start_distance": [0.2, 0.5] },
      "promotion": { "source": "episode", "metric": "success", "window": 50, "threshold": 0.8 } },
    { "name": "far", "payload": { "start_distance": [0.5, 1.5] },
      "promotion": { "source": "episode", "metric": "success", "window": 50, "threshold": 0.8 } }
  ]
}
```

- `payload` : ce que le stage règle dans l'environnement. Le moteur ne le lit pas : la
  DLL d'environnement le reçoit (`ApplyCurriculumStage` du SDK) entre deux épisodes.
- `promotion` : ce qui fait passer au stage suivant.
  - `"source": "episode"` : le taux de succès d'une fenêtre d'épisodes d'entraînement
    atteint `threshold`. `metric` est un drapeau de `task.json` ; un épisode où il n'a
    pas de valeur (NaN) ne compte pas. La fenêtre repart à zéro après chaque décision.
  - `"source": "evaluation"` : une campagne de la suite `suite` passe, ou sa métrique
    atteint `threshold`.
  - `"source": "updates"` : un budget d'`updates`.
- `"auto_advance": false` garde un stage : le dernier stage d'un curriculum qui doit
  continuer à s'entraîner (la tâche complète) l'utilise ; sinon, franchir le dernier
  stage termine l'entraînement.
- `rehearsal_weights`, `rehearsal_every_blocks` et `block_updates` font rejouer des
  stages précédents à intervalles fixes.

La progression (stage, fenêtre, dernière décision) est publiée avec chaque checkpoint
et reprise avec lui ; un plan modifié en cours de run est refusé à la reprise.
`"curriculumEnabled": false` coupe le curriculum sans perdre sa progression.

`play` et `eval` jouent le stage où en est l'entraînement (l'état sauvegardé avec la
politique). `--curriculum-stage NOM` leur fait jouer un autre stage du curriculum du
projet : son `payload` est appliqué à l'environnement par-dessus cet état, sans rien
changer à la progression de l'entraînement.

```
ppokit-run play --project Examples/lander --curriculum-stage far
ppokit-run eval --project Examples/lander --curriculum-stage far
```

## Organisation

```
PPOKit/
  include/ppokit/<module>/   en-têtes publics, sans rl_tools ni GUI
  src/<module>/              implémentations
  tests/                     tests sans dépendance, lancés par CTest
```
