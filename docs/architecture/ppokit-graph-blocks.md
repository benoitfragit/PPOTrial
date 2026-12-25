# PPOKit — graphes de blocs (encodeurs, attention, pooling)

> Statut : conception validée et implémentée.
> Complète la §5.2 de [`ppokit-framework-design.md`](ppokit-framework-design.md).

## Pourquoi

`ppokit.graph/1` ne décrit que des MLP. Les réseaux réellement utiles, comme
l'acteur à attention de BlueDefense, combinent des blocs : encodeur par
entité, attention masquée, pooling, concaténation. L'éditeur doit montrer ces
blocs comme des boîtes reliées par des connecteurs typés. Sans eux, le
framework ne peut pas porter les modèles des exemples.

## Décision : un moteur de graphe PPOKit, chargé à l'exécution

- `ppokit.graph/2` décrit des **nœuds** et des **arêtes entre ports**.
- Le graphe est **construit au chargement** par le moteur de PPOKit, en C++,
  sans recompilation. Les dimensions sont déduites et vérifiées une fois ;
  tous les buffers sont alloués à ce moment ; un pas d'exécution n'alloue
  rien (AGENTS.md).
- Chaque bloc fournit `Forward`, `Backward` (gradient exact) et ses
  paramètres. L'optimiseur (Adam) est commun.
- La voie `ppokit.graph/1` (MLP générés pour rl_tools) reste disponible :
  elle est bit-exacte avec les learners existants de Flight et de Blue.
- Conséquence pour l'éditeur : une boîte ajoutée ou rebranchée est
  utilisable tout de suite, et la même bibliothèque vérifie les formes en
  direct.

## Ports et valeurs

| Type de valeur | Forme | Exemple |
|---|---|---|
| `vector` | `[n]` | features propres, sortie d'un dense |
| `set` | `[capacité, n]` + masque `[capacité]` | pistes rouges, coéquipiers |

Un ensemble transporte toujours son masque : les blocs qui le consomment
ignorent les entités absentes.

## Lots (batch)

Une passe traite `rows` lignes à la fois (une par défaut), dans la limite
réservée par `Graph::Reserve`. Un signal contient alors ses lignes à la
suite : `[lignes, n]` pour un vecteur, `[lignes, capacité, n]` et un masque
`[lignes, capacité]` pour un ensemble. Le nombre de lignes peut changer
d'une passe à l'autre ; rien n'est alloué après `Reserve`.

**Règle : un lot calcule ce que ses lignes calculent une par une, dans le
même ordre, bit à bit** — sorties, gradients des entrées et gradients de
paramètres accumulés. La taille des lots change donc la vitesse et rien
d'autre : mêmes poids, mêmes états Adam, mêmes statistiques, mêmes
checkpoints.

| Où | Réglage |
|---|---|
| Learner mono-agent (`GraphLearnerCore`) | `ReserveBatch(lignes)`, 64 par défaut ; chaque minibatch est découpé en lots |
| Modèles d'équipe (`TeamGraphModels`) | `BatchRows` (64) ; les lignes de remplissage n'entrent pas dans les lots |
| Entrées (`InputBinder::BindRows`) | copie la tranche de chaque observation, ligne après ligne |

- **Couche dense.** Le gain vient d'ici. La somme de chaque sortie garde
  l'ordre de ses termes ; à partir de quelques lignes, la couche lit une
  copie transposée des poids, refaite à chaque passe, pour ajouter le terme
  d'une entrée à toutes les sorties dans une boucle contiguë, que le
  compilateur vectorise. `Dense::ForwardRows` est le seul noyau concerné.
- **Composants DLL.** Un composant est appelé une fois par ligne, avec
  `batch = 1` comme le promet son SDK, et un cache par ligne. Les `forward`
  de toutes les lignes précèdent leurs `backward` : ce dont un `backward` a
  besoin doit être dans le cache, pas dans l'instance.
- **Sondes.** Elles lisent toutes les lignes de la dernière passe.

Suite possible, non développée : remplacer `Dense::ForwardRows` par un
produit matriciel réordonné (BLAS). Il serait plus rapide mais plus bit à
bit ; ce serait une option, jamais le comportement par défaut.

## Blocs de la première version

| Bloc | Entrées | Sortie | Paramètres |
|---|---|---|---|
| `input` | groupe de `task.json` (`from`) | `vector`, ou `set` si le groupe est un ensemble masqué | — |
| `dense` | `vector[n]` | `vector[width]` | `width`, `activation` (`tanh`, `relu`, `identity`) |
| `mlp` | `vector[n]` | `vector[width]` | `layers`, `width`, `activation` |
| `entity_encoder` | `set[c, n]` | `set[c, width]` | `width`, `activation` ; mêmes poids pour chaque entité ; `encode_absent` (booléen, défaut faux) : encode aussi les entités absentes (sinon lignes nulles) |
| `masked_attention` | `query: vector[d]`, `set: set[c, d]` (+ `keys: set[c, d]`) | `vector[d]` | `keys` (booléen, défaut faux) ; score `q·k/√d` (`k` = `keys` s'il existe, sinon l'entité), softmax sur les entités présentes, sortie = moyenne pondérée de `set`, zéro si l'ensemble est vide ; `mask_fill` (nombre fini) : le score d'une entité absente reçoit cette valeur en plus, et le softmax porte sur toutes les entités |
| `masked_pool` | `set[c, n]` | `vector[n]` | `mode` : `mean` ou `max` ; zéro si l'ensemble est vide ; en cas d'égalité au max, le gradient est partagé ; `mask_fill` (`max` seulement) : une entité absente compte pour cette valeur (l'ensemble vide donne la valeur) |
| `conv1d` | `vector[canaux × longueur]` | `vector[filters × longueur de sortie]` | `filters`, `kernel` ; `channels` (défaut 1), `stride` (défaut 1), `padding` (`none` par défaut, `zero`, `circular`), `activation` ; voir « Convolution » |
| `conv2d` | `vector[canaux × hauteur × largeur]` | `vector[filters × hauteur de sortie × largeur de sortie]` | `height`, `width`, `filters`, `kernel` (carré) ; `channels` (défaut 1), `stride` (défaut 1), `padding` (`none` par défaut, `zero`, `circular_width`), `activation` ; voir « Convolution » |
| `gru` | `vector[n]` | `vector[width]` | `width` : taille de la mémoire, qui est aussi la sortie ; voir « Mémoire » |

`encode_absent` et `mask_fill` reproduisent les réseaux qui masquaient par valeur de
remplissage (`masked_fill` ; les agents rouges RLMission : −1e9) : sans aucune entité présente, la
valeur se propage comme dans l'ancien réseau au lieu de donner des zéros ; avec une
entité présente, les absentes ne pèsent rien. Ils font partie de l'identité du réseau.
| `concat` | `in1 … inK: vector` | `vector[Σ]` | — |
| `select` | `vector[n]` | `vector[k]` | `indices` : caractéristiques retenues, dans l'ordre (ex. un scalaire d'un groupe) |
| `concat_sets` | `in1 … inK: set[c_i, n]` | `set[Σc, n]` | — ; masques concaténés (ex. pistes amies puis objectif, vues comme un seul ensemble) |
| `gaussian_head` | `vector[n]` | moyennes `[n]` | `log_std` : `parameter` (défaut : appris, indépendant de l'état, valeur initiale `PpoSettings::initialLogStd`) ou `state` (couche dense de la même entrée, bornée par `log_std_min` et `log_std_max`, obligatoires ; pas de gradient hors bornes) |
| `bernoulli_head` | `vector[n]` | logits `[n]` | — |
| `categorical_head` | `vector[n]` | logits `[Σ K]` | — ; un logit par catégorie de chaque action catégorielle de `task.json` (`"categories": K`), une action après l'autre |
| `value` | `vector[1]` | valeur | — |
| `component:<nom>@<version>` | ports du manifeste | ports du manifeste | DLL boîte noire (§12 de la conception) |

## Exemple : l'acteur de BlueDefense

```json
{
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own":        { "type": "input", "from": "observation.own" },
      "red":        { "type": "input", "from": "observation.red_tracks" },
      "red_embed":  { "type": "entity_encoder", "width": 8, "activation": "tanh" },
      "red_query":  { "type": "dense", "width": 8, "activation": "tanh" },
      "red_attend": { "type": "masked_attention" },
      "red_mean":   { "type": "masked_pool", "mode": "mean" },
      "red_max":    { "type": "masked_pool", "mode": "max" },
      "features":   { "type": "concat" },
      "trunk":      { "type": "mlp", "layers": 2, "width": 128, "activation": "tanh" },
      "policy":     { "type": "gaussian_head" }
    },
    "edges": [
      ["red", "red_embed"], ["own", "red_query"],
      ["red_query", "red_attend.query"], ["red_embed", "red_attend.set"],
      ["red_embed", "red_mean"], ["red_embed", "red_max"],
      ["own", "features.in1"], ["red_attend", "features.in2"],
      ["red_mean", "features.in3"], ["red_max", "features.in4"],
      ["features", "trunk"], ["trunk", "policy"]
    ]
  }
}
```

Une arête relie `nœud` (sortie par défaut) à `nœud.port`. Le nom seul d'un
nœud vise son unique entrée.

Les attributs `keys`, `log_std: state` et `share` n'entrent dans l'identité
du réseau (texte canonique) que lorsqu'ils sont utilisés : les réseaux et
checkpoints existants gardent leur identité.

## Convolution (`conv1d`, `conv2d`)

Un `conv1d` cherche le même motif local à toutes les positions d'une ligne :
les distances d'un lidar, un profil, une courte histoire. Il n'y a pas de
nouveau type de signal : le bloc lit un `vector` et dit comment le découper.

- **Entrée** : `channels` lignes de même longueur, **l'une après l'autre**
  (toutes les positions du canal 1, puis celles du canal 2…). La largeur de
  l'entrée doit être un multiple de `channels`.
- **Sortie** : les `filters` lignes de sortie, l'une après l'autre. Un
  second `conv1d` branché derrière prend donc `channels` = les `filters` du
  premier.
- **`kernel`** : positions lues à la fois par un filtre (au plus la longueur
  d'un canal). **`stride`** : pas entre deux sorties.
- **`padding`** : ce que le filtre lit au-delà des deux bouts.
  `none` : rien, la sortie perd `kernel - 1` positions. `zero` : des zéros,
  `kernel - 1` en tout (la moitié arrondie par défaut avant, le reste
  après). `circular` : l'autre bout de la ligne, pour un anneau comme un
  lidar sur 360°. Avec `zero` et `circular`, un pas de 1 garde la longueur.
- Longueur de sortie : `(longueur + padding - kernel) / stride + 1`
  (division entière).
- Poids `[filters × channels × kernel]` et biais `[filters]`, initialisés
  comme une couche dense (uniforme ± 1/√(channels × kernel)).
- `filters` et `kernel` sont obligatoires. Un `graph.json` qui n'écrit pas
  `padding` vaut `none` ; la palette du studio, elle, propose `zero` (la
  longueur est gardée) et écrit tous les réglages dans le fichier.

```json
"lidar":  { "type": "input", "from": "observation.lidar" },
"scan":   { "type": "conv1d", "filters": 8, "kernel": 5, "padding": "circular", "activation": "tanh" },
"deeper": { "type": "conv1d", "channels": 8, "filters": 8, "kernel": 3, "stride": 2, "padding": "circular" },
"trunk":  { "type": "mlp", "layers": 2, "width": 64 }
```

Avec 61 distances : `scan` donne `vector[488]` (8 filtres × 61 positions),
`deeper` `vector[248]` (8 × 31). Le studio affiche ce découpage sous le nœud
et dans l'inspecteur (« 8 filters x 61 positions »).

Un `conv2d` fait la même chose sur une grille : les distances d'un lidar par
couche de site (lignes) et par azimut (colonnes), une carte locale.

- **Entrée** : `channels` grilles de `height` lignes de `width` valeurs,
  l'une après l'autre, chacune **ligne après ligne**. `channels × height ×
  width` doit être la largeur de l'entrée : le message d'erreur le rappelle
  tant que `height` et `width` ne sont pas ceux de l'entrée.
- **Sortie** : les `filters` grilles de sortie, rangées de la même façon.
- **`kernel`** : côté du noyau carré (au plus la hauteur et la largeur d'un
  canal). **`stride`** : pas, sur les deux axes.
- **`padding`** : `none` (la sortie perd `kernel - 1` lignes et colonnes),
  `zero` (des zéros sur les quatre côtés) ou `circular_width` : les colonnes
  forment un anneau (l'azimut d'un lidar) et des zéros entourent les lignes
  du haut et du bas. Avec `zero` et `circular_width`, un pas de 1 garde la
  grille.
- Poids `[filters × channels × kernel × kernel]`, rangés ligne après ligne,
  et biais `[filters]`, initialisés uniformément ± 1/√(channels × kernel²).
- `height`, `width`, `filters` et `kernel` sont obligatoires ; comme pour
  `conv1d`, `padding` absent vaut `none` et la palette propose `zero`. Une
  grille ne se devine pas : la palette part de 3 × 3, à régler sur l'entrée.

```json
"lidar": { "type": "input", "from": "observation.lidar" },
"scan":  { "type": "conv2d", "height": 4, "width": 36, "filters": 8, "kernel": 3, "padding": "circular_width" },
"trunk": { "type": "mlp", "layers": 2, "width": 64 }
```

Avec 4 couches de 36 rayons (144 valeurs, couche après couche) : `scan`
donne `vector[1152]`, affiché « 8 filters x 4 rows x 36 columns ». Avec
moins de lignes que `kernel`, un `conv1d` dont les `channels` sont les
lignes fait l'affaire.

Les bords sont traités une fois par ligne, en la recopiant entre ses marges :
les boucles de calcul parcourent ensuite des positions contiguës, sans test.
Comme pour les autres blocs, un lot calcule ce que ses lignes calculent une
par une, bit à bit, et une passe n'alloue rien. Les paramètres du bloc
entrent dans l'identité du réseau ; les réseaux qui n'en ont pas gardent la
leur.

## Mémoire (`gru`)

Un bloc `gru` se souvient des pas précédents de l'épisode : sa sortie dépend
de son entrée et de son état, et cette sortie est l'état du pas suivant. On
l'utilise quand une observation ne dit pas tout (une cible sortie du champ
des capteurs, une vitesse à déduire de positions). Avec des observations
complètes, un `dense` coûte moins et apprend plus vite.

```json
"seen":   { "type": "mlp", "layers": 1, "width": 32 },
"memory": { "type": "gru", "width": 32 },
"policy": { "type": "gaussian_head" }
```

Le calcul est celui d'un GRU, convention de PyTorch, pour une entrée `x` et
un état `h` :

```
r  = sigmoid(Wxr x + bxr + Whr h + bhr)        porte de remise à zéro
z  = sigmoid(Wxz x + bxz + Whz h + bhz)        porte de mise à jour
n  = tanh(Wxn x + bxn + r * (Whn h + bhn))     candidat
h' = (1 - z) * n + z * h                       état suivant = sortie
```

Poids et biais sont tirés uniformément dans ±1/√width. Le bloc n'a pas
d'activation à choisir et ne se partage pas (`share`).

**L'état n'est pas un paramètre.** Il appartient à celui qui exécute le
réseau, par flux (un par environnement ; en équipe, un par agent) :

- le graphe dit ce qu'il porte (`Graph::StateSize`, les états de ses `gru`
  l'un après l'autre) ; on lui donne l'état de départ de chaque ligne
  (`Graph::BindStates`) et on lit l'état suivant (`Graph::ReadStates`) ;
- l'état repart de zéro au début de chaque épisode, à l'entraînement comme
  quand la politique joue (`ppokit_policy_reset`, §18.2 de la conception) ;
- il n'est pas sauvegardé : un checkpoint garde les poids du bloc, et
  l'entraînement repris ouvre de nouveaux épisodes ;
- sans état donné (outils, sondes), chaque ligne part de l'état nul.

**Apprentissage par séquences** (`ppo.sequence_length`, 16 par défaut). Le
learner enregistre, pour chaque pas collecté, l'état dont il est parti. À la
mise à jour il coupe les pas de chaque environnement en séquences de
`sequence_length` pas consécutifs, mélange les séquences, et compose chaque
minibatch de séquences entières (environ `minibatch` pas, une séquence au
moins). Une séquence traverse le réseau dans l'ordre du temps : elle part de
l'état enregistré à son premier pas, pris comme une constante, repart de
l'état enregistré (nul) là où un épisode commence en son milieu, et le
gradient remonte le temps à l'intérieur de la séquence (rétropropagation à
travers le temps, tronquée à la séquence). Avec les poids de la collecte, ce
calcul redonne bit à bit les log-probabilités et les valeurs collectées.

**Exception à la règle des lots.** Les lignes d'une même séquence dépendent
les unes des autres : la règle « un lot = ses lignes une par une » vaut entre
séquences, pas entre les pas d'une séquence. Plusieurs séquences dans une
passe calculent ce qu'elles calculent une séquence à la fois, bit à bit ; le
nombre de lignes par passe change donc toujours la vitesse et rien d'autre.
Les gradients de paramètres s'accumulent séquence après séquence, chacune de
son dernier pas à son premier. Les autres blocs ne changent pas, et un réseau
sans `gru` ne prend aucun de ces chemins : même calcul, même coût, même
identité qu'avant.

**En équipe (MAPPO).** La mémoire vit dans l'acteur partagé : le learner
d'équipe tient un état par agent de chaque environnement, remis à zéro au
début de l'épisode de l'équipe, et l'enregistre à chaque pas. La mise à jour
entraîne l'acteur sur les séquences de chaque agent (les lignes d'un agent
absent de l'épisode n'en font pas partie ; un agent détruit garde sa
mémoire, sans entraîner l'acteur) ; le critique s'entraîne sur les mêmes
lignes. Le critique centralisé n'a pas de mémoire propre : un `gru` y est
refusé à la lecture de `network.json`, avec la marche à suivre. Il lit le
bloc de l'acteur nommé par `team_critic`, qui peut être le `gru` lui-même ou
un bloc en aval : il voit alors la mémoire de chaque agent. Pour une équipe,
`sequence_length` va de 1 à `minibatch`. Quand la politique joue, un agent
qui arrive en cours d'épisode part d'une mémoire nulle.

Limite : un `gru` lit un `vector`.

## Critique qui partage des couches de l'acteur

Un nœud `dense`, `mlp` ou `entity_encoder` du critique peut porter
`"share": "<nœud de l'acteur>"` : il utilise alors les paramètres de ce nœud
(même type, mêmes tailles, même activation, mêmes formes d'entrée ; sinon
l'erreur le dit). C'est le tronc commun acteur-critique des anciens agents
torch (RLMission, RLSNA). L'apprentissage devient joint, comme
`ppo.cpp` : un seul Adam sur les paramètres de l'acteur et ceux, non
partagés, du critique ; perte = acteur + `value_coefficient` × MSE −
`entropy_coefficient` × entropie ; les gradients de la copie du critique
s'ajoutent à ceux de l'acteur avant le pas, puis la copie reprend les valeurs
de l'acteur. `critic_learning_rate` doit alors valoir `actor_learning_rate`.
Le checkpoint écrit une section `adam` (au lieu de `actor_adam` et
`critic_adam`) ; la garde KL saute le pas entier. `max_gradient_norm`
(comme le `clip_grad_norm_(…, 0.5)` de l'ancien PPO torch) borne la norme
globale des gradients de cet optimiseur unique, après la somme des gradients
partagés. Dans le studio : case
« Separate keys » de l'attention, choix du log-std de la tête gaussienne,
et sélecteur « Share » sur les couches du critique.

## MAPPO : mêmes blocs, pour l'acteur et le critique

- **Acteur partagé** : un seul graphe, appliqué à l'observation de chaque
  agent (rôle compris, via un groupe d'entrée). Les agents détruits sont
  exclus de l'apprentissage par l'indicateur `learnable` du rollout.
- **Critique centralisé** : un graphe dont les entrées peuvent être des
  **ensembles d'agents** (alliés, adversaires) avec masque des vivants. Un
  `entity_encoder`, puis une `masked_attention` (requête issue de l'agent
  évalué) et des `masked_pool`, le rendent invariant à l'ordre et au nombre
  d'agents (capacités 1..9 Bleus et 0..10 Rouges, AGENTS.md).
- Le critique de Blue, aujourd'hui `own`, `mean` et `max` concaténés (470
  entrées), s'écrit ainsi avec `masked_pool` : c'est la même idée,
  généralisée et apprise de bout en bout.

## Vérifications à la construction

Chaque erreur nomme le nœud et le port, comme pour les autres fichiers :
- type de nœud inconnu, paramètre manquant ou hors domaine ;
- port inexistant, port d'entrée non relié ou relié deux fois ;
- `vector` branché sur un port qui attend un `set`, et inversement ;
- dimensions incompatibles (`masked_attention` : requête et entités de
  même largeur ; tête de la bonne taille pour les actions de `task.json` ;
  `conv1d` : entrée multiple de `channels`, `kernel` au plus long comme un
  canal ; `conv2d` : entrée égale à `channels × height × width`, `kernel` au
  plus grand comme la grille ; `gru` : `width` manquant ou nul) ;
- cycle ;
- nœud dont la sortie n'est utilisée par personne.

## Preuves attendues

1. Chaque bloc : gradients comparés aux différences finies, masques
   (entités absentes, ensemble vide), absence d'allocation par pas.
2. Graphe complet : gradient de bout en bout aux différences finies.
3. Apprentissage : le couloir jouet, puis une tâche jouet à ensemble
   d'entités où l'attention est nécessaire.
4. Blue : le graphe ci-dessus, chargé avec les poids d'un checkpoint de
   l'acteur écrit à la main, doit donner les mêmes actions à une tolérance
   fixée. Ce n'est pas du bit à bit, car l'ordre des calculs diffère
   (décision B). Ensuite seulement, l'acteur écrit à la main pourra être
   remplacé. **Fait** : `Examples/BlueDefense/Agents/BluePatrol/graph_blocks.json`
   décrit l'acteur réel (entrée compacte v7 comprise, grâce à `select` et
   `concat_sets`) ; `graph_actor_parity_tests` copie les poids rl_tools et
   compare moyennes et gradients sur un lot complet : écart relatif ≤ 4e-7.
   **Remplacement fait** : l'acteur de production de BlueDefense est calculé
   par ce graphe (stockage rl_tools inchangé, donc checkpoints, migrations et
   modèle de production compatibles sans conversion) ; l'ancien code est
   gardé comme oracle de test dans `Examples/BlueDefense/tests/reference/`.
   **Retiré depuis** : l'acteur, le critic et le learner écrits pour BlueDefense, avec
   `graph_blocks.json` ; BluePatrol s'entraîne et joue par `ppokit_graph_network`.
5. Éditeur : imnodes affiche ces nœuds et ports, et la même validation
   s'exécute en direct.
6. Lots : égalité stricte entre un lot et ses lignes une par une, pour
   chaque bloc (`graph_blocks_tests`), pour un graphe de tous les blocs et
   des lots de tailles variables (`graph_engine_tests`), à travers des
   composants (`component_tests`), pour un entraînement complet quel que
   soit le nombre de lignes par lot (`graph_learner_tests`) et pour les
   modèles d'équipe (`hosted_trainer_tests`).

## Éditeur (PPOKit studio)

`ppokit-studio <task.json> <graph.json>` ouvre le graphe dans une fenêtre :
palette des blocs (infobulle sur chacun), un onglet par réseau, fils tirés
d'une sortie vers une entrée (carré orange : ensemble d'entités), formes
inférées affichées sous chaque nœud. La validation tourne après chaque
modification avec le même code que l'entraînement : la barre d'état dit si
le graphe s'entraîne tel quel, sinon le nœud, le port ou le fil fautif passe
en rouge avec le message, et « Show » le centre. Les positions vont dans
`<graph>.layout.json`, à part, pour que les diffs de `graph.json` ne montrent
que le réseau. `ppokit-studio --check` valide sans fenêtre.

Le modèle (`PPOKit::Editor`, `GraphDocument`) ne dépend pas d'ImGui ; la vue
(`GraphEditorView`) le dessine et ne contient aucune logique de réseau.

## Ordre de réalisation

1. Moteur et blocs vectoriels (`input`, `dense`, `mlp`, `concat`, têtes),
   avec les tests de gradient.
2. Ensembles : `entity_encoder`, `masked_attention`, `masked_pool`.
3. Schéma `ppokit.graph/2`, inférence des formes, messages d'erreur.
4. Learner PPO sur le moteur de graphe (même interface que
   `GaussianMlpLearner`), têtes gaussiennes et Bernoulli.
5. Parité avec l'acteur Blue, puis éditeur.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit. All rights reserved.
SPDX-License-Identifier: LicenseRef-AllRightsReserved -->
