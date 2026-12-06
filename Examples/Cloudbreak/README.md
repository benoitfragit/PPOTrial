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
| M3 | Rewards (un canal = une fonction des états avant et après le pas), stages du bloc A (`1v0-fly`, `1v0-patrol`, `2v0`, `3v0`), suite `validation`, smokes sous `ppokit-run`, `play` et `eval` à un stage choisi | fait | Debug et Release Linux, CTest entier (115 tests) : un test par canal, cohérence des rewards, checkpoints identiques avec 1 et 2 threads, reprise, évaluation, inférence, smoke de chaque stage ; TSan (2 environnements, 2 threads, 3v0) sans alerte ; smoke local : `1v0-fly` appris et promu en 15 updates |
| M4 | Visualiser 3D (observateur `cloudbreak_watch` et vue `cloudbreak`), trois caméras, replays génériques (`ppokit-run eval --replay`, `ppokit-viewer --replay`) | fait | Debug et Release Linux, CTest entier (116 tests) : la vue reçoit les trames d'un entraînement, rejoue le replay d'une évaluation, change de caméra à la souris (table de dessin enregistreuse) ; format du replay, compaction et lecteur testés dans `PPOKitViewTests` et `PPOKitRunTests`. **Non vérifié : le rendu à l'écran** (`ppokit-viewer` ne se construit que sous Windows ; sa compilation est vérifiée par la CI) |
| M5 | Workflow CI `cloudbreak-training.yml` (smoke et entraînement reprenable en trois jobs), script `tools/cloudbreak/train_segment.sh` commun à la CI et au local | fait | Script lancé en local (Release Linux) : mode `smoke` (stage `3v0`, 3 updates puis reprise), deux segments enchaînés d'une minute avec reprise par les checkpoints du précédent (promotion `1v0-fly` → `1v0-patrol`, verdict des gates), `confirm_only`, refus des demandes incohérentes. Job `smoke` sur GitHub : **vert** (label `cloudbreak-smoke`, run 47147835288 : build et tests Linux, smoke du stage `3v0`, artefact publié) |
| M6 | Ballistics (balle, `TracerGun`, `RangeTable`), Combat (segment contre sphères), règles du tir dans le jeu, `ScriptedPilot` (tactiques et lois de pilotage), types de Rouges `drone`, `sentinel`, `fighter`, rewards de combat, observation des ennemis et du canon, stages B (`1v1`, `2v1`, `2v2`) | fait | Debug et Release Linux, CTest entier (123 tests) : balistique (avantage de l'altitude et de la vitesse, traînée, armement, létalité), cadence imposée, touches, tir ami, avion abattu, portée du canon, lois de pilotage sur le vrai modèle de vol (tenue, virage, montée, domaine de vol), tactiques (qui tire et quand, poursuite, riposte, retour dans l'arène), épisodes entiers, un test par canal de combat, cohérence des poids, symétrie des camps (observation et rewards), erreurs de configuration des armes et des types ; smoke de chaque stage ; TSan (`2v2`, 2 environnements, 2 threads) sans alerte après correction (décision 49) |
| M7 | Objectif au sol détruit au tir, zones hostiles (`ZoneHazard`), tactique `striker`, coordinations `pincer` et `cover`, PC-7 et arme légère, types `striker`, `escort`, `wolf`, `pc7_fighter`, stages C à E (de `2v2-objective` à `9v9`, arène et durée selon la taille), rewards d'objectif et de zone, observation des objectifs, lidar des zones, métriques ; **trim par altitude** et propulsion stabilisée au départ ; 26 portes par tour | fait | Debug et Release Linux, CTest entier : règles de l'objectif et des zones, validation des placements, un test par canal, symétrie des camps, frappes d'objectif et coordinations sur le vrai modèle de vol (domaine de vol tenu), trim tenu à toute altitude pour le T-6 et le PC-7, smoke de chacun des 23 stages dont `9v9` ; pas par seconde mesurés (voir Mesures) |
| M8 | Self-play : `FrozenPolicyPilot` (BEST figé, sinon LATEST figé), objectif par camp et zones symétriques, suite de promotion à deux gates, métriques `duel`, `scripted_success`, `selfplay_generation`, `selfplay_stage_generation`, stages F (`sp-3v3`, `sp-6v6`, `sp-9v9`) | fait | Debug et Release Linux, CTest entier (143 tests) : payload `frozen`, disposition symétrique contre le figé, choix et gel de l'adversaire sur fichiers, puis de bout en bout avec une politique entraînée par `ppokit-run` (empreinte dans l'état des deux environnements, décisions déterministes et symétriques entre les camps, changement d'adversaire quand un BEST apparaît, refus d'un BEST modifié, d'une politique d'un autre contrat et d'un fichier quelconque, rapport d'évaluation). Smoke des 26 stages, `sp-9v9` compris. TSan : `sp-3v3` (2 environnements, 2 threads, adversaire figé), `3v3-zones`, le smoke d'entraînement et le test de self-play, sans alerte. `ppokit-run play --curriculum-stage sp-9v9` joue un épisode |
| Fin | LATEST du smoke local du bloc A commité, « Tester sans entraîner », prise en main en quatre commandes | fait | Les trois commandes de « Tester sans entraîner » à partir de la deuxième (build, puis `play` d'un 9v9), `play` d'un `sp-9v9`, et la reprise de l'entraînement sur une copie du projet tel qu'il est commité (sans `best/`) |

Non vérifié à ce stade : ouverture dans `ppokit-studio` et rendu dans `ppokit-viewer` (ces
deux programmes ne se construisent que sous Windows dans ce dépôt ; la CI les compile, mais
personne n'a encore regardé l'écran).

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
| 20 | M3 | Un Bleu reçoit les rewards d'un pas s'il a agi dans ce pas (vivant avant le pas) ; les canaux d'équipe vont à ces Bleus-là | « Bleus vivants » du §8 : au pas où le dernier Bleu tombe, il reçoit sa perte et la défaite |
| 21 | M3 | `ControlEffort` vaut −min(‖Δu‖², 1) par seconde | Le §8 demande à la fois « −‖Δu‖² » et une valeur dans [−1, 0] |
| 22 | M3 | Au stage `1v0-fly` (sans mission) les canaux de patrouille (`PatrolTracking`, `LapCompleted`, `FormationKeeping`) sont éteints et `Timeout` ne pénalise pas la limite de temps | « Le stage `1v0-fly` n'a pas de mission : il se juge sur la tenue du vol » ; tenir 60 s est le but |
| 23 | M3 | Une perte par modèle de vol non fini compte comme une sortie d'arène (`OutOfArena`) | Cas pathologique sans cause propre dans la liste des métriques |
| 24 | M3 | `config/rewards.json` porte le γ des potentiels ; un test vérifie qu'il est celui de `training.json` | L'environnement ne lit pas `training.json` ; un seul γ doit servir aux deux |
| 25 | M3 | Extension générique de `ppokit-run` : `play` et `eval` acceptent `--curriculum-stage NOM` (lu dans le curriculum du projet, appliqué par-dessus l'état sauvegardé) ; testé dans `PPOKitRunTests`, sans effet sans l'option | §16 : `play` et `eval` refusaient l'option |
| 26 | M3 | Promotion de `1v0-fly` sur une fenêtre de 40 épisodes d'entraînement (`flight_held` ≥ 0,8) ; des stages suivants par la suite `validation` (`success.rate` ≥ 0,75, 10 graines) | §9 du prompt ; seuils à confirmer à la calibration |
| 27 | M3 | Chaque stage du `curriculum.json` a son smoke CTest, généré depuis le fichier (`Cloudbreak_stage_smoke_<stage>`) | §14 : « un smoke passe à chaque stage » ; un stage ajouté est couvert sans rien écrire |
| 28 | M3 | **À relire avant le long entraînement** : avec γ = 0,995 à 10 Hz l'horizon est d'environ 20 s, alors qu'un tour d'hippodrome dure environ 2 min. `LapCompleted` et `MissionOutcome` ne se voient donc qu'en fin de tour, et les potentiels (`PatrolTracking`) ne poussent pas à avancer le long de la piste | Constat de conception, pas un bug : le test « le comportement attendu rapporte plus » n'est vrai en retour actualisé qu'une fois le tour à portée d'horizon. Pistes, sans décision prise : γ plus proche de 1 (le T6 est à 0,999), ou un signal de progression à valider par Benoît (aucun canal n'a été ajouté) |
| 29 | M4 | Lignes `world` : la scène (arène, horloge, avions, patrouilles, objectifs, zones, traçantes) est dans la première ligne seulement ; chaque ligne porte le lidar de son Bleu. La scène porte aussi la grille du lidar (rayons, sites, ouverture, portée). La ligne fait 830 valeurs | Répéter la scène dans les 9 lignes alourdissait trames et replays sans rien apporter ; la vue n'a aucune constante du lidar en dur. Révise la taille annoncée à la décision 17 (aucun poids publié ne dépend de `world`) |
| 30 | M4 | Replays, extension générique : `ppokit-run eval --replay` écrit `checkpoints/evaluation_<suite>.ppkr` à côté du rapport, une trame par pas, un port par groupe `world` sous le nom du groupe ; `ppokit-viewer --replay FICHIER` le rejoue (Espace, flèches, Début). Les ports de la vue portent donc les noms des groupes `world` | §11 du prompt. Sans l'option rien ne change ; testé dans `PPOKitRunTests` et `PPOKitViewTests` ; les autres exemples sont intacts |
| 31 | M4 | Dans le fichier de replay, les suites de zéros d'une trame sont comptées au lieu d'être écrites | Les lignes `world` sont surtout des emplacements vides : 10 épisodes de `1v0` passent de 136 Mo à 3,8 Mo. Le lecteur garde les trames compactées en mémoire |
| 32 | M4 | Caméras à la souris : bouton droit pour passer à la suivante (ensemble, poursuite, libre), clic gauche sur un avion pour le suivre, glisser pour tourner, molette pour le zoom | Le prompt dit « une touche » ; l'ABI des vues ne transmet que la souris. Choix réversible sans toucher à l'ABI ; à revoir si Benoît veut le clavier (extension de `PpokitViewInput`) |
| 33 | M4 | Axes de la vue : x = est, y = nord, z = haut (les deux premiers axes du jeu échangés) | §16 demande les axes du repère monde, documentés. La caméra 3D du viewer est directe : tracer (nord, est, haut) tel quel donnerait une image miroir. L'échange garde l'est à droite de qui regarde vers le nord |
| 34 | M4 | Mesure de calibration, hors critère de PR : après `1v0-fly` (promu à l'update 15), 265 updates de `1v0-patrol` (25 min, 1 thread) donnent 0 tour : l'avion tient 300 s en vol sans jamais boucler l'hippodrome (`success.rate` 0, `laps` 0, `flight_held` 1) | Confirme la décision 28 : en l'état, le bloc A ne passera pas `1v0-patrol`. À trancher par Benoît avant le long entraînement (γ, ou signal de progression le long de la piste) |
| 35 | M5 | Le workflow se déclenche par `workflow_dispatch` et, en plus, par le label `cloudbreak-smoke` posé sur une PR (mode `smoke` seulement, dernier stage du curriculum) | Le prompt demande `workflow_dispatch` seul, mais GitHub ne peut pas lancer ainsi un workflow absent de `master` : sans le label, le smoke de M5 ne pouvait pas tourner avant la fusion. Même mécanisme que le label `flight-curriculum`. Réversible : retirer le déclencheur une fois la PR fusionnée |
| 36 | M5 | Un run d'entraînement est découpé en trois jobs enchaînés par `needs` (300 min chacun, 900 au plus) ; chacun reprend l'artefact `cloudbreak-training` du précédent. Toute la logique est dans `tools/cloudbreak/train_segment.sh`, que la CI et un shell Linux lancent de la même façon | §12 : jobs reprenables de moins de 350 min. GitHub n'a pas de boucle de jobs : trois segments fixes. Le script n'appelle que des options existantes de `ppokit-run` ; c'est le moteur natif qui enchaîne les stages |
| 37 | M5 | « Build en cache » : le job `prepare` construit et teste, puis met en cache le runtime (`ppokit-run`, les bibliothèques de Cloudbreak, les données JSBSim) sous une clé qui est le hash des sources. Sources identiques : ni build ni tests | Un cache du dossier de build ne sert à rien après un checkout (toutes les dates changent) ; le runtime est petit et suffit aux jobs d'entraînement |
| 38 | M5 | Verdict d'un run : à la fin du dernier segment, la suite `validation` est jouée sur le LATEST (avec son replay) ; gates non tenues = job en échec (code 3), valeur non finie = job en échec. Le mode `smoke` et les segments intermédiaires ne font que les rapporter | §12 : « le job échoue sur une valeur non finie ou des gates non tenues » ; un smoke de quelques updates ne peut pas tenir les gates |
| 39 | M6 | **γ = 0,999** (au lieu de 0,995), dans `training.json` et `config/rewards.json` | Décision de Benoît (3 décembre, option B) face au constat des décisions 28 et 34. Mesure depuis : voir la décision 51 |
| 40 | M6 | Une seule commande `AircraftCommand` (gouvernes, gaz, demande de tir, mode de patrouille voulu) ; `Game::Step` reçoit les commandes des deux camps et applique les mêmes règles aux deux. Le jeu ne connaît pas les pilotes : l'environnement interroge `ScriptedPilot` puis avance le jeu | Principe 3 du prompt ; dépendances du §4 (les pilotes lisent le jeu, jamais l'inverse) |
| 41 | M6 | `Shared/Combat` ne contient que le test segment contre sphères. Points de vie, tir ami et collisions restent des règles du jeu (`Game/combat_rules`, `Game/rules`) ; `ZoneHazard` arrivera avec les zones (M7) | Ces règles ont besoin des équipes ; une brique sans camp ne peut pas les porter sans abstraction de plus |
| 42 | M6 | Balle : traînée quadratique avec la densité de l'air **au départ du coup**, gardée pour tout le vol ; `RangeTable` calculée au chargement de `weapons/*.json` (vitesse du tireur × site × densité), pour un tireur qui vole dans son axe de tir | 3 s de vol au plus : la densité change peu. La table reste une fonction pure et partagée |
| 43 | M6 | Le canon est servi au pas de décision (0,1 s) : avec `shot_interval_s` = 0,2 une demande continue tire un pas sur deux. Au plus 16 balles en vol par avion, vérifié au chargement de l'arme (`lifetime_s / shot_interval_s`) | Capacités fixes, pas d'allocation dans le pas |
| 44 | M6 | Trois types de Rouges : `drone` (passif : vol droit, demi-tour aux murs), `sentinel` (hippodrome en formation, ne tire pas), `fighter` (patrouille, attaque un Bleu dans son rayon de poursuite ou dès que les Bleus ont tiré). Les gains des lois de pilotage sont dans `aircraft/*.json` (`flight_laws`), les réglages communs des pilotes dans `config/arena.json` (`scripted_pilot`) | « Passifs, puis en patrouille, puis qui ripostent » (§9). L'attaque d'objectif, la coordination et le PC-7 arrivent en M7 |
| 45 | M6 | `RedNeutralization` paie tout Rouge sorti du jeu pendant le pas, quelle qu'en soit la cause | « +1 par élimination » ; un Rouge scripté ne sort pas seul de l'arène par construction |
| 46 | M6 | `Engagement` : Φ = cosinus de l'angle entre le nez et le meilleur ennemi situé dans la portée du canon (0 ≤ P ≤ 1), 0 sinon | Lecture littérale du tableau du §8 ; le potentiel est discontinu aux bords de la portée, comme spécifié |
| 47 | M6 | Observation : `range` d'un ennemi = 2·P − 1 avec saturation douce ; `nose_range` = portée dans l'axe du nez / plus longue portée de l'arme ; `since_shot` rapporté à `shot_memory_s` (5 s) | P du §6 mis à la même échelle que les autres grandeurs ; « P dans l'axe du nez » n'a pas de distance : c'est la portée elle-même qui est donnée |
| 48 | M6 | Fins d'un combat : tous les Rouges hors jeu = victoire ; tous les Bleus hors jeu = défaite, y compris si les deux équipes tombent au même pas | Cas limite non couvert par le prompt ; le plus prudent pour le camp appris |
| 49 | M6 | Correctif trouvé par TSan : le niveau de trace de JSBSim (une variable statique) était réécrit à chaque création d'avion, en concurrence avec les avions des autres environnements. Il est écrit une seule fois par processus | Depuis M6 les avions sont créés au premier épisode qui en a besoin, donc pendant la collecte parallèle |
| 50 | M6 | Métrique `red_type` : index (ordre des noms) du type du premier Rouge de l'épisode | Suffit tant qu'un stage n'a qu'un type ; à revoir en M7 avec les mélanges |
| 51 | M6 | Mesure avec γ = 0,999, hors critère de PR : `1v0-fly` promu, puis environ 255 updates de `1v0-patrol` sans aucun tour (`laps` 0, l'avion tient 300 s) | Sur une demi-heure et un cœur, γ seul ne suffit pas à faire apparaître le tour. L'option A (payer `LapCompleted` porte par porte) reste ouverte : à décider par Benoît |
| 52 | M7 | **Trim par altitude** (demande de Benoît) : chaque avion a une table de trims (assiette, profondeur, **roulis**, gaz) du plancher au plafond, calculée par l'outil `cloudbreak_trim` et enregistrée dans `aircraft/*.json`. Le départ prend le trim de son altitude, et l'action nulle est le trim de l'altitude courante | Mesuré avant : le trim unique du T-6 dérivait de 2,5 m/s à 400 m de son altitude, et le PC-7 partait en cabré et en roulis. Après : au départ rien ne bouge (testé à six altitudes pour les deux avions) |
| 53 | M7 | `Aircraft3D` stabilise la propulsion au départ : l'avion vole 4 s avec ses commandes de trim, puis reprend sa condition de départ | Un moteur et une hélice qui viennent d'être démarrés ne sont pas au régime du trim : le PC-7 prenait 10 m/s de vitesse verticale en une seconde. Coût : environ 3 ms par avion et par épisode |
| 54 | M7 | **26 portes par tour** au lieu de 8, comme les 26 waypoints de BlueDefense | Remarque de Benoît. La validation du tour est plus fine. Le paiement de `LapCompleted` porte par porte (option A) attend son accord : BlueDefense paie la progression le long de la piste à chaque pas, Cloudbreak non |
| 55 | M7 | Objectif au sol : toute balle armée l'abîme, y compris celles de son propre camp ; seules les touches de l'adversaire comptent pour `ObjectiveStrike` | « Détruite uniquement au tir », tir ami actif : pas de cas particulier |
| 56 | M7 | Zones hostiles : 4 emplacements dans `arena.json` (fractions de l'arène), un stage en allume les premiers (`hostile_zones`). Un point de vie toutes les 5 s passées dedans, le compteur repart de zéro à la sortie. Une zone qui sort de l'arène ou recouvre un objectif, un hippodrome ou une aire de départ est refusée à l'application du stage | §5 ; vérifié pour les arènes de 15, 20 et 25 km |
| 57 | M7 | `ThreatContainment` : profondeur de l'ennemi le plus engagé dans un rayon de 3 km autour de mon objectif (`threat_radius_m`), entre 0 et 1 | « Profondeur des ennemis dans le rayon de mon objectif » : le rayon n'était pas donné ; le maximum garde le coût dans [−1, 0] |
| 58 | M7 | Frappe d'objectif des Rouges : approche à 1100 m, piqué à 2,6 km de l'objectif, tir, ressource, dégagement jusqu'à 3,5 km, retour. Le plancher (300 m) et la sphère de 100 m laissent une fenêtre de tir courte : les lois de pilotage ont une limite de piqué, une limite d'action en tangage (facteur de charge) et un regard vertical plus court que l'horizontal | Réglé sur le vrai modèle de vol : deux `striker` détruisent l'objectif en un épisode sans sortir du domaine de vol |
| 59 | M7 | Coordination interne aux Rouges : `pincer` (la patrouille prend la cible de son leader, les équipiers arrivent par les côtés), `cover` (l'équipier attaque ce qui approche de son leader). Deux Rouges à moins de 120 m s'écartent, l'un monte, l'autre descend | §5 ; sans cet écart deux chasseurs sur la même cible se percutaient |
| 60 | M7 | Métrique `red_type` : le type des Rouges quand ils ont tous le même, vide pour un mélange. Les types sont tirés par Rouge selon les poids du stage | Un épisode mélangé n'a pas un type ; les résultats par type s'obtiennent en évaluant un stage à un seul type (`--curriculum-stage`) |
| 61 | M7 | Répétition des stages : le stage courant (poids 6), le précédent (2), les deux d'avant (1) | Avec 23 stages, répéter tous les précédents ne laissait qu'un quart des épisodes au stage courant |
| 62 | M7 | Le smoke d'un stage n'évalue qu'un épisode au lieu de dix | À 9 contre 9 un épisode dure 600 s : dix épisodes par évaluation rendaient les smokes trop longs, surtout en Debug |
| 63 | M8 | Adversaire figé : le BEST du projet (`checkpoints/best/policy.ppokit`, SHA-256 comparé à celui de son manifeste), sinon le LATEST tel qu'il est quand le stage est appliqué. Il est d'abord copié dans `checkpoints/opponent/<SHA-256>.ppokit`, et c'est la copie qui est chargée ; seule la copie courante reste sur le disque (dossier ignoré par git) | L'entraînement réécrit le LATEST et promeut d'autres BEST : l'empreinte doit être celle des octets réellement chargés |
| 64 | M8 | Sans aucun fichier de politique (stage F lancé avec `--fresh`), le stage joue ses Rouges scriptés jusqu'à la prochaine application du stage (au plus tard la reprise) | Écart au prompt (« la politique initiale s'il n'y a pas de LATEST ») : la politique initiale n'existe dans aucun fichier avant le premier update, et l'API d'inférence charge un fichier |
| 65 | M8 | L'adversaire ne change que lorsque `ppokit-run` applique un stage : début ou reprise d'un run, changement de stage actif (la répétition alterne par blocs de 10 updates), promotion | C'est le seul moment où tous les environnements changent au même update et entre deux épisodes. Conséquence : un BEST promu devient l'adversaire d'entraînement au prochain changement de stage actif (60 updates au plus avec les poids 6/2/1) ; l'évaluation, elle, le prend tout de suite |
| 66 | M8 | L'adversaire figé décide de façon déterministe, à l'entraînement comme en évaluation | Écart au prompt (« échantillonne en entraînement ») : l'API d'inférence d'équipe de PPOKit (`TeamPolicy`) ne sait que décider de façon déterministe ; échantillonner demanderait une extension de l'ABI réseau commune à tous les exemples. À relire |
| 67 | M8 | À l'entraînement, un épisode d'un stage F est toujours contre le figé ; la part scriptée vient de la répétition (`9v9` au poids 2 dans chaque stage F) | « Une part des épisodes reste jouée contre des Rouges scriptés (répétition) » : le moteur natif s'en charge, sans tirage propre à l'environnement |
| 68 | M8 | Évaluation d'un stage F : les places paires de la campagne contre le figé, les impaires contre les Rouges scriptés du stage (ses `red_types`, avec les règles des stages scriptés : objectif bleu seul, zones hostiles aux Bleus). `duel` (1, 0,5 ou 0) est vide pour un match scripté, `scripted_success` vide pour un match figé ; hors self-play, `duel` vaut 1 | Une seule suite porte les deux gates. L'alternance suit la place dans la campagne et non la graine : des graines consécutives et des places consécutives auraient toujours la même parité de somme |
| 69 | M8 | Gates de la suite `validation` : `scripted_success.mean >= 0.75` (à la place de `success.rate >= 0.75` : la même valeur dans un stage scripté) et `duel.mean >= 0.56` | Les gates de PPOKit ne connaissent que `>=` et `<=`. « Score > 0,55 » s'écrit `>= 0.56`, ce qui revient au même tant que la suite joue au plus 50 matchs contre le figé (le score avance par pas de 1/(2N)). Un comparateur strict toucherait l'évaluation, l'éditeur et le Studio. Avec 10 graines : 5 matchs de chaque sorte, un échantillon court, à revoir avant le long entraînement. À relire |
| 70 | M8 | `selfplay_generation` = génération de l'adversaire + 1 dans un stage F, 0 ailleurs. La génération d'un BEST est celle que son rapport de promotion a enregistrée (lue dans son manifeste) : 0 pour un BEST des stages scriptés, 0 pour un LATEST. Le classement `best` préfère d'abord `selfplay_generation.mean` | §16. Aucun compteur dans l'environnement : la génération se relit dans les fichiers, elle ne peut pas dériver entre l'entraînement et l'évaluation |
| 71 | M8 | Nouvelle métrique `selfplay_stage_generation` : générations gagnées depuis la première application du stage (mémorisée par stage dans l'état de l'environnement). `sp-3v3`, `sp-6v6` et `sp-9v9` se franchissent quand elle atteint 3 | §16 : « après 3 BEST successifs promus dans le stage » |
| 72 | M8 | Sans BEST (smoke, stage F lancé de zéro), l'évaluation oppose le LATEST à lui-même | C'est un smoke, pas une mesure. En marche normale, le BEST de `9v9` existe avant le bloc F |
| 73 | M8 | Stages F : `sp-3v3` (réglages de `3v3-zones`), `sp-6v6` (`6v6`), `sp-9v9` (`9v9`), avec `"opponent": "frozen"`. Contre le figé : les Rouges volent l'avion et l'arme de l'équipe apprise, chaque camp a son objectif, chaque zone a son image par le demi-tour. `sp-9v9` est le dernier stage (`auto_advance: false`), `9v9` ne l'est plus | 26 stages. Le mode `smoke` de la CI prend le dernier stage : c'est maintenant `sp-9v9` |
| 74 | M8 | Le smoke d'un stage F évalue deux épisodes au lieu d'un | Un match de chaque sorte : sinon une des deux gates n'a aucun match et s'affiche `nan` |
| 75 | M8 | État sauvé par l'environnement (`cloudbreak.training_state/2`) : l'empreinte de l'adversaire (`sha256`, `best`, `generation`, ou `null`) et la génération de départ de chaque stage F. À chaque reprise l'adversaire est rechoisi d'après les fichiers | L'empreinte publiée dit contre qui l'environnement s'entraînait ; les fichiers disent contre qui il s'entraîne |
| 76 | M8 | `red_type` est vide pour un match contre le figé | Ses Rouges volent l'avion de l'équipe apprise : ils n'ont pas de type |
| 77 | Fin | Le LATEST commité est celui du smoke local du bloc A (voir « Tester sans entraîner »), avec `generation.json`, `environment_state/` et `curriculum-status.json`. Le BEST que ce smoke a produit (gate `1v0-patrol`) n'est pas commité | §14 demande un LATEST étiqueté ; tant qu'aucun BEST n'est commité, `play` joue ce LATEST (§12). Un clone sans `best/` reprend l'entraînement et joue (vérifié sur une copie) |
| 78 | Fin | Mesure du smoke du bloc A (270 s, 2 threads, `training.json` du dépôt) : `1v0-fly` promu à l'update 10, puis `1v0-patrol` promu à l'update 53 avec 9 tours bouclés sur 10 épisodes d'évaluation | Le tour d'hippodrome s'apprend maintenant (γ = 0,999, 26 portes, départ trimé) : les n° 28, 34, 39, 51 et 54 décrivaient l'état d'avant M7. Payer `LapCompleted` porte par porte n'est plus nécessaire ; la reward n'a pas été modifiée |
| 79 | Fin | Le smoke d'un stage optimise une seule époque et joue des épisodes de 30 s au plus | Au push de M8, le job Windows Debug de la CI a pris 50 min sur les 60 permises, dont 35 de smokes Cloudbreak ; en Debug, c'est l'optimisation qui coûte. Le smoke vérifie qu'un stage s'entraîne, se sauve et reprend, pas ce qu'il apprend |
| 80 | Fin | À la demande de Benoît : seuil à 0,92 pour le BEST (`scripted_success.mean >= 0.92`) et pour passer d'un stage au suivant (`success.rate` ≥ 0,92, 22 stages), sur 26 épisodes d'évaluation au lieu de 10. Inchangés : `1v0-fly` (fenêtre d'épisodes d'entraînement, `flight_held` ≥ 0,8), la gate `duel.mean >= 0.56` et la promotion des stages F (3 générations) | Remplace les seuils à 0,75 des n° 26 et 69. Avec 10 épisodes, 0,92 exigeait 10 sur 10 ; 26 épisodes donnent 24 sur 26 dans un stage scripté et, dans un stage F, 13 matchs contre le figé et 12 sur 13 contre les Rouges scriptés (avec 25 épisodes, il aurait fallu 12 sur 12). Chaque évaluation coûte 2,6 fois plus ; `during_training.every_updates` reste à 10, à espacer si l'évaluation pèse trop aux grands formats |
| 81 | Fin | Le LATEST commité est refait sous le nouveau plan (48 updates, stage `1v0-patrol`) | Changer un seuil change l'empreinte du plan du curriculum : `train` refuse de reprendre un état d'un autre plan. Le second smoke nuance le n° 78 : 2 tours sur 26 à l'update 48, contre 9 sur 10 à l'update 53 au premier. Le tour s'apprend, pas encore de façon régulière à ce budget |
| 82 | Entraînement | Premier entraînement sur la CI (run 47249650308, de zéro, graine 1), arrêté après 5 h : `1v0-fly` promu à l'update 10 ; à `1v0-patrol`, des tours entre les updates 250 et 390 (jusqu'à 20 sur 26 en évaluation), puis plus aucun pendant 3 400 updates | Reproduit en local : même graine, 26 tours sur 26 à l'update 60, `2v0` franchi, puis le tour se perd à `3v0` ; graine 2, aucun tour en 230 updates. Cause mesurée : sous le bruit d'exploration un tour entier n'est presque jamais validé à l'entraînement (0 à 2 par update), donc `LapCompleted` n'est presque jamais payé ; et `PatrolTracking` est un potentiel, que le critique absorbe et qui ne pousse plus la politique une fois appris. Le tour apparaît par chance et rien ne l'entretient. Les politiques qui échouent suivent la piste dans le bon sens mais sortent une fois du couloir (le tour repart de zéro), ou la longent à l'envers, ou s'en éloignent |
| 83 | Entraînement | Réglages de valeurs essayés sans effet (graine 2, 170 à 230 updates chacun, non commités) : `patrol_tolerance_m` 1500 → 600 ; `initial_log_std` −1 → −1,6 et −2 | Aucun tour dans les trois cas : le signal manque, ce n'est pas une question d'échelle |
| 84 | Entraînement | **Accord de Benoît (4 décembre) : `LapCompleted` est payé porte par porte.** Chaque porte franchie dans l'ordre, vers l'avant et dans le couloir vaut 1/26 du +1 du tour ; la porte qui ouvre un tour ne compte pas, celle qui le ferme compte. Même total par tour (poids 10 inchangé), `MissionOutcome` reste payé au tour validé seulement | C'est l'option A des n° 51 et 54 ; le n° 78 était trop optimiste. Une redistribution d'un canal existant, demandée, de même amplitude et testée (AGENTS.md). Rien pour un vol à l'envers, une orbite, un passage hors couloir ou un ailier. Différence à connaître : les portes déjà franchies restent payées si le tour est ensuite invalidé ; ce qui n'est jamais accordé sans tour valide, c'est la mission |
| 85 | Entraînement | **Accord de Benoît : 16 environnements** et `rollout_steps` 16 384 au lieu de 4 et 4 096 (toujours 1 024 pas par environnement) | Mesures locales avec le paiement par porte, un thread : à 4 environnements la graine 1 franchit tout le bloc A (`1v0-patrol` à l'update 360, `2v0` à 400, `3v0` à 475), mais les graines 2 et 3 ne décollent pas (610 et 286 updates) ; à 16 environnements les deux progressent (graine 3 : 14 tours sur 26 à l'update 170 ; graine 2 : part de tour payée par update de 0,01 à 0,55 en 188 updates, pas encore de tour entier). Trois graines, des essais courts : une tendance, pas une preuve. Comparé une demi-heure sur la graine 2 aux réglages PPO de FlightControl3D : le jeu complet (rollout 32 768, minibatch 4 096, λ 0,98, entropie 0,002, `initial_log_std` −2) est en retard, le bruit réduit seul fait jeu égal ; les réglages sont gardés |
| 86 | Entraînement | Le LATEST commité est refait sous ces réglages (smoke de 270 s : 11 updates, `1v0-fly` promu à l'update 4, stage `1v0-patrol`) | L'état d'un entraînement à 4 environnements ne se reprend pas à 16, et la reward a changé |
| 87 | Entraînement | Deuxième entraînement sur la CI (run 47348458502, de zéro) : le bloc A passe (`1v0-fly` à l'update 4, `1v0-patrol` à 50 avec 26 tours sur 26, `2v0` à 120, `3v0` à 150), puis `1v1` cale : aucune victoire contre le drone passif | Mesuré : le Bleu fait ses tours d'hippodrome tout l'épisode (retour d'environ +9) et ne va pas au Rouge. Trois écarts avec BlueDefense, qui réussit : sa poursuite est payée à chaque pas depuis n'importe où (ici, la reward d'engagement était nulle hors de portée de tir) ; sa patrouille ne paie plus dès qu'un Rouge est vivant (ici, les tours continuaient de rapporter) ; il n'a pas de tir à apprendre (ici, chaque tir coûtait même sans Rouge : de 586 tirs par update à 6 pendant le bloc A) |
| 88 | Entraînement | **Accord de Benoît (5 décembre), calqué sur BlueDefense : l'hippodrome ne paie son leader (`PatrolTracking`, `LapCompleted`) que tant qu'aucun ennemi n'est vivant**, avant le pas et après | Dès qu'un ennemi peut être combattu, l'hippodrome n'est plus l'objectif ; le pas qui voit un ennemi tomber ne rapporte rien de la piste. `FormationKeeping` est inchangé |
| 89 | Entraînement | **Accord de Benoît : `Engagement` paie la poursuite à chaque pas**, comme `PursuitProgress` de BlueDefense : pour chaque ennemi vivant, les mètres gagnés par le Bleu le plus proche, en trois dimensions, l'ennemi tenu à sa place d'avant le pas ; la moyenne sur les ennemis, divisée par `pursuit_scale_m` (1 500 m), la même valeur pour toute l'équipe. S'y ajoute le potentiel de position de tir, inchangé | Aucune cible n'est assignée et rien ne dépend de l'arme. Une première version (le potentiel étendu au-delà de la portée) ne suffisait pas. Mesure locale à `1v1`, 50 updates après le changement : la distance au drone après 60 s passe de 8 à 12 km au départ à 0,5 à 5 km, le Bleu arrive à moins de 1 km dans 2 épisodes sur 6 ; pas encore de touche |
| 90 | Entraînement | **Accord de Benoît : un tir ne coûte rien dans un épisode sans ennemi** (`ShotCost`) | Sans personne à viser, le coût du tir n'apprenait qu'à ne plus tirer. Dans un épisode qui a des ennemis, le coût reste, même après le dernier abattu |
| 91 | Entraînement | Troisième entraînement sur la CI (run 47458723968, de zéro, avec les n° 88 à 90) : le bloc A passe en 50 minutes, puis `1v1` cale encore à l'update 630, `scripted_success` à 0 sur 26 à chaque évaluation | Lu dans le journal : les 16 épisodes de `1v1` vont tous à la limite des 300 s et leur retour monte de 0 à environ 20, puis plafonne. La poursuite du n° 89 tenait l'ennemi à sa place d'avant le pas : suivre le drone à distance constante rapportait à chaque pas, autant sur un épisode qu'une victoire (21), sans avoir à tirer. Les stages de patrouille rejoués se dégradaient en même temps |
| 92 | Entraînement | **Accord de Benoît (5 décembre) : la poursuite paie la distance réellement fermée.** `Engagement` = pour chaque ennemi vivant, les mètres dont le Bleu le plus proche d'une distance de tir s'en est rapproché, les deux avions pris là où ils sont, jusqu'à la portée du canon ; la moyenne sur les ennemis, divisée par `engagement_scale_m` (3 000 m). S'y ajoute le potentiel de position de tir : proximité de la portée × visée, la visée linéaire en l'angle au nez (1 dans l'axe, 0 derrière) | Remplace les n° 46 et 89. Suivre à distance constante ne rapporte plus rien, s'éloigner rend ce que l'approche a payé, et l'approche d'un épisode entier vaut au plus la distance initiale : traverser l'arène la plus large (10 points) reste sous une élimination (11). Le potentiel est continu au bord de la portée et son dernier degré de visée paie autant que le premier |
| 93 | Entraînement | **Demande de Benoît : avantage d'énergie.** Canal `EnergyAdvantage` (poids 1), un potentiel : la hauteur d'énergie (altitude + vitesse² / 2g) tenue sur l'ennemi vivant le plus proche, divisée par `energy_scale_m` (1 000 m), bornée à [-1, 1] | Encourage la position haute et rapide. Vitesses et altitudes sont comptées dans la bande de `SpeedAltitudeBand` seulement (70 à 130 m/s, 1 000 à 2 600 m) : rien à gagner à en sortir. Nul sans ennemi vivant |
| 94 | Entraînement | **Demande de Benoît : les balles qui frôlent paient un peu, la gloire reste à la touche.** Canal `NearMiss` (poids 0,05) : une balle qui finit son vol sans toucher rapporte à son tireur 1 − (plus courte distance de sa trajectoire armée à un avion ennemi) / `near_miss_radius_m` (100 m, `arena.json`), 0 au-delà. Le jeu mesure la distance (`Tracer::closestEnemy`, `UnitStepEvents::nearMisses`) | Le tir s'apprend par approches successives au lieu d'attendre une touche par hasard sur une sphère de 15 m. Dosage : le meilleur frôlement vaut 40 fois moins qu'une touche (2), un chargeur entier de 200 frôlements (10) moins de la moitié d'une victoire (21), et avec le coût du tir (0,02) une balle ne se paie qu'en passant à moins de 60 m. Le canon balistique et les règles du jeu sont inchangés |
| 95 | Entraînement | Quatrième entraînement sur la CI (run 47492730203, de zéro, avec les n° 92 à 94) : `1v1` cale toujours, 0 victoire sur 26 pendant 50 évaluations. Rejoué en local depuis un modèle sorti du bloc A et tracé pas à pas | La poursuite n'est plus exploitée (retour de −5 à −3), mais le Bleu ne s'occupe pas du drone : il vole droit, le croise à 1 130 m (portée du canon : 1 110 m), nez à 80° de lui, puis ne peut plus le rattraper, les deux avions volant à 100 m/s. Sans assistance, environ 1 500 balles par bloc partent dans le vide, aucune à moins de 100 m du drone : `NearMiss` ne se déclenche jamais. Un épisode de `1v1` dure 3 000 pas : 16 combats seulement toutes les 3 mises à jour |
| 96 | Jeu | **Demande de Benoît : canon assisté dans les premières portes seulement.** `"gun_assist": true` dans le payload d'un stage : les canons de l'équipe apprise tirent seuls dès qu'ils tiennent une solution de tir (`HasFiringSolution`) et ne se vident pas ; la demande de tir du pilote n'est pas lue. `"aim_assist_deg"` y ajoute une aide à la visée : un ennemi à portée, dans ce demi-angle autour du nez, est visé par le canon lui-même, avec l'avance et la chute de la balle (`AssistedFiringLine`). 12° dans `1v1`, 6° dans `2v1`, rien ensuite | Le pilote débutant apprend d'abord à amener l'ennemi à portée et devant lui ; la visée fine vient quand le cône se referme, puis le tir quand l'assistance disparaît. Cohérent avec `NearMiss` (n° 94) : un canon assisté ne tire que des balles qui visent juste, c'est donc la touche qui paie ; les balles frôlantes prennent le relais dès que le pilote tire lui-même. Le canon balistique est inchangé, et l'assistance n'existe dans aucun stage au-delà de `2v1` |
| 97 | Jeu | Le drone vole à 70 m/s au lieu de 100 (`red_types/drone.json`) | Une première cible doit pouvoir être rattrapée : à vitesse égale, un croisement manqué était définitif. Le Bleu garde sa bande de 70 à 130 m/s |
| 98 | Entraînement | Le modèle versionné (`checkpoints/latest`) est celui d'un essai local à l'update 144 : bloc A appris, placé sur `1v1` dans le curriculum arrêté à `1v1`. Avec les n° 96 et 97 il obtient sa première victoire en 40 mises à jour sur `1v1` (1 sur 26 à l'évaluation) | Demande de Benoît : repartir de la première porte de combat et tourner moins longtemps. Ce modèle se reprend avec `stage=1v1` (le plan sauvegardé est celui du curriculum arrêté à ce stage) ; un entraînement du curriculum entier repart avec `from_scratch` ou d'un run repris. `3v0` n'a pas été validé par ce modèle : il est seulement rejoué en rappel |
| 99 | Entraînement | Run 47526042948 (stage `1v1`, depuis le modèle du n° 98, arrêté par Benoît après 274 mises à jour) : les victoires de `1v1` à l'évaluation passent de 0 sur 26 à l'update 150 à 5 sur 26 à 220, 9 à 290, 12 à 350, 15 à 400 et 17 sur 26 (65 %) à 410 | Le canon assisté et le drone rattrapable (n° 96 et 97) débloquent `1v1`. 28 s par mise à jour ; 11 blocs sur 22 ont rejoué un stage sans ennemi |
| 100 | Entraînement | **Revue demandée par Benoît : un tir automatique ne coûte rien.** `ShotCost` ne compte que les tirs demandés par le pilote : le jeu marque le tir d'un canon assisté (`UnitStepEvents::assistedShot`) | Une récompense ne doit pas juger une action que la politique ne commande pas. Sans assistance, rien ne change |
| 101 | Entraînement | **L'action `fire` est inactive quand elle n'est pas lue.** Nouvelle observation `fire_available` (bloc `self`) : 1 quand le canon du pilote n'est pas assisté et que l'épisode a des ennemis (`FireAvailable`) ; elle active la tête `fire` dans `task.json`, comme `engage_available` active `engage` | Sous assistance ou sans ennemi, la tête Bernoulli restait dans la log-probabilité, l'entropie et les gradients pour une action sans effet. La tête du réseau est conservée. Le contrat d'observation change (197 valeurs par avion au lieu de 196) : les anciens checkpoints ne se rechargent plus. Le modèle versionné redevient un départ de 11 mises à jour depuis zéro (il remplace celui du n° 98) |
| 102 | Entraînement | Rappel de `1v1` à 10 % : poids 27 pour `1v1`, 1 pour chacun des trois stages de patrouille (avant : 6 contre 4) | BlueDefense V3 rejoue 3 mises à jour sur 30. À 40 % de rappel, la première porte de combat recevait à peine plus de la moitié des échantillons. À surveiller : l'oubli des patrouilles |
| 103 | CI | **Demande de Benoît : des sessions courtes enchaînées.** Entrée `segment_minutes` du workflow (30 à 300, 300 par défaut) ; un run enchaîne jusqu'à dix jobs au lieu de trois, chacun reprenant l'artefact du précédent | Le journal d'un job n'est lisible qu'à sa fin : avec des jobs d'une heure, un résultat toutes les heures au lieu de toutes les cinq. Remplace le découpage fixe du n° 36 ; sans l'entrée, rien ne change pour un run de 900 minutes |
| 104 | Entraînement | Run 47540648883 (depuis zéro, sessions d'une heure, n° 99 à 103) : bloc A en 270 mises à jour, `1v1` validé à 570 (96 %), `2v1` à 590 (96 %), puis `2v2`, première porte sans assistance, plafonne de 0 à 19 % pendant quatre sessions (mises à jour 613 à 1031) | La tête `fire`, masquée pendant tout le canon assisté, arrive en `2v2` sans rien avoir appris, face à des chasseurs qui tirent ; une évaluation déterministe ne tire qu'au-delà d'une probabilité de 50 %. Vérifié dans PPOKit : une composante inactive vaut 0, ne tire aucun nombre au hasard et sort de la log-probabilité et de l'entropie |
| 105 | Jeu | L'aide à la visée vise avec la vraie balle (`BallisticMiss`) : la ligne est corrigée de ce que manque une balle tirée avec sa traînée et sa gravité, l'ennemi gardant sa vitesse. `HasFiringSolution` utilise le même calcul | Mesuré en vol : la visée en ligne droite ignorait la traînée (la balle passe de 400 à 300 m/s) et ratait toutes ses balles entre 1 160 et 580 m ; avec la correction, les balles touchent |
| 106 | Entraînement | **Demande de Benoît : une porte de plus avant `2v2`.** `1v1-trigger` (après `2v1`) : le drone, sans canon assisté ; le pilote décide du tir, l'aide à la visée (6°) corrige la ligne. `aim_assist_deg` sans `gun_assist` signifie désormais cela. Rappel à 10 % | La décision de tirer s'apprend seule, sur la cible la plus facile, avant de devoir aussi viser contre des chasseurs. Le tir y coûte (`ShotCost`) et les balles frôlantes paient (`NearMiss`) |
| 107 | CI | **Demande de Benoît : repartir d'un run à une porte donnée.** Entrée `start_stage` du workflow (avec `resume_run_id`) : la première session reprend les poids et l'optimiseur du run (`ppokit-run transfer`) et commence à cette porte, même si `curriculum.json` a changé depuis ; les sessions suivantes reprennent normalement | Évite de refaire les portes déjà acquises après une modification du curriculum. Refusé avec `from_scratch`, `smoke` ou `confirm_only` |
| 108 | Entraînement | **Accord de Benoît (6 décembre) : les récompenses de combat favorisaient l'évitement.** Poids : `Timeout` 2 → 8, `RedNeutralization` 5 → 10, `HitTaken` 2 → 1 ; aucun canal ajouté | Avant, pour un pilote d'un 2v2 : abattre un chasseur rapportait 8,5 au tireur et 2,5 à son équipier, être abattu coûtait 16, un match nul 2 seulement ; combattre ne payait qu'au-delà d'une victoire sur deux, d'où `2v2` bloqué alors que `1v1` et `2v1`, sans ennemi qui tire, passaient. Après : un abattage rapporte 11 au tireur et 5 à l'équipier, une perte coûte 13, un nul 8 (une défaite 10). Testé (`CombatCoherence`) |
| 109 | Entraînement | **Accord de Benoît (6 décembre) : `entropy_coefficient` 0,005 → 0,001**, comme FlightControl3D (0,002) | Run 47598134625 : la politique stochastique gagnait presque chaque épisode d'entraînement (retour ≈ 27), l'évaluation déterministe tombait de 88 à 46 % sur des matchs nuls, pendant que l'entropie et l'écart type montaient. Quand les victoires deviennent systématiques, l'avantage s'aplatit et le bonus d'entropie pousse seul les lois à s'élargir : la moyenne, seule jouée en évaluation, dérive. Les poids restent repris |
| 110 | Mesure | Métriques d'épisode `shots` (balles tirées par l'équipe apprise) et `trigger_share` (part des décisions où la détente est pressée, parmi celles qui revenaient au pilote, `FireAvailable`), dans le tableau de chaque session | Le tir est un Bernoulli joué en déterministe à p > 0,5 : si l'évaluation ne tire presque jamais alors que l'entraînement tire par rafales aléatoires, `trigger_share` le montre et distingue ce cas d'une dérive de la manœuvre |
| 111 | Entraînement | **Accord de Benoît (6 décembre) : `NearMiss` note le tir au départ du coup.** Pour chaque balle tirée par le pilote, `BallisticMiss` (la vraie balle, traînée et gravité, contre l'ennemi qui garde sa vitesse) donne à combien elle passera de l'ennemi vivant le plus proche ; le canal paie 2^(−écart / `near_miss_radius_m`), rayon porté de 100 à 300 m : 1 sur la cible, ½ à 300 m, 0,1 à 1 km. Même canal, même poids 0,05 ; rien pour un canon assisté. Le suivi de la balle la plus proche (`Tracer::closestEnemy`) disparaît | Run 47609032530 en `2v2` : ~260 balles par match, 0,2 à 0,4 % de touches. L'ancien `NearMiss` ne payait que sous 100 m (6° à 1 km) et 2 à 4 s après le tir : aucun signal pour corriger une visée large, et un crédit noyé dans les manœuvres. Désormais chaque pression sur la détente dit tout de suite si la visée était bonne ; un coup rentable face à `ShotCost` (0,02) doit passer à moins de ~400 m, une rafale au hasard coûte toujours (testé, `CombatCoherence`). Pas de changement de forme : les modèles se reprennent. Coût mesuré : nul (6 épisodes 2v2 en 4,4 s contre 4,7 s) |
| 112 | Entraînement | **Accord de Benoît (6 décembre) : le potentiel d'`Engagement` se resserre sur le point d'avance.** Distance inchangée ; le facteur nez = (1 − angle à la ligne de visée / π) × (0,5 + 0,5·exp(−½ (angle au point d'avance / 3°)²)). Le point d'avance : l'ennemi où il sera à l'arrivée d'une balle à sa vitesse initiale, la chute compensée, le temps de vol borné à celui de la portée. Valeurs : 1 à 0°, 0,79 à 3°, 0,55 à 6°, 0,47 à 10°, 0,25 à 90° | Avant, le facteur était linéaire sur 180° : gagner les 6 derniers degrés, ceux qui décident d'une touche, valait 0,07 (poids 2) ; maintenant 0,9, plus que les 25 degrés précédents. Et sur une cible qui croise, viser où elle sera paie plus que viser où elle est (testé). Même canal, même poids : les modèles se reprennent |
| 113 | Jeu | **Demande de Benoît (6 décembre) : plus de cas de départ.** Payload `"start": "around"` (défaut `"merge"`) : chaque Rouge part près d'un Bleu (celui de son rang, modulo les Bleus), dans l'un de 13 cas tirés à chaque épisode : en face, devant dans le même sens, croisant vers la droite ou la gauche, derrière le Bleu, de travers à gauche ou à droite, arrivant de trois-quarts avant gauche ou droite, se rapprochant de trois-quarts arrière gauche ou droite, devant 1 km au-dessus ou en dessous ; 1,5 à 4 km, ±15° sur le relèvement et le cap, ±500 m de hauteur, ramené dans l'arène à 300 m des bords | Avant, chaque match commençait par un face-à-face à 5–11 km (camps en miroir, caps ±30°) : le pilote n'avait jamais vu un ennemi devant lui dans le même sens, de travers ni derrière lui. Testé (`StartAround` : distance, hauteur, tous les cas tirés) |
| 114 | Entraînement | **Demande de Benoît (6 décembre) : des portes sans aide et un chasseur avant `2v2`, reprise de zéro.** Après `1v1-trigger` : `1v1-free` (drone), `2v1-free` (sentinelle), `1v1-fighter`, `2v1-fighter` (premier Rouge qui poursuit et tire), tous sans aide et avec `start: around` ; rappel 70 % de la porte, 30 % des deux précédentes ; `2v2` rappelle `2v1-free`, `1v1-fighter` et `2v1-fighter`. 31 stages. LATEST versionné régénéré | Run 47619782716 : en `2v2`, 0 à 12 %, jusqu'à 77 % de défaites, 0,1 à 0,3 % de touches par balle. Aucune porte avant `2v2` n'avait d'ennemi qui riposte, ni de tir sans aide hors du drone, ni d'autre géométrie que le face-à-face |
| 115 | Outil | **Demande de Benoît (6 décembre) : analyser les récompenses avant d'entraîner.** `cloudbreak_reward_audit --project <projet> --stage <stage> [--episodes N] [--gamma G]` fait voler les Bleus par des comportements scriptés (as : le pilote `fighter` ; sans tir ; rafale continue ; fuite ; vol droit) contre les Rouges du stage et donne victoires, touches, temps à portée et nez sur la cible, et le retour canal par canal | Mesures (20 à 30 matchs) : le classement des retours est le bon (`1v1-free` : as +20,7, 85 % de victoires, les autres de −10 à −12 ; `2v2` : as > sans tir > rafale > vol droit > fuite), mais deux défauts apparaissent, n° 116 et 118 |
| 116 | Entraînement | **La poursuite d'`Engagement` ne paie que le rapprochement fait par l'équipe.** Par ennemi : le plus petit du rapprochement réel et du rapprochement de l'équipe, l'ennemi tenu où il était avant le pas | Avant, la distance fermée par l'ennemi était payée aussi : en `2v2` voler droit vers le face-à-face rapportait +4,65 d'`Engagement` contre +2,49 pour l'as, et fuir un chasseur qui rattrape +0,48. Le total d'un épisode reste borné par la distance réellement fermée (suivre à distance constante ne paie rien). Testé |
| 117 | Observation | **Le nez et l'aspect de chaque ennemi.** Quatre valeurs de plus par ennemi : `nose_forward`, `nose_right`, `nose_up` (son nez dans mon repère) et `aspect` (cosinus entre son nez et la ligne de moi à lui : 1 dans ses 6 h, −1 s'il me fait face). Contrat : 423 valeurs par avion ; les modèles d'avant ne se chargent plus, LATEST versionné refait | Le réseau ne recevait que la vitesse relative : savoir où pointe l'ennemi demandait de la recombiner avec sa propre vitesse, d'un autre bloc |
| 118 | Jeu | **Un chasseur débutant, `rookie`.** `attack_bank_rad` (comportement d'un type de Rouge) : inclinaison maximale pendant qu'il attaque ; ailleurs, et pour revenir d'un mur, celle de son avion. `rookie` = `fighter` avec 0,25 rad en attaque, réaction 1,5 s, erreur de visée 0,05 rad. `1v1-fighter`, `2v1-fighter` et la nouvelle porte `2v2-rookie` se jouent contre lui ; `2v2` garde le `fighter`. 32 stages | Mesuré à l'outil : contre le `fighter`, à avions égaux, l'as scripté n'a la cible à portée et à moins de 10° du nez que 0,4 % du temps et gagne 0 % en `1v1`, 10 % en `2v1`, 13 % en `2v2` : deux poursuites pures tournent en rond. Ni 600 s, ni une sphère de 40 m, ni une vitesse ou un rythme de décision réduits n'y changent rien. Contre le `rookie` : 29 % du temps cadré, 20 % de victoires (`1v1`), 25 % (`2v1`). **Non démontré** : qu'un pilote appris atteigne 92 % ; l'as scripté ne tire que 4 balles par match (cône de 1,7°) |
| 119 | Entraînement | **λ (GAE) 0,95 → 0,98**, comme FlightControl3D | À 10 décisions par seconde, 0,95 n'étend le crédit que sur 2 s environ ; un combat se joue sur des dizaines de secondes |
| 120 | Architecture | **Spécification de Benoît (6 décembre) : un pilote et un copilote.** Le copilote (MAPPO, `projects/Cloudbreak`) donne à 5 Hz une consigne `FlightGoal` {cap, pente, vitesse} et la détente ; le pilote (PPO mono-agent, `projects/CloudbreakPilot`) suit la consigne avec les gouvernes à 10 Hz. Réseaux, réglages et checkpoints séparés, aucun gradient partagé, pilote figé pendant l'entraînement du copilote. Dossiers `FlightControl/` (lois de vol, cours du pilote, observation du pilote, `GoalPilot`) et `MissionControl/` (consigne ↔ action, macro-pas). PPOKit inchangé. Détail : `ARCHITECTURE.md` | Le copilote apprenait en même temps la tactique et le pilotage d'un avion JSBSim, dans un seul réseau et un seul signal : un défaut de l'un masquait l'autre. Séparés, chacun se qualifie et s'entraîne seul, en parallèle |
| 121 | Architecture | **Amendement 1 : le copilote s'entraîne sur le pilote de référence `FlyTowards`** (`config/mission_control.json`, `pilot.kind = reference`), le pilote appris le remplacera (`kind = neural`, projet et politique) ; le SHA-256 du pilote est écrit dans l'état de chaque checkpoint | Décorrèle les deux apprentissages : la tactique n'attend pas le pilotage. Vérifié à la main : un copilote joue et s'entraîne avec une politique de pilote chargée en inférence |
| 122 | Entraînement | **Macro-pas : `pilot_steps` = 2.** Chaque canal somme ses sous-pas avec γs = 0,999 ; γ du copilote = γs² = 0,998001, donc les potentiels télescopent exactement. Détente et mode tenus sur le macro-pas, Rouges scriptés à chaque sous-pas, Rouges de self-play à consigne tenue | Garde le sens de chaque canal et l'invariance de la mise en forme (testé) |
| 123 | Récompenses | **Récompenses séparées et réduites.** `FlightEnvelope` et `ControlEffort` passent au pilote (21 canaux au copilote). Les potentiels `PatrolTracking`, `FormationKeeping`, `Engagement` valent au plus 0 | Une fin réussie ne coûte plus rien ; la mise en forme reste invariante (Σ γ^t F = γ^T Φ_T − Φ_0) |
| 124 | Jeu | **CB02 : un tour ne se farme pas.** Sortir du couloir ou cesser d'avancer perd le tour : les portes déjà payées sont reprises (`gatesForfeited`) ; `LapCompleted` ne paie pas en vol libre | Mesuré avant : tourner sur une porte payait. Testé |
| 125 | Observation | **Contrat `cloudbreak@2`.** Le bloc soi porte la consigne en cours (erreur de cap en sin/cos, erreurs de pente et de vitesse) ; actions : consigne (3 gaussiennes), `fire`, `engage`. LATEST versionné régénéré | Le copilote voit ce qu'il a demandé et l'écart du pilote |
| 126 | Outil | **CB04 : audits sur graines de validation, γ et poids du projet.** `cloudbreak_reward_audit` (consignes passées par `ActionOfGoal`/`GoalOfAction`, comportements as, sans tir, rafale, fuite, vol droit, ralenti, sharp) et `cloudbreak_pilot_audit` (référence, neutre, mou, bang-bang, saccadé) | Référence première à chaque stage des deux projets. Chiffres dans `ARCHITECTURE.md` |
| 127 | Entraînement | **Amendement 2 : aucune porte qu'un contrôleur de référence n'atteint pas.** Seuils `1v1-trigger` 0,8, `1v1-free` 0,7, `2v1-free` 0,65 (as : 85, 73, 69 %) ; curriculum du pilote sous les valeurs de la référence. À partir de `1v1-fighter`, l'as ne fait que 8 à 27 % : ces portes restent dans le fichier mais **ne sont pas qualifiées**, un run qualifié s'arrête à `2v1-free` | Les seuils de 0,92 de ces portes n'étaient atteints par aucun contrôleur connu |
| 128 | CI | **CB05 : rapport de session complet.** SHA-256 de la politique, stage évalué, pilote, épisodes et graines, gates, tous les agrégats (causes d'échec), canaux de la dernière mise à jour ; entrée `project` du workflow (`Cloudbreak` ou `CloudbreakPilot`) | Un résultat se lit sans deviner ce qui a été évalué |
| 129 | Pilote | **CB01 : promotion sur les gates, vol sur le dos hors enveloppe.** Chaque stage du pilote est promu quand la suite `validation` passe toutes ses gates (`flight_held.rate >= 0.96`, `success.rate >= 0.92`), plus sur `tracking.mean` seul ; `FlightEnvelope` compte l'inclinaison au-delà de 75° et l'assiette au-delà de 35° ; γ 0,99 → 0,997, λ 0,95 → 0,97 ; l'évaluation finale d'un run se joue au stage atteint | Run 47643482395 : curriculum « franchi » en 7 minutes avec 35 % d'avions perdus à `varied` et une gate de validation en échec ; le pilote passait sur le dos pour virer plus vite et touchait le plancher 9 s plus tard, au-delà de l'horizon de γ = 0,99 (10 s ; FlightControl3D : 0,999). Aucun canal ajouté |
| 130 | Pilote | **CB07, CB09 : marges et mesures.** Observation : marges au plancher, au plafond et au mur le plus proche (contrat `cloudbreak-pilot@2`). Métriques : part tenue par axe, temps pour tenir une consigne, part du temps sous sécurité, cause de perte | `tracking.mean` valait 1,0 pour tout survivant et ne disait ni l'axe en défaut ni où l'avion était perdu |
| 131 | Pilote | **CB03 : stage `cadence`.** Consignes renouvelées toutes les 0,2 à 2 s sans attendre qu'elles soient atteintes (`hold_after_settling: false`), comme un copilote à 5 Hz | Le pilote n'était mesuré que sur des consignes tenues 4 à 10 s. La référence y garde 100 % des vols |
| 132 | Architecture | **CB02 : le pilote d'un checkpoint est verrouillé.** Reprendre, évaluer ou jouer un copilote avec un autre pilote que celui de son état est refusé, sauf `"replaces"` explicite | Le SHA-256 était écrit mais jamais vérifié |
| 133 | Architecture | **CB05 : les gammas sont vérifiés au chargement.** L'environnement refuse un `training.json` dont le γ n'est pas γs^k (copilote) ou celui de `pilot.json` (pilote) | L'accord n'était tenu que par un test sur les fichiers du dépôt ; une copie modifiée entraînait avec des potentiels qui ne télescopent plus |
| 134 | Entraînement | **CB04 : `qualification.json`.** Pour chaque stage des deux curriculums : contrôleur de référence, taux mesuré, qualifié ou non ; test `CloudbreakQualificationTests` (seuil ≤ référence, stages qualifiés d'abord) ; le rapport CI dit jusqu'où le curriculum est qualifié | Copilote qualifié jusqu'à `2v1-free` ; `1v1-fighter` et après restent non qualifiés (as : 8 à 27 %), en attente de décision |
| 135 | CI | **CB06 : artefact par projet, chemins.** Artefact `cloudbreak-training-<projet>`, refus de checkpoints restaurés d'un autre projet, liste unique des chemins du runtime, projet du pilote neuronal résolu dans la copie de travail | Un `resume_run_id` de l'autre projet était ignoré en silence |
| 136 | Pilote | **Le pilote suit la recette de FlightControl3D.** Hyperparamètres (γ 0,999, λ 0,98, rollout 32768, minibatch 4096, entropie 0,002, log σ initial −2 entre −3,5 et −1, graine 42), réseau 2 × 128 tanh, observation des directions de la consigne et de la vitesse en axes avion (groupe `directions`), gouverne de direction en vol bornée à 0,4 (`rudder_authority`). Récompenses : `Direction`, `Climb`, `Speed` = tolérance / (tolérance + \|erreur\|) par seconde (poids 0,05), `Loss` (poids 1) : le retour d'un épisode reste de quelques unités, comme dans FlightControl3D, car PPOKit ne normalise pas la valeur. `Tracking`, `TrackingProgress`, `FlightEnvelope`, `ControlEffort` et l'enveloppe de la décision 129 (inclinaison, assiette, γ 0,997) sont retirés | Avec les récompenses de la décision 129, 15 à 27 % d'avions perdus au plancher à `varied` après 20 minutes (virage lent, gaz réduits, palonnier plein, vrille). Un potentiel seul ne donne pas d'objectif de suivi (130 mises à jour : pente à 10°, vitesse à 21 m/s) et un cosinus est plat près de 0 (cap à 40° après 150 mises à jour). Avec la forme hyperbolique du terme de trajectoire de FlightControl3D et des poids de 2, `level` passe en 110 mises à jour mais `speed` bloque à 12,5 m/s : variance expliquée du critique 0 (retours vers 250). Avec des poids de 0,05, variance expliquée 0,88 et `level` passe en 40 mises à jour, suivi 100 %, aucune perte |
| 137 | Copilote | **La patrouille suit la recette de FlightControl3D.** `PatrolTracking` devient son terme de direction : chaque seconde, 1 − angle / π entre la vitesse du leader et la direction du point de l'hippodrome 1 km plus loin sur le tour (`patrol_lookahead_m`), poids 0,2 ; plus de potentiel de distance (`patrol_tolerance_m` retiré). `FormationKeeping` de même pour un ailier (demande de Benoît : donner une place de wedge et apprendre à y aller) : moitié pour voler vers sa place portée 1 km en avant le long du cap du leader, moitié pour en être proche, poids 0,2. Aucun canal ajouté. Exploration de FlightControl3D (entropie 0,002, log σ initial −2 entre −3,5 et −1) et cap demandé borné à ±45° (`heading_offset_deg`, 180° avant) | Run 47643480751 : 700 mises à jour à `1v0-patrol`, 0 tour, 0 % de réussite. La patrouille n'était payée que par un potentiel (invariant, aucun objectif par seconde) et par des portes reprises à chaque sortie de couloir ; le bruit sur le cap demandé valait 66° toutes les 0,2 s. Audit `1v0-patrol` : référence 46,4, vol sans but 22,5, sortie d'arène −16,3 ; `2v0` : 37,1 contre 16,8 ; `3v0` : 33,0 contre 14,0. Avec ±45° la référence garde 100 % de `1v0-patrol` à `2v1`, 81 % à `1v1-trigger`, 77 % à `1v1-free`, 69 % à `2v1-free` (`qualification.json` remesuré). En local, 48 mises à jour à `1v0-patrol` : `PatrolTracking` 3,9 → 9,6 par épisode |
| 138 | Copilote | **Plus de mode engagé (demande de Benoît), contrat `cloudbreak@3`.** L'action `engage`, les observations `engaged`, `engage_available`, `engage_wait`, `other_patrol_*_engaged`, la métrique `engaged_share`, `engage_hysteresis_s` et les champs `Engaged` du monde sont retirés. Chaque avion tire à sa guise (le tir n'a jamais dépendu du mode). L'hippodrome et le wedge (`PatrolTracking`, `LapCompleted`, `FormationKeeping`) ne paient que tant qu'aucun ennemi n'est vivant, la règle qu'avait déjà l'hippodrome (décision 88) | Le mode ne conditionnait aucun tir : il coupait seulement les tours et la formation sur décision du leader, soit un couplage leader/ailiers, une action et cinq observations à apprendre. BlueDefense n'a pas d'action d'engagement : ses termes de patrouille et de formation s'effacent d'eux-mêmes devant la menace. Référence inchangée : 100 % à `2v1`, 69 % à `2v1-free`. Checkpoint versionné régénéré |
| 139 | Pilote | **`cadence` demande ce qu'un copilote peut demander.** Changement de cap par consigne borné à ±45° (`heading_change_deg`, 180° avant), la borne de `heading_offset_deg` du copilote | Run 47661584517 (b481ede) : `level` à `varied` passés en 330 mises à jour sans avion perdu (`varied` : tenue du vol 100 %), puis 270 mises à jour à `cadence` avec 85 % d'avions perdus au plancher et 57 % du temps sous l'altitude de sécurité : des demi-tours tirés toutes les 0,2 à 2 s, que le copilote ne peut pas demander. Référence : 100 %, aucune perte |
| 140 | Entraînement | **`1v0-fly` n'est plus répété.** Retiré des `rehearsal_weights` de `1v0-patrol`, `2v0` et `3v0` | Run 47669702461 (ddbe93f) : `1v0-fly` ne paie rien tant qu'aucun avion n'est perdu (retour 0), donc ses blocs de 12 mises à jour sur 48 n'apportent que du bruit à la politique. Session 1 : retour −15 → +22, sorties d'arène 100 % → 38 %. Session 2 : le retour retombe après les blocs `1v0-fly` (22,3 → 15,8 ; 9,4 → −2,5), sorties d'arène 69 %, aucun tour |

## Carte des modules (état M8)

```
Examples/Shared/            briques 3D sans RL ni PPOKit
  Math3D      vecteurs, attitude, matrice de rotation, demi-tour entre les camps
  ObsNorm     (x - min) / (max - min) et saturation douce, sans clamp dur
  World3D     camps, arène, zones cylindriques, objectifs au sol, requêtes de rayons
  Aircraft3D  un avion JSBSim : seul endroit qui parle à JSBSim (pieds, NED, géodésie)
  Sensors3D   lidar 3D azimut x site sur une scène World3D
  Ballistics  balle (gravité, traînée selon la densité, létalité), canon à cadence imposée,
              table de portée
  Combat      ce qu'une balle touche pendant un pas (segment contre sphères) et ce que coûte
              une zone hostile
Examples/Cloudbreak/
  Game/         réglages validés (arène, avions, armes, types de Rouges), hippodrome, état
                (données simples), règles (fonctions de l'état, tir compris), Game (avions
                JSBSim + règles dans l'ordre, les mêmes pour les deux camps), payload d'un stage
  FlightControl/ lois de vol de référence (FlyTowards), cours du pilote PPO (consignes,
                récompenses, sécurité), son observation, sa DLL cloudbreak_pilot_environment,
                GoalPilot (référence ou pilote neuronal figé qui vole un FlightGoal)
  MissionControl/ consigne <-> action du copilote, macro-pas (pilot_steps sous-pas)
  Pilots/       ScriptedPilot : une tactique par type de Rouge, qui donne une consigne de vol
                et les gouvernes de FlyTowards ;
                FrozenPolicyPilot : le self-play, une politique figée de l'équipe apprise
                (API d'inférence de PPOKit) qui observe et commande depuis le camp rouge
  Observation/  les groupes de task.json du point de vue d'un camp
  Rewards/      un canal = une fonction (état avant, état après, réglages)
  Environment/  la DLL pour ppokit-run : seul assembleur (reset, pas, fins, rewards par canal,
                métriques, état sauvé, lignes world pour les observateurs)
  World/        la disposition des ports world : seul fichier partagé entre l'environnement
                et le Visualiseur
  Visualiser/   la DLL cloudbreak_visualiser : l'observateur cloudbreak_watch de network.json
                et la vue 3D cloudbreak de ppokit-viewer (elle ne lit que les ports world)
  Tools/        cloudbreak_benchmark : pas par seconde de l'environnement, Rouges scriptés
                cloudbreak_reward_audit : ce que rapportent des comportements types, canal par canal (n° 115, 126)
                cloudbreak_pilot_audit : la même chose pour le pilote (n° 126)
                ou politique figée ;
                cloudbreak_trim : la table de trims d'un avion, à enregistrer dans son fichier
  projects/Cloudbreak/   le copilote : task.json (contrat cloudbreak@2), network.json,
                         training.json, curriculum.json, eval/, config/ (mission_control.json :
                         le pilote qui vole les consignes), aircraft/, weapons/, red_types/
  projects/CloudbreakPilot/ le pilote : task.json (cloudbreak-pilot@2), config/pilot.json
                         (consignes, tolérances, jeu du projet voisin), curriculum de 8 stages
tools/cloudbreak/train_segment.sh          un segment reprenable d'entraînement (CI et Linux)
.github/workflows/cloudbreak-training.yml  le run CI : prepare, puis jusqu'à dix segments, du copilote ou du pilote
.github/actions/cloudbreak-segment/        les étapes d'un segment (runtime, artefact, script)
```

Dépendances dans un seul sens : Shared ← Game ← (Observation, Rewards, Pilots) ← Environment.
Le Game ne connaît ni observation, ni reward, ni pilote ; l'observation, les rewards et les
pilotes scriptés s'ignorent. Le pilote figé lit l'observation de son camp, comme le fait
l'équipe apprise, et il est le seul module du jeu à parler à l'inférence de PPOKit.

Repère monde : plan tangent (nord, est, haut) en mètres, origine au centre de l'arène, au
sol. Repère avion : (avant, droite, haut). Le camp rouge est l'image du camp bleu par un
demi-tour autour de l'axe vertical passant par l'origine ; un Rouge observe exactement ce
qu'observe un Bleu dans le jeu retourné (testé valeur par valeur).

Contrat `cloudbreak@3` : 418 valeurs d'observation par avion (vol 20, soi 8 dont la consigne
en cours, patrouille 16, canon 1, horloge 1, équipe 2, équipiers 8 × 10, ennemis 10 × 15,
objectifs 2 × 6, lidar 8 × 16), 4 actions (consigne cap, pente, vitesse en gaussien ;
`fire` en Bernoulli, active seulement si `fire_available`), 21 canaux de reward. Aucun mode
engagé (décision 138) : chaque avion tire à sa guise. Le pilote : voir `ARCHITECTURE.md`. Tout existe
dès le premier stage ; ce qu'un stage n'a pas est masqué.

## Tester sans entraîner

Cloner, construire, jouer un 9v9 :

```
git clone https://github.com/benoitfragit/PPOTrial && cd PPOTrial
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_CLOUDBREAK=ON && cmake --build build/release --target ppokit-run ppokit_graph_network cloudbreak_environment
build/release/PPOKit/ppokit-run play --project Examples/Cloudbreak/projects/Cloudbreak --curriculum-stage 9v9 --episodes 1
```

`play` joue le BEST du projet, sinon son LATEST. **Le LATEST commité est celui d'un smoke
local du bloc A, pas un modèle entraîné** : 270 s d'entraînement (11 updates, 2 threads,
conteneur Linux), SHA-256 `8576907d6a87…`, stage atteint `1v0-patrol`. Il sait voler, pas
encore boucler l'hippodrome ; il n'a jamais vu un Rouge, un 9v9 est donc perdu d'avance. Il
sert à vérifier que tout tourne : `--curriculum-stage` accepte chacun des 31 stages
(`sp-9v9` oppose ce LATEST à lui-même), et `train` reprend de ce LATEST. Pour voir
l'épisode, voir « Voir un épisode, voir un replay ».

## Prise en main

```
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPO_BUILD_DESKTOP=OFF -DPPO_BUILD_CORE_TESTS=ON -DPPO_BUILD_CLOUDBREAK=ON
cmake --build build/release --target ppokit-run ppokit_graph_network cloudbreak_environment
build/release/PPOKit/ppokit-run train --project Examples/Cloudbreak/projects/Cloudbreak
build/release/PPOKit/ppokit-run play  --project Examples/Cloudbreak/projects/Cloudbreak --curriculum-stage 3v0
```

`train` reprend le LATEST du projet (`--fresh` repart de zéro) ; `eval` joue la suite
`validation` et écrit son rapport dans `checkpoints/`.

`train` suit `curriculum.json` (blocs A à F, 31 stages de `1v0-fly` à `sp-9v9`) et
écrit le LATEST dans `checkpoints/latest/` ; `--threads auto|N` règle la collecte. `play` et
`eval` jouent le stage où en est l'entraînement, ou celui nommé par `--curriculum-stage`.
Sous Windows, les mêmes commandes avec le build bureau (`build/release`), ou depuis
`ppokit-studio` en ouvrant `Examples/Cloudbreak/projects/Cloudbreak`.

### Voir un épisode, voir un replay

Sous Windows (build bureau), le Visualiseur est la DLL `cloudbreak_visualiser`. En direct,
`ppokit-viewer` écoute le port de l'observateur `watch` de `network.json` (47002) pendant
qu'un `play` ou un `train` tourne ; le Studio l'ouvre de lui-même.

```
ppokit-run play --project Examples/Cloudbreak/projects/Cloudbreak --realtime
ppokit-viewer --view build/release/Examples/Cloudbreak/Release/cloudbreak_visualiser.dll --port 47002
```

Un replay s'enregistre pendant une évaluation et se rejoue sans rien lancer d'autre :

```
ppokit-run eval --project Examples/Cloudbreak/projects/Cloudbreak --replay
ppokit-viewer --view build/release/Examples/Cloudbreak/Release/cloudbreak_visualiser.dll --replay Examples/Cloudbreak/projects/Cloudbreak/checkpoints/evaluation_validation.ppkr
```

Dans la vue : bouton droit pour changer de caméra (ensemble, poursuite, libre), clic gauche
sur un avion pour le suivre, glisser pour tourner, molette pour le zoom. La poursuite d'un
Bleu montre son lidar. Dans un replay : Espace pour la pause, Droite et Gauche image par
image, Haut et Bas pour la vitesse, Début pour recommencer.

### Entraîner sur la CI, passer de la CI au local et retour

Le workflow `.github/workflows/cloudbreak-training.yml` (onglet Actions, « Run workflow »)
travaille sur une copie du projet et ne pousse rien. Ses entrées :

| Entrée | Rôle |
|---|---|
| `mode` | `train` : le curriculum, reprenable ; `smoke` : 3 updates à un stage puis une reprise |
| `project` | `Cloudbreak` (le copilote, par défaut) ou `CloudbreakPilot` (le pilote) |
| `max_minutes` | budget d'entraînement du run (900 au plus, et au plus dix jobs de `segment_minutes`) |
| `segment_minutes` | minutes d'entraînement d'un job (30 à 300, 300 par défaut) : chaque job finit par une évaluation et un journal lisible, le suivant reprend |
| `from_scratch` | repartir de rien au lieu du LATEST du dépôt |
| `start_stage` | commencer à cette porte avec les poids de `resume_run_id` (sinon du dépôt), même si `curriculum.json` a changé |
| `resume_run_id` | reprendre l'artefact `cloudbreak-training-<projet>` d'un run précédent du même projet |
| `confirm_only` | ne pas entraîner : jouer la suite `validation` sur le LATEST |
| `stage` | `train` : dernier stage à franchir (vide : tout le curriculum) ; `smoke` : le stage (vide : le dernier) |
| `environments` | environnements de collecte (0 : ceux de `training.json`) |

L'artefact `cloudbreak-training-<projet>` contient `<projet>/checkpoints/` (`latest/`, `best/` et
`best/stages/`, rapports, `metrics.jsonl`, `curriculum-status.json` pour le stage atteint,
replay de l'évaluation) et les journaux. Le job échoue sur une valeur non finie, ou si le
run se termine sans tenir les gates de `validation`.

- **CI → CI** : relancer avec `resume_run_id` = numéro du run précédent.
- **CI → local** : télécharger l'artefact et remplacer `projects/Cloudbreak/checkpoints/` par
  son `Cloudbreak/checkpoints/`, puis `ppokit-run train --project … --resume --until-curriculum`
  (ou le Studio).
- **Local → CI** : commiter ensemble `checkpoints/latest/`, `generation.json`,
  `environment_state/` et `curriculum-status.json` ; sans `from_scratch` ni `resume_run_id`,
  le workflow repart de ce LATEST.
- **Le même segment en local (Linux)** : `MAX_MINUTES=30 tools/cloudbreak/train_segment.sh`
  (variables décrites en tête du script ; `MODE=smoke STAGE=2v0` pour un smoke). Il travaille
  dans `build/cloudbreak-training/`.

Avant la fusion, le label `cloudbreak-smoke` posé sur la PR lance le mode `smoke`.

### Smoke d'un stage

Un stage se vérifie sur une copie du projet, avec un petit rollout, sans toucher aux poids
du dépôt. CTest le fait pour chaque stage de `curriculum.json` :

```
ctest --test-dir build/release -R "Cloudbreak_stage_smoke|Cloudbreak_train_smoke" --output-on-failure
```

À la main : copier le projet, réduire `rollout_steps` et `epochs` dans `training.json`, puis
`ppokit-run train --project <copie> --fresh --curriculum-stage <stage> --one-curriculum-stage --updates 2`,
suivi de `ppokit-run train --project <copie> --resume --updates 1`.

### Self-play (bloc F)

Dans un stage `sp-*`, les Rouges sont une politique figée de l'équipe apprise : le BEST du
projet, vérifié contre son manifeste, sinon le LATEST figé au moment où le stage est
appliqué. Le jeu est alors le même pour les deux camps, à un demi-tour près : même avion,
même arme, un objectif par camp, des zones symétriques.

- L'adversaire ne change qu'à l'application d'un stage, pour tous les environnements au même
  update. Son empreinte (SHA-256) est dans l'état sauvé de chaque environnement.
- La suite `validation` alterne un match contre le figé et un match contre les Rouges
  scriptés du stage. Un nouveau BEST demande les deux gates : `duel.mean >= 0.56` (score =
  (victoires + 0,5 × nuls) / matchs) et `scripted_success.mean >= 0.92`.
- Le BEST promu porte `selfplay_generation` = génération de l'adversaire battu + 1, et
  devient l'adversaire. Après trois générations gagnées dans le stage, le curriculum passe au
  suivant.
- Un fichier qui n'est pas une politique du contrat du projet est refusé avec la raison de
  la bibliothèque réseau ; l'adversaire précédent reste en place.

```
ppokit-run play --project <projet> --curriculum-stage sp-9v9     # le LATEST contre lui-même tant qu'il n'y a pas de BEST
cloudbreak_benchmark --project <projet> --blue 9 --red 9 --opponent frozen
```

### Mesures (conteneur Linux à 2 cœurs, Release)

`cloudbreak_benchmark --project <projet> --blue N [--red N [--opponent frozen]] --threads T` :
pas de décision par seconde du travail de l'environnement (snapshot, pilotes des Rouges, pas
de jeu à 120 Hz avec les balles en vol, observations, rewards). Avec des Rouges, les Bleus
tirent en continu.

| Équipe | 1 thread | 2 threads (total) | Par environnement, en temps réel |
|---|---|---|---|
| 1v0 | 11 000 à 14 000 pas/s | 28 200 pas/s | × 1 100 à × 1 400 |
| 4v4 (Rouges `fighter`) | 2 020 pas/s | 3 710 pas/s | × 200 |
| 9v9 (Rouges `fighter`) | 660 pas/s | 1 210 pas/s | × 65 |

| 9v9 en self-play (`--opponent frozen`) | 460 pas/s | 930 pas/s | × 46 |

Le 9v9 en self-play compte l'inférence de la politique figée des neuf Rouges (M8) ;
`ppokit-run play --curriculum-stage sp-9v9`, qui ajoute l'inférence des Bleus, joue 1 613 pas
en 4,4 s sur un cœur, soit 37 fois le temps réel.

Mesures de M7 (les valeurs de M3, sans Rouges ni balles, étaient 14 500 pas/s à 1v0 et
1 650 à 9v0). Un 9v9 tourne donc à 65 fois le temps réel sur un seul cœur : le jouer en
temps réel avec le viewer ne dépend pas du nombre de cœurs. Cette dernière affirmation
reste à constater sous Windows avec `ppokit-viewer`.

Smoke local du bloc A (`training.json` du dépôt, 16 environnements, 2 threads, 270 s) :
11 updates, `1v0-fly` promu à l'update 4. C'est le LATEST commité. Les mesures sur
l'apprentissage du tour d'hippodrome sont aux n° 82 à 85 du journal.

Tests de l'exemple : `ctest --test-dir build/release -R "Shared|Cloudbreak"`.
