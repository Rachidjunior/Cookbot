# Décisions techniques et hypothèses

Ce fichier garde une trace des choix faits pendant le projet, avec leur justification. Les hypothèses à vérifier sur la plateforme réelle sont marquées **HYPOTHÈSE**.

## 1. Valider la chaîne avec le Panda avant le xArm7

La chaîne complète (téléopération, enregistrement, dataset LeRobot) a d'abord été validée avec le bras Franka Panda fourni par gym-hil, l'exemple officiel de LeRobot.

- Partir d'un exemple qui fonctionne et ne changer qu'une chose à la fois : si un problème apparaît, on sait qu'il ne vient pas du modèle de robot.
- Le format des actions (déplacement x, y, z de la pince + commande de pince) ne dépend pas du robot : le passage au xArm7 ne change pas le format des données.

Résultat : 5 démonstrations « attraper le cube » enregistrées au clavier et rechargées avec `LeRobotDataset` (décembre 2026).

## 2. Commande du xArm7 : cinématique inverse plutôt que commande en couple (option B)

Dans gym-hil, le Panda est commandé en **couple** : un contrôleur « operational space » calcule les forces à envoyer aux moteurs. Le modèle xArm7 de Menagerie a des moteurs commandés en **position** (angle cible).

Option retenue : garder les moteurs en position et calculer, à chaque pas, les angles articulaires qui amènent la pince à la position demandée (cinématique inverse différentielle, méthode des moindres carrés amortis).

- Le modèle officiel n'est pas modifié.
- C'est le même principe que le vrai xArm7, commandé en position : cela facilite un éventuel passage au robot réel.

Option écartée : remplacer les moteurs du xArm7 par des moteurs en couple pour réutiliser le contrôleur de gym-hil (moins de code, mais modèle modifié et comportement différent du robot réel).

Mise en œuvre (`envs/xarm7_ik.py`) :

- Méthode : cinématique inverse différentielle par **moindres carrés amortis** (`dq = Jᵀ (J Jᵀ + λ² I)⁻¹ erreur`), répétée jusqu'à 20 fois par pas de commande. L'amortissement λ = 0,05 évite des mouvements énormes près des postures singulières (bras tendu).
- Cible : position de la pince + orientation fixe (pince pointée vers le bas, comme en position `home`).
- Redondance : le xArm7 a 7 articulations pour une pose à 6 dimensions, donc une infinité de solutions. On utilise ce degré de liberté en trop pour rester proche de la posture `home` (terme dans le « noyau » de la Jacobienne, qui ne bouge pas la pince).
- Le calcul se fait sur une copie de l'état de simulation : la cinématique inverse ne modifie jamais la simulation, elle donne seulement les angles cibles envoyés aux moteurs.

Validation (`scripts/check_ik.py`, sans clavier, pas de 2,5 cm à 10 Hz comme au clavier) : erreur de position < 1 mm (cinématique inverse seule), erreur de suivi < 4 mm en simulation, inclinaison de la pince < 0,5°, aucun contact avec la table, cube saisi et soulevé de 17,8 cm.

Point de référence de la pince : le site `link_tcp` de Menagerie (172 mm sous la base de la pince) est environ 1 cm **sous** le bas des patins des doigts. Pour saisir le cube de 4 cm posé sur la table, la pince descend donc jusqu'à z ≈ 1 cm.

## 3. Construction de la scène xArm7

- Le modèle `ufactory_xarm7/xarm7.xml` de Menagerie est chargé **sans modification** et attaché à la scène par code (`envs/xarm7_scene.py`, API `MjSpec` de MuJoCo). Un simple `<include>` XML ne fonctionne pas : les chemins des maillages de Menagerie sont alors cherchés au mauvais endroit.
- Le reste de la scène (table, cube, caméra de face, lumières) est dans `scenes/pick_cube.xml`.
- Convention : l'origine du monde est au centre du plateau de la table (z = 0 = surface de la table).
- Le robot est posé sur un socle de 12 cm, comme dans la scène officielle de Menagerie.

## 4. Compensation de gravité sur le xArm7

Sans compensation, les moteurs en position du modèle s'affaissent sous le poids du bras : la pince descend d'environ 12 mm en 3 s. Le contrôleur du vrai xArm7 compense le poids du bras en interne. On active donc la compensation de gravité de MuJoCo (`gravcomp = 1`) sur les corps du robot, au moment de construire la scène. Résultat : affaissement de 0 mm.

## 5. Caméras

Le modèle Menagerie n'a pas de caméra. On en ajoute deux, avec les mêmes noms que dans gym-hil :

| Caméra | Position | Rôle |
|---|---|---|
| `front` | fixe, devant le robot (1,3 m ; hauteur 0,75 m) | voit la table, l'objet et la pince |
| `wrist` | sur la pince, 7 cm sur le côté, regarde dans l'axe de la pince | voit ce que la pince va saisir, bouts des doigts en bas de l'image |

**HYPOTHÈSE** : les positions des caméras de la plateforme réelle ne sont pas encore connues. Elles seront à réaligner sur la plateforme réelle.

**Performances** : sur la machine de développement (Intel Iris Xe, sans GPU dédié), le rendu des 2 caméras prenait ~102 ms par pas avec deux lumières projetant des ombres, au-delà des 100 ms disponibles à 10 images/s. Chaque lumière avec ombre refait un rendu de la scène. On garde l'ombre de la lumière du haut (utile pour juger la hauteur de la pince) et on retire celle de la lumière d'appoint : ~57 ms, soit ~15 pas/s pour l'environnement complet.

## 6. Scène de test « attraper le cube »

Cube de 4 cm et 100 g, posé sur la table juste sous la pince en position de repos (`home` : pince à x = 0,40 m, z = 0,35 m, orientée vers le bas). Il s'agit d'une scène de test de la chaîne, pas d'un des trois gestes du projet.

## 7. Environnement gym xArm7 : même interface que le Panda

`envs/xarm7_pick_env.py` reproduit l'interface de l'environnement Panda de gym-hil (`PandaPickCubeGymEnv`) : mêmes actions, mêmes observations (`agent_pos` à 18 valeurs, images `front` et `wrist` en 128×128), mêmes méthodes utilisées par les wrappers. Les wrappers de gym-hil (clavier, viewer, pénalité de pince) et l'enregistreur de LeRobot fonctionnent donc sans modification, et **le format du dataset est identique** à celui du Panda.

Mêmes règles que gym-hil : pas de 2,5 cm par touche, succès et fin d'épisode automatiques quand le cube est soulevé de 10 cm, fin d'épisode si le cube sort de la zone de travail. La pince est limitée à une boîte de travail (x de 0,20 à 0,65 m, y de −0,30 à 0,30 m, z de 0,01 à 0,45 m) pour ne jamais toucher la table.

Différence avec le code de gym-hil : les positions des articulations sont lues avec leur adresse réelle dans l'état (`qposadr`) et non avec leur numéro (`joint.id`), car dans notre scène le cube est déclaré avant le robot.
