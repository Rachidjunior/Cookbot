# Journal de bord — chaîne de simulation

Ce fichier retrace, étape par étape, ce qui a été fait sur la chaîne de simulation et de téléopération. On le complète au fur et à mesure, une entrée par étape, de la plus ancienne à la plus récente.

- **Comment installer et lancer** : voir [installation.md](installation.md).
- **Pourquoi chaque choix technique** : voir [decisions.md](decisions.md).

Modèle d'entrée à copier pour chaque nouvelle étape :

```markdown
## AAAA-MM-JJ — Titre de l'étape

**Objectif** : ce qu'on voulait obtenir.

**Ce qui a été fait**
- ...

**Fichiers** : `chemin/fichier` (rôle en quelques mots)

**Résultat** : ce qui marche, avec des chiffres si possible.

**Problèmes rencontrés → solutions**
- problème → solution

**Reste à faire / à discuter**
- ...
```

---

## Vue d'ensemble

```
Scène MuJoCo  →  Téléopération clavier  →  Enregistrement LeRobot  →  Vérification du dataset
(robot + table + cube)   (gym-hil)            (images, état, actions)     (rechargement, vidéos)
```

| Étape | Date | État |
|---|---|---|
| 1. Installation | 2026-12-01 | fait |
| 2. Tranche verticale avec le Panda | 2026-12-06 | fait |
| 3. Scène xArm7 | 2026-12-07 | fait |
| 4. Cinématique inverse du xArm7 | 2026-12-07 | fait |
| 5. Environnement gym xArm7 | 2026-12-08 | fait |
| 6. Enregistrement de 5 démonstrations xArm7 | 2026-12-10 | fait |
| 7. Mise en ligne sur GitHub (branche `TEST1`, pull request #1) | 2026-12-10 | en relecture |
| 8. Nettoyage des datasets avant l'entraînement | 2026-12-16 | fait, à valider avec Emmanuel |

---

## 2026-12-01 — Installation

**Objectif** : avoir un environnement Python qui fait tourner MuJoCo, LeRobot et gym-hil, et le modèle du xArm7.

**Ce qui a été fait**
- Environnement virtuel Python (`.venv`) avec Python 3.13.
- Installation de LeRobot 0.7.0, gym-hil 0.1.14 et MuJoCo 3.8.1, versions figées.
- Téléchargement du modèle `ufactory_xarm7` de MuJoCo Menagerie (Google DeepMind), à une version fixe.
- Vérification : le xArm7 se charge, reste stable 3 s en simulation et s'affiche.

**Fichiers**
- `pyproject.toml` : dépendances directes.
- `requirements-lock.txt` : versions exactes de tous les paquets (résultat de `pip freeze`).
- `docs/installation.md` : procédure complète.

**Résultat** : installation fonctionnelle sous Windows 11, sans GPU dédié (Intel Iris Xe).

**Problèmes rencontrés → solutions**
- Le tutoriel LeRobot installe `lerobot[hilserl]`, qui contient `placo`, un paquet qui n'existe pas sous Windows → on installe les mêmes briques sans `placo` (il ne sert qu'aux robots réels).
- LeRobot 0.7.0 demande Python ≥ 3.12 (le README principal indique encore 3.10).

---

## 2026-12-06 — Tranche verticale avec le Panda

**Objectif** : faire tourner toute la chaîne une première fois avec l'exemple officiel de LeRobot (tutoriel `il_sim`, bras Franka Panda), avant de changer de robot.

**Ce qui a été fait**
- Téléopération au clavier du Panda dans la scène « attraper le cube » de gym-hil.
- Enregistrement de 5 démonstrations avec l'enregistreur de LeRobot (`lerobot.rl.gym_manipulator`).
- Rechargement du dataset avec `LeRobotDataset` et export d'une vidéo par épisode.

**Fichiers**
- `scripts/teleop.py` : piloter au clavier sans enregistrer (pour s'entraîner).
- `scripts/record.py` : lance l'enregistreur de LeRobot.
- `configs/record_panda_keyboard.json` : réglages de l'enregistrement (10 images/s, 5 épisodes, tâche « pick up the cube »).
- `envs/__init__.py` : déclare l'environnement avec des épisodes de 30 s.
- `scripts/check_dataset.py` : recharge le dataset et affiche son contenu.
- `scripts/visualize_dataset.py` : crée une vidéo lisible par épisode.

**Résultat** : dataset `data/panda_pick_cube` au format LeRobot v3.0, avec 5 épisodes et 419 images à 10 images/s. Il contient :
- `observation.images.front` et `observation.images.wrist` : 2 caméras en 128×128 ;
- `observation.state` : 18 valeurs ;
- `action` : 4 valeurs (dx, dy, dz, pince).

**Problèmes rencontrés → solutions**
- La configuration du tutoriel contient un champ `"type"` refusé par LeRobot 0.7.0 → champ retiré.
- Premiers essais enregistrés avec des actions toutes nulles : il faut appuyer sur **Espace** pour prendre le contrôle → touches documentées.
- Le message affiché par gym-hil se trompe sur certaines touches → vérifié dans le code et corrigé dans la documentation. En réalité : Échap = échec (et non Retour arrière), Ctrl droit ferme la pince, Ctrl gauche l'ouvre.
- Épisodes de 10 s trop courts pour attraper le cube → 30 s.
- Un appui sur Entrée pendant la sauvegarde terminait l'épisode suivant au bout d'une image → ces appuis sont ignorés au début de chaque épisode.
- Relancer un enregistrement échouait si le dossier existait déjà → l'ancien dossier est déplacé dans `data/archive/` (rien n'est supprimé).

---

## 2026-12-07 — Scène xArm7

**Objectif** : reproduire la scène « attraper le cube » avec le xArm7 à la place du Panda.

**Ce qui a été fait**
- Une scène avec une table, un cube de 4 cm et deux lumières.
- Le xArm7 de Menagerie est attaché à la scène par code, sans modifier le modèle officiel.
- Deux caméras, avec les mêmes noms que pour le Panda : `front` (fixe, devant le robot) et `wrist` (sur la pince).
- Compensation de gravité sur le bras.

**Fichiers**
- `scenes/pick_cube.xml` : table, cube, caméra de face, lumières.
- `envs/xarm7_scene.py` : assemble la scène et le robot, ajoute la caméra de poignet.
- `scripts/check_scene.py` : simule 3 s, vérifie la stabilité, enregistre des images.

**Résultat** : scène stable : la pince dérive de 0,0 mm et le cube de 0,1 mm en 3 s, sans aucun contact parasite.

**Problèmes rencontrés → solutions**
- Inclure le modèle Menagerie dans un fichier XML cassait les chemins des maillages → assemblage par code (API `MjSpec` de MuJoCo).
- Le bras s'affaissait de 12 mm sous son poids → compensation de gravité, comme le contrôleur du vrai xArm7.
- Le rendu des 2 caméras était trop lent (102 ms par pas pour un maximum de 100 ms) → une seule lumière projette des ombres (57 ms).

**Hypothèse** : les positions des caméras sont provisoires. Il faudra les aligner sur la plateforme réelle.

---

## 2026-12-07 — Cinématique inverse du xArm7

**Objectif** : commander le xArm7 avec les mêmes touches que le Panda. Au clavier, on donne un déplacement de la pince, alors que les moteurs du xArm7 attendent des angles.

**Ce qui a été fait**
- Contrôleur de cinématique inverse : à partir de la position voulue de la pince, il calcule les 7 angles cibles, puis les moteurs en position les atteignent. Il garde la pince orientée vers le bas et le bras proche de sa posture de repos.
- Test sans clavier : la pince va vers plusieurs points, puis une prise du cube est simulée avec des mouvements scriptés.

**Fichiers**
- `envs/xarm7_ik.py` : le contrôleur.
- `scripts/check_ik.py` : le test (produit une vidéo `outputs/xarm7_ik/pick_test.mp4`).

**Résultat** :
- erreur < 1 mm sur les angles calculés ;
- erreur de suivi < 4 mm en simulation ;
- inclinaison de la pince < 0,5° ;
- aucun contact avec la table ;
- cube soulevé de 17,8 cm.

---

## 2026-12-08 — Environnement gym xArm7

**Objectif** : brancher le xArm7 sur les outils de gym-hil (clavier, fenêtre de visualisation) et sur l'enregistreur de LeRobot, sans les modifier.

**Ce qui a été fait**
- Un environnement xArm7 qui a exactement la même interface que celui du Panda : mêmes actions, mêmes observations, mêmes caméras.
- Mêmes règles que gym-hil :
  - un appui = 2,5 cm de déplacement ;
  - succès automatique quand le cube est soulevé de 10 cm ;
  - la pince reste dans une zone de travail qui l'empêche de toucher la table.
- Configuration d'enregistrement pour le xArm7.

**Fichiers**
- `envs/xarm7_pick_env.py` : l'environnement.
- `envs/__init__.py` : déclaration de `gym_hil/XArm7PickCubeKeyboard-v0`.
- `configs/record_xarm7_keyboard.json` : réglages de l'enregistrement.
- `scripts/check_xarm7_env.py` : vérifie le format, simule une prise du cube avec les mêmes actions que le clavier et mesure la vitesse.

**Résultat** : le format est identique à celui du Panda. La vitesse est d'environ 15 pas/s avec les 2 caméras, au-dessus des 10 pas/s nécessaires.

---

## 2026-12-10 — Enregistrement de 5 démonstrations xArm7

**Objectif** : valider la chaîne complète avec le xArm7.

**Ce qui a été fait** : 5 démonstrations « attraper le cube » au clavier, puis rechargement et vérification du dataset.

**Résultat** : dataset `data/xarm7_pick_cube`, avec 5 épisodes réussis et 502 images à 10 images/s. Son format est identique à celui du dataset Panda.

**Remarques sur la qualité des données** (à discuter avec Emmanuel)
- Certaines images sont « immobiles » (le robot ne bouge pas pendant que l'opérateur réfléchit).
- Le cube est toujours au même endroit. On peut activer une position aléatoire (`random_block_position`) pour des données plus variées.

---

## 2026-12-10 — Mise en ligne sur GitHub

**Ce qui a été fait** : le code a été poussé sur la branche `TEST1`, et la pull request #1 (`TEST1` → `main`) a été ouverte pour relecture par l'équipe.

**Non versionné** (exclu par `.gitignore`) : les datasets (`data/`), les images et vidéos générées (`outputs/`), le modèle Menagerie (`third_party/`) et l'environnement Python (`.venv/`).

**Reste à faire / à discuter**
- **Espace d'action** (avec Emmanuel) : aujourd'hui x, y, z + pince, avec la pince toujours vers le bas. Il faudra au moins une rotation pour « verser ».
- **Clavier ou manette** (étude d'Aurélien) : le clavier suffit pour attraper un cube, mais il sera limité pour les trois gestes.
- **Format des données** à fixer et à consigner dans `docs/data_format.md`.
- **Prochaine étape technique** : la scène « verser » (table, récipient, bol, petites capsules, 2 caméras).

---

## 2026-12-16 — Nettoyage des datasets avant l'entraînement

**Objectif** : produire des datasets propres, qui se décrivent eux-mêmes et ne contiennent que des démonstrations réussies.

**Ce qui a été fait**
- Script qui écrit une **copie** nettoyée d'un dataset enregistré. L'original n'est jamais modifié.
- Épisodes rejetés :
  - terminés sans succès (Échap, temps écoulé, cube poussé hors de la zone) ;
  - de moins de 10 images. Pour gym-hil, appuyer sur Entrée vaut un succès : un « succès » de 4 images est un appui accidentel, pas une démonstration.
- Chaque rejet est tracé avec sa raison dans `cleaning_report.json` (critère « rejets tracés »).
- Colonnes d'apprentissage par renforcement supprimées : `next.reward`, `next.done`, `complementary_info.discrete_penalty`.
- Noms donnés aux 18 valeurs de `observation.state`, et `robot_type` renseigné.

**Fichiers** : `scripts/clean_dataset.py`, `docs/installation.md` (section « Préparer un dataset pour l'entraînement »).

**Résultat**
- `data/xarm7_pick_cube_clean` : 5 épisodes et 502 images conservés, 0 rejet. Il est rechargé sans erreur par `LeRobotDataset` et `check_dataset.py`.
- Test sur un ancien essai Panda : 4 rejets sur 5 (échecs), tous tracés. Le seul « succès », de 4 images, est aussi rejeté.

**Reste à faire / à discuter**
- **Avec Emmanuel** : valider ce format nettoyé (colonnes supprimées, noms de l'état) avant la vraie collecte.
