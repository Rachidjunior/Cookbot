# CookBot

Chaîne de simulation et de téléopération pour trois gestes culinaires (verser, mélanger, couper) avec un bras UFactory xArm7 simulé dans MuJoCo, et enregistrement des démonstrations au format LeRobot.

Projet ingénieur 3A IMT Atlantique, équipe RAMBO.

## Prérequis

- Python **3.12 ou 3.13** (LeRobot 0.7.0 exige Python ≥ 3.12)
- git
- Environ 3 Go d'espace disque (PyTorch inclus)
- Aucun GPU n'est nécessaire pour la simulation (le GPU sert seulement à l'entraînement du VLA)

Testé sur : Windows 11, Python 3.13.15, CPU Intel i5-1135G7 sans GPU dédié.

## Installation

### 1. Cloner le dépôt et créer l'environnement Python

Windows (PowerShell, terminal par défaut de VS Code) :

```powershell
git clone <url-du-depot> cookbot
cd cookbot
python -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # une seule fois par machine
.venv\Scripts\Activate.ps1
```

Windows (Git Bash) :

```bash
git clone <url-du-depot> cookbot
cd cookbot
python -m venv .venv
source .venv/Scripts/activate
```

Une fois activé, `(.venv)` apparaît au début de la ligne du terminal. Il faut réactiver l'environnement à chaque nouveau terminal.

Linux / macOS :

```bash
git clone <url-du-depot> cookbot
cd cookbot
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Installer les dépendances (versions figées)

```bash
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

`requirements-lock.txt` contient les versions exactes de tous les paquets. Les dépendances directes sont listées dans `pyproject.toml`.

> **Écart volontaire par rapport au tutoriel LeRobot.** Le tutoriel installe `lerobot[hilserl]`, qui inclut `placo`. Ce paquet ne sert qu'à la cinématique des robots réels et n'existe pas pour Windows. On installe donc les mêmes briques sans `placo`.

### 3. Récupérer le modèle xArm7 (MuJoCo Menagerie)

On ne télécharge que le dossier `ufactory_xarm7`, à une version fixe :

```bash
mkdir -p third_party && cd third_party
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie
git sparse-checkout set ufactory_xarm7
git checkout 79a68d43c43bf2a2b281495be4c0fe7759506db2
cd ../..
```

### 4. Vérifier l'installation

```bash
python scripts/check_scene.py
```

Le script charge la scène xArm7, simule 3 secondes, vérifie que tout reste stable et enregistre des images dans `outputs/xarm7_scene/`. Si le message final est `OK`, l'installation fonctionne.

Sur Linux sans écran, choisir d'abord le moteur de rendu : `export MUJOCO_GL=egl` (avec GPU) ou `export MUJOCO_GL=osmesa` (CPU seul). Sous Windows, il n'y a rien à faire.

## Utilisation

Toutes les commandes se lancent depuis le dossier `cookbot`, environnement activé.

### Voir le xArm7

```bash
python -m mujoco.viewer --mjcf=third_party/mujoco_menagerie/ufactory_xarm7/scene.xml
```

Panneau de droite → *Control* : un curseur par articulation et un pour la pince.

### Voir et vérifier la scène xArm7 « attraper le cube »

```bash
python -m envs.xarm7_scene          # ouvre la scène dans le viewer
python scripts/check_scene.py       # simule 3 s, vérifie la stabilité, enregistre des images
```

`check_scene.py` vérifie que le robot tient sa position, que le cube reste immobile et que rien ne se touche, puis enregistre une vue d'ensemble et les images des caméras `front` et `wrist` dans `outputs/xarm7_scene/`. Les choix de construction de la scène sont expliqués dans [decisions.md](decisions.md).

### Tester le contrôleur du xArm7 (cinématique inverse), sans clavier

```bash
python scripts/check_ik.py
```

Envoie la pince vers plusieurs points, puis simule une prise du cube scriptée (pas de 2,5 cm à 10 Hz, comme au clavier). Vérifie la précision, l'inclinaison de la pince, l'absence de contact avec la table et que le cube est bien soulevé. Vidéo dans `outputs/xarm7_ik/pick_test.mp4`.

### Tester l'environnement xArm7 complet, sans clavier

```bash
python scripts/check_xarm7_env.py
```

Crée l'environnement `XArm7PickCubeKeyboard-v0` avec les mêmes arguments que l'enregistreur de LeRobot, vérifie que les observations et les actions ont le même format que pour le Panda, fait une prise du cube scriptée avec les mêmes actions que le clavier et mesure la vitesse (il faut au moins 10 pas/s).

### Téléopérer au clavier (sans enregistrer)

```bash
python scripts/teleop.py                 # xArm7
python scripts/teleop.py --robot panda   # Panda de gym-hil
```

| Touche | Action |
|---|---|
| Espace | prendre / rendre le contrôle (à faire en premier) |
| Flèche haut / bas | avancer / reculer (axe x) |
| Flèche gauche / droite | aller à gauche / à droite (axe y) |
| Shift gauche / droit | descendre / monter (axe z) — maintenir la touche |
| Ctrl droit | fermer la pince (action pince = 2) |
| Ctrl gauche | ouvrir la pince (action pince = 0) |
| Entrée | finir l'épisode en succès |
| Échap | finir l'épisode en échec (et non « quitter », contrairement au message affiché) |

> Dans le code de gym-hil, Ctrl droit s'appelle « open » et Ctrl gauche « close », mais l'effet réel est l'inverse : l'action 2 augmente la commande de la pince jusqu'à 255, ce qui la ferme (vérifié sur les épisodes enregistrés).
>
> Le message affiché par gym-hil indique « Backspace : échec », mais cette touche n'est pas gérée dans le code de gym-hil 0.1.14 : c'est Échap qui termine l'épisode en échec. La touche R (« recommencer l'épisode ») n'est pas non plus prise en compte au clavier : un épisode raté se termine avec Échap et reste enregistré (récompense 0).
>
> Entre deux épisodes, la sauvegarde des vidéos prend quelques secondes (messages `Svt[info]`). Attendre le message `=== Episode N started ===` avant d'appuyer sur une touche. Les appuis sur Entrée/Échap faits pendant cette attente sont ignorés (correctif dans `envs/__init__.py`). Ne pas arrêter avec Ctrl+C au milieu d'un épisode : l'épisode en cours serait incomplet.

### Tranche verticale : enregistrer, recharger, vérifier (tutoriel `il_sim`)

1. Enregistrer 5 épisodes « attraper le cube » au clavier :

   ```bash
   python scripts/record.py --config_path configs/record_panda_keyboard.json
   ```

   `scripts/record.py` lance l'enregistreur de LeRobot (`lerobot.rl.gym_manipulator`) sans le modifier. Il déclare seulement avant notre environnement `PandaPickCubeKeyboardLong-v0` : le même que celui de gym-hil, mais avec des épisodes de 30 s au lieu de 10 s (voir `envs/__init__.py`).

   Le dataset est écrit dans `data/panda_pick_cube/` (il n'est **pas** publié sur Hugging Face). Si ce dossier existe déjà (essai précédent), il est automatiquement déplacé dans `data/archive/<nom>_<date-heure>/` avant l'enregistrement : rien n'est supprimé.

2. Recharger et vérifier le dataset :

   ```bash
   python scripts/check_dataset.py --root data/panda_pick_cube
   ```

   Le script affiche le contenu (épisodes, images, horodatages) et enregistre des images d'exemple dans `outputs/panda_pick_cube/`.

3. Regarder les épisodes :

   ```bash
   python scripts/visualize_dataset.py --root data/panda_pick_cube
   ```

   Crée une vidéo par épisode (`outputs/panda_pick_cube/episode_<i>.mp4`), caméras côte à côte (face à gauche, poignet à droite), agrandies ×4 et en H.264, lisible par n'importe quel lecteur. Les vidéos brutes du dataset (`data/panda_pick_cube/videos/`) sont en AV1, que le lecteur de Windows ne lit pas toujours.

> La configuration du tutoriel officiel contient un champ `"env": {"type": ...}` qui est refusé par LeRobot 0.7.0 : il est retiré dans `configs/record_panda_keyboard.json`.

### Enregistrer avec le xArm7

Même procédure, avec la configuration xArm7 :

```bash
python scripts/record.py --config_path configs/record_xarm7_keyboard.json
python scripts/check_dataset.py --root data/xarm7_pick_cube
python scripts/visualize_dataset.py --root data/xarm7_pick_cube
```

Puis préparer une copie propre pour l'entraînement (voir la section suivante) :

```bash
python scripts/clean_dataset.py --root data/xarm7_pick_cube
```

Le dataset a exactement le même format que celui du Panda (`observation.images.front`, `observation.images.wrist`, `observation.state` à 18 valeurs, `action` à 4 valeurs). L'épisode se termine automatiquement en succès dès que le cube est soulevé de 10 cm (même règle que gym-hil). Pour saisir le cube, descendre la pince jusqu'en bas (elle s'arrête à 1 cm de la table), puis fermer.

### Préparer un dataset pour l'entraînement

L'enregistreur de LeRobot est prévu pour l'apprentissage par renforcement. Il ajoute toujours des colonnes de récompense et ne nomme pas les 18 valeurs de l'état. `scripts/clean_dataset.py` écrit une **nouvelle** copie, `data/<nom>_clean/`, sans jamais modifier l'enregistrement d'origine. Dans cette copie :

- les épisodes ratés sont retirés : terminés sans succès, ou de moins de 10 images (1 s), ce qui correspond à un appui accidentel sur Entrée ;
- chaque rejet est noté, avec sa raison, dans `cleaning_report.json` ;
- les colonnes `next.reward`, `next.done` et `complementary_info.discrete_penalty` sont supprimées (un VLA ne les utilise pas) ;
- `observation.state` reçoit des noms (`joint1_pos` … `joint7_pos`, `joint1_vel` … `joint7_vel`, `gripper_cmd`, `tcp_x`, `tcp_y`, `tcp_z`) et `robot_type` vaut `xarm7`.

```bash
python scripts/clean_dataset.py --root data/xarm7_pick_cube
python scripts/check_dataset.py --root data/xarm7_pick_cube_clean
```

Options : `--robot-type panda` pour un dataset Panda, `--min-frames N` pour changer la durée minimale, `--keep-failures` pour tout garder.

## Organisation du dépôt

```
scenes/       scènes MuJoCo (pour l'instant : pick_cube.xml, scène de test)
envs/         scène xArm7, cinématique inverse, environnement gym
scripts/      téléopération, enregistrement, vérifications, vidéos
configs/      configurations d'enregistrement (Panda, xArm7)
docs/         installation, décisions techniques, journal de bord
third_party/  modèle xArm7 de Menagerie (cloné, non versionné)
data/         datasets enregistrés (non versionnés)
outputs/      images et vidéos générées par les scripts (non versionnées)
```
