# CookBot — Brief du projet pour Claude Code

> Ce document décrit le projet **CookBot** pour un agent de code (Claude Code). Il vaut instruction permanente pour ce dépôt. À lire en entier avant toute modification.

---

## 1. Le projet en bref

| Élément | Détail |
|---|---|
| **Nom** | CookBot — Machine Learning et manipulation robotique pour des tâches culinaires |
| **Cadre** | Projet ingénieur 3A, IMT Atlantique (Brest), équipe de recherche RAMBO |
| **Durée** | Octobre 2026 – mars 2027 |
| **Équipe** | Aurélien Gruchy (chef de projet), Emmanuel Kouassi (référent IA), Badreddine Marzouk (référent logiciel) |
| **Encadrants** | Christophe Lohr et Mihai Andries |
| **Robot** | Bras UFactory **xArm7** (7 axes) + caméras de profondeur, sur la plateforme réelle du laboratoire |

**Cas d'usage.** L'équipe RAMBO étudie l'aide à la préparation des repas pour le maintien de l'autonomie des personnes âgées.

**Problématique.** Construire une chaîne de simulation et de téléopération **simple, fiable et reproductible**, qui permet de réaliser trois gestes culinaires et de produire des données exploitables pour l'apprentissage.

**Point essentiel.** L'objectif est **le setup et les données**, pas la performance d'un modèle. Le VLA n'est entraîné que pour prouver que le format des données permet l'apprentissage.

---

## 2. La chaîne à construire

```
Scène simulée  →  Téléopération  →  Acquisition  →  Dataset LeRobot  →  Apprentissage (VLA)
(xArm7 + cuisine)  (manette/clavier)  (synchronisée)   (par geste)         (preuve de concept)
```

1. **Scène simulée** : xArm7 + objets de cuisine, caméras placées comme sur la plateforme réelle.
2. **Téléopération** : un humain pilote le bras (manette ou clavier ; choix final issu d'une étude comparative).
3. **Acquisition** : images, état du robot, actions et instruction en langage naturel, **synchronisés**.
4. **Dataset** : petits jeux de données par geste, au **format LeRobot**, publiés sur Hugging Face Hub.
5. **Apprentissage** : entraînement court d'un VLA léger sur ces données (preuve de concept).

### Les trois gestes

| Geste | Instruction type | Modélisation prévue en simulation |
|---|---|---|
| **Verser** | « verse le contenu dans le bol » | Pas de vrai liquide : de petits solides (capsules/sphères), comme les pâtes versées sur la plateforme réelle |
| **Mélanger** | « mélange le contenu du bol » | Une cuillère dans un bol rempli de petits objets libres |
| **Couper** | « coupe l'aliment » | L'aliment = deux corps reliés par une contrainte `weld` ; la contrainte est désactivée (`data.eq_active`) quand le couteau passe au bon endroit |

Ces simplifications sont **assumées** et doivent être documentées.

---

## 3. Périmètre

**Socle (obligatoire)**

- Scènes simulées avec le xArm7 pour les 3 gestes
- Téléopération clavier/souris ou manette
- Les 3 gestes réalisables en téléopération
- Enregistrement synchronisé images / états / actions / texte
- Petits jeux de données par geste, au format LeRobot
- Preuve de concept : entraînement simple d'un VLA
- Documentation et dépôt GitHub reproductibles

**Extensions (seulement si le socle est terminé)** : dataset de grande taille, évaluation des performances, VLA plus gros (π0, OpenVLA), commande en réalité virtuelle, déploiement sur le robot réel.

**Hors périmètre** : audio, entraînement d'un VLA from scratch.

### Critères de réussite

- **Couverture** : chacun des 3 gestes réalisé de bout en bout en téléopération.
- **Qualité des données** : épisodes lisibles, horodatages cohérents, rejets tracés.
- **Exploitabilité** : dataset chargé par LeRobot, entraînement VLA qui tourne.
- **Reproductibilité** : une personne extérieure au code lance le setup via le README.
- **Réutilisabilité** : procédure documentée pour générer plus de données.

---

## 4. Choix techniques (décidés)

| Brique | Outil | Raison |
|---|---|---|
| Simulateur | **MuJoCo** | Léger, stable, utilisé par LeRobot pour la simulation, faible besoin GPU |
| Modèle du robot | **MuJoCo Menagerie** — `ufactory_xarm7` | Modèle de qualité (Google DeepMind), licence BSD-3 |
| Téléopération + enregistrement | **LeRobot** + **gym-hil** | Téléopération manette/clavier et enregistrement direct en `LeRobotDataset` |
| Dataset | **Hugging Face Hub** | Dataset versionné |
| Code | **GitHub** | Code, issues, Kanban, wiki des décisions |

**Plan B** : Isaac Sim, uniquement si un GPU RTX est confirmé et si les encadrants demandent plus de réalisme visuel. Ne pas basculer sans décision d'équipe.

**Références à utiliser en priorité**

- Tutoriel LeRobot « imitation learning en simulation » (gym-hil, MuJoCo) : https://huggingface.co/docs/lerobot/il_sim
- MuJoCo Menagerie : https://github.com/google-deepmind/mujoco_menagerie
- Documentation MuJoCo : https://mujoco.readthedocs.io

---

## 5. Format des données — À FIXER AVEC EMMANUEL

Le format est l'interface entre la partie simulation (Badreddine) et la partie IA (Emmanuel). **Ne jamais le modifier sans accord explicite**, surtout après le début de la collecte.

Décisions encore ouvertes :

- **Espace d'action** : déplacement de l'effecteur (plus simple à téléopérer) ou positions articulaires.
- **Fréquence d'enregistrement** (fps).
- **Caméras** : nombre, noms des clés (`observation.images.<nom>`), résolution, position.
- **État** : contenu de `observation.state` (articulations, pince, pose de l'effecteur ?).
- **Instruction texte** : formulation exacte pour chaque geste.

Une fois décidé, consigner le format dans `docs/data_format.md` et le faire vérifier par un test automatique.

---

## 6. Organisation du dépôt (proposée)

```
cookbot/
├── CLAUDE.md               # ce fichier
├── README.md               # installation et utilisation, testés par un tiers
├── pyproject.toml          # dépendances figées
├── scenes/                 # fichiers MJCF (XML) : xarm7 + scènes verser / mélanger / couper
│   └── assets/             # meshes des objets
├── envs/                   # environnements gym (basés sur gym-hil)
├── scripts/                # record, replay, visualize, check_dataset
├── tests/                  # chargement des scènes, format des épisodes, stabilité physique
└── docs/                   # data_format.md, décisions, simplifications des gestes
```

---

## 7. Rôles

| Membre | Rôle | Lot |
|---|---|---|
| Aurélien Gruchy (AG) | Chef de projet | Planning, risques, comptes rendus, étude des interfaces de téléopération, impacts sociétaux |
| Emmanuel Kouassi (EK) | Référent IA | Format et pipeline LeRobot, contrôle qualité des données, preuve de concept VLA |
| Badreddine Marzouk (BM) | Référent logiciel | Simulateur, modèle xArm7 et scènes, interface de téléopération, dépôt GitHub, vidéo |

Tous : collecte des démonstrations, revue de code croisée, rédaction, soutenances. Les choix structurants sont collectifs.

---

## 8. Jalons

| Jalon | Contenu |
|---|---|
| **J1 — 17 décembre 2026** | Choix techniques : simulateur, interface de téléopération, définition des 3 gestes |
| J2 | Pipeline démontré (tranche verticale de bout en bout) |
| J3 | Soutenance technique |
| J4 | Setup complet : 3 scènes + téléopération |
| J5 | Données des 3 gestes collectées |
| J6 | Gel des résultats, puis rapport, poster, vidéo, forum |

Vacances de Noël entre J1 et la suite. Points avec les encadrants toutes les 2 semaines.

---

## 9. Premières tâches (avant J1)

1. **Environnement** : Python ≥ 3.10, installer LeRobot avec `pip install -e ".[hilserl]"` (inclut gym-hil et MuJoCo), cloner Menagerie, ouvrir `ufactory_xarm7/scene.xml` dans le viewer. Vérifier si le modèle inclut une pince ; sinon en ajouter une.
2. **Tranche verticale** : faire tourner le tutoriel `il_sim` tel quel (Panda), enregistrer 5 épisodes, les recharger et les visualiser.
3. **xArm7** : remplacer le Panda par le xArm7 dans l'environnement gym-hil (articulations, espace d'action, pince).
4. **Scène « verser »** : table, récipient, bol, capsules, 2 caméras.
5. **Mesures** : FPS avec 2 caméras actives ; temps d'installation via le README.
6. **Test de bout en bout** : 5 épisodes « verser » avec le xArm7, rechargés par `LeRobotDataset`.

---

## 10. Règles de travail pour Claude Code

**Pédagogie (le plus important)**

- Badreddine doit **comprendre et pouvoir défendre tout le code** (soutenances, entretiens). Après chaque changement : expliquer en français, simplement, ce qui a été fait et pourquoi.
- Préférer des changements **petits et lisibles** à de gros blocs. Un commit = une idée.
- Signaler clairement ce qui est une simplification ou une hypothèse.

**Technique**

- Rendu sans écran : `export MUJOCO_GL=egl` (GPU) ou `osmesa` (CPU).
- Vérifier visuellement les scènes en générant des images (rendu hors écran) plutôt que de supposer.
- Après toute modification d'une scène : charger le modèle, simuler quelques secondes, vérifier l'absence d'instabilité (objets qui traversent, explosion numérique).
- Fixer les versions des dépendances. Tout ce qui est nécessaire pour lancer le projet doit être dans le README.
- Code et commentaires en anglais ; documentation (README, docs/) en français.

**Ce qu'il ne faut pas faire sans demander**

- Changer le simulateur, le format des données ou l'espace d'action.
- Supprimer ou réécrire des épisodes déjà enregistrés.
- Pousser sur `main` directement ; publier un dataset sur Hugging Face Hub.
- Toucher aux lots d'Aurélien ou d'Emmanuel sans le signaler.

**Ce que Claude Code ne peut pas faire** : les démonstrations en téléopération (faites par l'équipe, à la manette, sur leurs machines).

**Usage de l'IA** : l'usage de l'IA générative pour le code doit être déclaré dans le dossier du projet.

---

## 11. Points encore ouverts

- GPU : un GPU de l'école sera fourni plus tard (pour l'entraînement du VLA). En attendant, la machine de BM n'a pas de GPU dédié (Intel Iris Xe) : simulation et rendu sur CPU/iGPU.
- Matériel de téléopération (manette, VR ?)
- Positions exactes des caméras sur la plateforme réelle
- Format des données (section 5)
- Date exacte du forum
