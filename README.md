# Mangaka

> Mangaka : transfert de style photo → anime (Hayao, Shinkai) avec CycleGAN et AnimeGAN, PyTorch, ONNX, FastAPI, React, DVC, MLflow, Docker.

Projet du module Deep Learning Avancé, **axe 2 (IA générative)** : transformer une photo
en image de style anime, avec un style au choix (Hayao, Shinkai).

- **Baseline** : CycleGAN (128×128, style Hayao)
- **Modèle avancé** : AnimeGAN (256×256, un générateur par style), exporté en ONNX
- **Métriques** : FID (proximité au style), LPIPS (préservation du contenu), Inception Score
- **Curseurs d'interpolation** : mélange des poids Hayao ↔ Shinkai et intensité du style
- **Stack** : PyTorch, MLflow, DVC, FastAPI + ONNX Runtime, React + Tailwind, Docker, GitHub Actions

## Démarrage en une commande

```bash
docker compose up --build
```

| Service  | Adresse                      |
|----------|------------------------------|
| Frontend   | http://localhost:3000                          |
| API        | http://localhost:8000/docs (métriques : `/metrics`) |
| MLflow     | http://localhost:5000                          |
| Grafana    | http://localhost:3001/d/mangaka/mangaka (admin / admin) |
| Prometheus | http://localhost:9090/targets                  |
| Prefect    | http://localhost:4200 (lancé à part, voir plus bas) |

Les modèles entraînés sont versionnés par DVC : récupérez-les avec `dvc pull` (ou `dvc checkout`
sur la machine qui les a produits) avant `docker compose up`. Sans `models/hayao.onnx` et
`models/shinkai.onnx`, l'API utilise un **modèle factice** (filtre cartoon) ; l'interface
indique « factice » ou « ONNX » pour chaque style.

## Chaîne MLOps

| Étape | Outil | Où regarder |
|-------|-------|-------------|
| Versioning du code | Git (branches `main`, `develop`) | historique GitHub |
| Versioning des données et modèles | DVC + remote local | `data/raw.dvc`, `models/*.onnx.dvc`, `dvc.yaml`, `params.yaml` |
| Expériences | MLflow (paramètres, métriques, artefacts) | http://localhost:5000, expérience `anime-style-transfer` |
| Model Registry | MLflow (stages + alias) | `anime-animegan-hayao`, `anime-animegan-shinkai` ; `src/models/registry.py` |
| Orchestration | Prefect (retries, hooks d'échec) | `flows/pipeline_flow.py`, http://localhost:4200 |
| CI | GitHub Actions | `.github/workflows/ci-tests.yml`, `docker-build.yml` |
| CD | GitHub Actions -> GHCR | `.github/workflows/cd.yml` |
| CT | Prefect : contrôle qualité + exécution hebdomadaire | deployment `ct-hebdomadaire` |
| Monitoring système | Prometheus + Grafana | `/metrics`, dashboard « Mangaka » |
| Monitoring modèle | dérive (test de Kolmogorov-Smirnov) | `monitoring/drift.py`, MLflow `monitoring-derive` |

### Données et hyperparamètres (DVC)

```bash
dvc remote list          # local-storage -> C:\Users\DELL\Desktop\dvc-storage (remote par défaut)
dvc pull                 # récupère données, checkpoints et modèles ONNX
dvc push                 # envoie les nouvelles versions
dvc dag                  # prepare_hayao -> train_hayao -> evaluate_hayao
dvc status               # étapes à refaire (code, données ou params.yaml modifiés)
```

Les hyperparamètres sont dans `params.yaml` (sections `train`, `train_cyclegan`, `evaluate`) :
les scripts les lisent comme valeurs par défaut (`src/utils/params.py`) et DVC les suit
(`params:` dans `dvc.yaml`). Un argument en ligne de commande reste prioritaire.

### Orchestration et Continuous Training (Prefect)

```bash
prefect server start                               # interface sur http://localhost:4200
python -m flows.pipeline_flow                      # exécution normale
python -m flows.pipeline_flow --simuler-echec      # 1re tentative en échec -> retry automatique
python -m flows.pipeline_flow --serve              # CT planifié chaque lundi à 3 h (cron 0 3 * * 1)
```

Le flow `mangaka-pipeline` enchaîne : contrôle des données (présence, anti-fuite MD5
entre test et entraînement) -> évaluation des 3 modèles ONNX (écart à la photo, latence) ->
dérive des données -> contrôle qualité. Chaque seuil franchi produit l'alerte
« RÉENTRAÎNEMENT NÉCESSAIRE » (déclencheur du CT). Les tâches ont `retries=2` et des hooks
`on_failure` ; chaque exécution est journalisée dans MLflow (expérience `pipeline-prefect`).

### Monitoring

- **Système** : l'API expose `/metrics` (prédictions par style et statut, latence d'inférence,
  erreurs HTTP, CPU et mémoire du processus). Prometheus collecte toutes les 5 s ; Grafana
  affiche le dashboard « Mangaka » (provisionné depuis `monitoring/grafana/`).
- **Modèle** : `python -m monitoring.drift` compare luminance, saturation et contraste des
  photos entrantes à celles de l'entraînement (test KS) ; rapport dans `monitoring/reports/`
  et run MLflow dans l'expérience `monitoring-derive`.

### CI / CD

- **CI** (`ci-tests.yml`, à chaque push et pull request) : flake8, black, pytest (backend),
  eslint et build (frontend) ; `docker-build.yml` construit les images et teste `/health`.
- **CD** (`cd.yml`, après une CI verte sur `develop` ou `main`) : build des images, smoke test
  de l'API, puis publication sur GHCR : `ghcr.io/saif29057/mangaka-backend` et
  `mangaka-frontend` (tags = hash du commit et `latest`).

## API

| Méthode | Route                | Rôle                                                        |
|---------|----------------------|-------------------------------------------------------------|
| GET     | `/health`            | État du serveur, présence du GPU, version du modèle         |
| GET     | `/model/metadata`    | Nom, architecture, métriques (FID, LPIPS), styles           |
| POST    | `/predict`           | `file` + `style` (+ `mix`, `intensity`) -> JSON (image base64, latence) |
| POST    | `/predict/visualize` | mêmes champs -> PNG avant / après                           |

Curseurs : `mix` (0 = Hayao, 1 = Shinkai) interpole les **poids** des deux générateurs ONNX
(même architecture, Shinkai est affiné depuis Hayao) ; `intensity` (0 à 2) dose le style :
`photo + intensity × (anime − photo)`.

Erreurs : `400` si le fichier n'est pas une image, `503` si le modèle n'est pas instancié,
`422` si le style est inconnu ou si un curseur sort de ses bornes.

```bash
curl -F "file=@photo.jpg" -F "style=shinkai" http://localhost:8000/predict/visualize -o resultat.png
```

## Développement local

```bash
# Backend
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements-dev.txt
MODELS_DIR=models uvicorn app.main:app --reload --app-dir backend
pytest -q && flake8 backend src && black --check backend src

# Frontend (dans un autre terminal)
cd frontend && npm install && npm run dev      # http://localhost:5173
```

Après le premier `npm install`, committez `frontend/package-lock.json`.

## Données et entraînement

```bash
pip install -r requirements-train.txt
dvc init
# Télécharger le dataset AnimeGAN dans data/raw (voir data/README.md), puis :
dvc add data/raw && git add data/raw.dvc data/.gitignore
dvc remote add -d local-storage C:\Users\DELL\Desktop\dvc-storage   # remote utilisé (ou S3, gdrive)
dvc push

python -m src.data.dataset --style Hayao             # lissage des contours
python -m src.models.train --style Hayao --epochs 30
python -m src.models.evaluate --style Hayao --checkpoint checkpoints/hayao/generator.pt
python -m src.models.quantize --style hayao           # INT8 + comparaison au FP32
python -m src.models.registry --name anime-animegan-hayao --version 1 --stage Production
```

En pratique, l'entraînement a été fait sur GPU Kaggle avec `notebooks/kaggle_train.ipynb`
(deux runs, la limite d'une session étant de 12 h ; le notebook sait reprendre un run coupé).
Les poids, les ONNX et la base MLflow sont dans le `resultats.zip` produit par le notebook.

`evaluate.py` écrit `models/hayao.onnx` et `models/metrics.json` : le backend les charge au
démarrage. Pour envoyer les runs vers le serveur MLflow de docker-compose :
`export MLFLOW_TRACKING_URI=http://localhost:5000`.

### Contrat d'export ONNX

Le backend attend, pour chaque style, `models/<style>.onnx` avec une entrée `float32`
`(1, 3, H, W)` RGB dans `[-1, 1]` et une sortie de même forme, H et W dynamiques.

## Arborescence

```
.github/workflows/   ci-tests.yml (lint + pytest + build front), docker-build.yml, cd.yml (GHCR)
flows/               pipeline_flow.py (orchestration Prefect, retries, CT)
monitoring/          drift.py (dérive, test KS), prometheus/, grafana/ (dashboard), reports/
params.yaml          hyperparamètres (suivis par DVC)
data/                versionné par DVC
src/data/            dataset.py (dataset non apparié, lissage des contours)
src/models/          architecture.py, train.py, train_cyclegan.py, evaluate.py (FID, LPIPS, IS,
                     ONNX), quantize.py (INT8), registry.py (Staging / Production)
notebooks/           kaggle_train.ipynb (entraînement GPU, reprise après coupure)
rapport/             rapport_technique.tex + figures/
src/utils/           visualization.py (grilles avant/après ; tient lieu de gradcam.py)
backend/             FastAPI : app/main.py, schemas.py, inference.py, tests/test_api.py
frontend/            React + Tailwind : Dropzone, Webcam, StyleSelector, StyleSliders,
                     BeforeAfterSlider, LatencyBadge
docker-compose.yml   backend + frontend + MLflow + Prometheus + Grafana
dvc.yaml             pipeline prepare -> train -> evaluate
```

## Résultats (photos de test, jamais vues à l'entraînement)

| Modèle             | Résolution | FID ↓ | LPIPS ↓ |
|--------------------|-----------:|------:|--------:|
| CycleGAN (Hayao)   | 128        | 144,1 | 0,128   |
| AnimeGAN (Hayao)   | 256        | 180,1 | 0,041   |
| AnimeGAN (Shinkai) | 256        | 136,8 | 0,029   |

Détails, Inception Score, latences et analyse : `rapport/rapport_technique.tex`.

## Crédits des photos d'exemple

Les 4 photos de `frontend/public/examples` viennent de Wikimedia Commons, sous licence
**CC0** (domaine public), redimensionnées à 800 px de large.

| Fichier         | Sujet                       | Auteur           | Source |
|-----------------|-----------------------------|------------------|--------|
| `exemple-1.jpg` | Lac et montagnes            | Bonnie Moreland  | [Lake Mountain Landscape.jpg](https://commons.wikimedia.org/wiki/File:Lake_Mountain_Landscape.jpg) |
| `exemple-2.jpg` | Rue d'Amsterdam la nuit     | Fons Heijnsbroek | [Koningsstraat / Nieuwmarkt, Amsterdam](https://commons.wikimedia.org/wiki/File:2024_-_Photo_of_the_street_Koningsstraat_and_square_Nieuwmarkt_with_Christmas_lights_by_night_in_Amsterdam_city_in_winter_-_free_image_of_street_photography_in_The_Netherlands_by_Fons_Heijnsbroek.jpg) |
| `exemple-3.jpg` | Portrait de chat            | Anton Petrov     | [Cat portrait (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Cat_portrait_(Unsplash).jpg) |
| `exemple-4.jpg` | Maison traditionnelle       | Ted Moravec      | [A traditional house - Flickr - Ted Moravec.jpg](https://commons.wikimedia.org/wiki/File:A_traditional_house_-_Flickr_-_Ted_Moravec.jpg) |

## Équipe

| Membre                  | Rôle                                                  |
|-------------------------|-------------------------------------------------------|
| Saif Sbaiti             | Deep Learning et données (entraînement Kaggle, métriques, ONNX) |
| Mohamed Yosri Karchoud  | Full-Stack et DevOps (API FastAPI, React, Docker, CI) |
