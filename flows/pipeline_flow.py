"""Orchestration Prefect du pipeline Mangaka : contrôle des données, évaluation, dérive, CT.

Tâches (dans l'ordre) :
  1. verifier_donnees   : dossiers présents + contrôle anti-fuite (aucune photo de test
                          identique à une photo d'entraînement, par empreinte MD5) ;
  2. evaluer_modeles    : évaluation légère des 3 modèles ONNX (Hayao, Shinkai, CycleGAN)
                          sur ~30 photos de test : écart moyen à la photo (« point zéro »)
                          et latence CPU, journalisés dans MLflow (expérience pipeline-prefect) ;
  3. surveiller_derive  : test de Kolmogorov-Smirnov sur les entrées (monitoring/drift.py) ;
  4. controle_qualite   : compare les métriques aux seuils. Si un seuil est franchi, on lève
                          l'alerte « réentraînement nécessaire » : c'est le déclencheur du
                          Continuous Training (CT).

Gestion des erreurs :
  - retries : une tâche qui échoue est relancée automatiquement (2 fois, 5 s d'attente) ;
  - simuler_echec=True : la 1re tentative de verifier_donnees échoue exprès, pour montrer
    la reprise automatique dans l'interface Prefect ;
  - hooks on_failure : un échec définitif (après les retries) est journalisé clairement.

Usage :
    prefect server start                                   # UI sur http://localhost:4200
    python -m flows.pipeline_flow                          # exécution normale
    python -m flows.pipeline_flow --simuler-echec          # montre les retries
    python -m flows.pipeline_flow --serve                  # CT planifié (chaque lundi 3 h)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from prefect import flow, get_run_logger, task
from prefect.runtime import task_run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))  # réutilise le code d'inférence de l'API (lecture seule)
sys.path.insert(0, str(ROOT))

from app.inference import StyleTransferEngine  # noqa: E402
from app.schemas import Style  # noqa: E402
from monitoring.drift import run_drift  # noqa: E402

DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"


# ---------- Hooks : journalisation des échecs définitifs ----------


def signaler_echec_tache(tache, run, state):
    get_run_logger().error(
        f"ÉCHEC DÉFINITIF de la tâche {run.name} après retries : {state.message}"
    )


def signaler_echec_flow(flow_obj, run, state):
    get_run_logger().error(f"Le pipeline {run.name} a échoué : {state.message}")


# ---------- Tâches ----------


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@task(retries=2, retry_delay_seconds=5, on_failure=[signaler_echec_tache])
def verifier_donnees(simuler_echec: bool = False) -> dict:
    """Présence des données et absence de fuite entre entraînement et test."""
    logger = get_run_logger()
    if simuler_echec and task_run.run_count == 1:
        # Panne simulée (ex. disque réseau indisponible) : Prefect relance la tâche.
        raise RuntimeError("Échec simulé à la 1re tentative : lecture des données impossible")

    train, test = DATA_DIR / "train_photo", DATA_DIR / "test_photo"
    for folder in (train, test, DATA_DIR / "Hayao", DATA_DIR / "Shinkai"):
        if not folder.is_dir():
            raise FileNotFoundError(f"Dossier manquant : {folder} (faire `dvc pull`)")

    train_hashes = {md5(p) for p in train.iterdir() if p.is_file()}
    test_files = [p for p in test.iterdir() if p.is_file()]
    fuites = [p.name for p in test_files if md5(p) in train_hashes]
    if fuites:
        raise ValueError(f"Fuite de données : {len(fuites)} photos de test aussi en entraînement")
    stats = {"n_train": len(train_hashes), "n_test": len(test_files), "fuites": 0}
    logger.info(f"Données OK : {stats}")
    return stats


@task(retries=2, retry_delay_seconds=5, on_failure=[signaler_echec_tache])
def evaluer_modeles(n_photos: int = 30) -> dict:
    """Écart moyen à la photo (0-255) et latence par style, sur n photos de test."""
    logger = get_run_logger()
    engine = StyleTransferEngine(models_dir=MODELS_DIR)
    engine.load()
    if not engine.ready:
        raise RuntimeError("Modèles ONNX illisibles")

    photos = sorted((DATA_DIR / "test_photo").iterdir())[:n_photos]
    metriques = {}
    for style in Style:
        if engine.engine_for(style) != "onnx":
            raise FileNotFoundError(f"Modèle ONNX absent pour {style.value} (faire `dvc pull`)")
        ecarts, latences = [], []
        for path in photos:
            image = Image.open(path).convert("RGB")
            sortie, latence = engine.stylize(image, style)
            photo = np.asarray(image.resize(sortie.size), dtype=np.float32)
            ecarts.append(float(np.abs(np.asarray(sortie, dtype=np.float32) - photo).mean()))
            latences.append(latence)
        metriques[f"ecart_moyen_{style.value}"] = round(float(np.mean(ecarts)), 2)
        metriques[f"latence_ms_{style.value}"] = round(float(np.median(latences)), 1)
    logger.info(f"Évaluation : {metriques}")
    return metriques


@task(on_failure=[signaler_echec_tache])
def surveiller_derive() -> dict:
    """Monitoring des entrées : test KS (rapport dans monitoring/reports + MLflow)."""
    rapport = run_drift(use_mlflow=False)
    get_run_logger().info(f"Dérive détectée par lot : {rapport['derive_detectee']}")
    return rapport["derive_detectee"]


@task
def controle_qualite(
    metriques: dict, derive: dict, seuil_ecart_min: float, seuil_latence_ms: float
) -> list[str]:
    """Compare aux seuils ; chaque alerte est un motif de réentraînement (CT)."""
    logger = get_run_logger()
    alertes = []
    for style in Style:
        ecart = metriques[f"ecart_moyen_{style.value}"]
        latence = metriques[f"latence_ms_{style.value}"]
        if ecart < seuil_ecart_min:
            alertes.append(f"{style.value} : style trop faible (écart {ecart} < {seuil_ecart_min})")
        if latence > seuil_latence_ms:
            alertes.append(f"{style.value} : trop lent ({latence} ms > {seuil_latence_ms} ms)")
    for lot, detectee in derive.items():
        if detectee and lot != "controle":
            alertes.append(f"dérive des données sur le lot « {lot} »")
    for alerte in alertes:
        logger.warning(f"RÉENTRAÎNEMENT NÉCESSAIRE : {alerte}")
    if not alertes:
        logger.info("Tous les contrôles qualité passent : pas de réentraînement.")
    return alertes


def journaliser_mlflow(stats: dict, metriques: dict, alertes: list[str], simuler_echec: bool):
    """Un run MLflow par exécution du pipeline (expérience pipeline-prefect)."""
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("pipeline-prefect")
    with mlflow.start_run(run_name=f"prefect-{time.strftime('%Y%m%d-%H%M%S')}"):
        mlflow.log_params({"simuler_echec": simuler_echec, **stats})
        mlflow.log_metrics({**metriques, "n_alertes": len(alertes)})
        mlflow.set_tag("reentrainement_necessaire", str(bool(alertes)))


# ---------- Flow ----------


@flow(name="mangaka-pipeline", on_failure=[signaler_echec_flow], log_prints=True)
def mangaka_pipeline(
    simuler_echec: bool = False,
    n_photos: int = 30,
    seuil_ecart_min: float = 10.0,
    seuil_latence_ms: float = 3000.0,
    bloquer_si_alerte: bool = False,
) -> list[str]:
    stats = verifier_donnees(simuler_echec)
    metriques = evaluer_modeles(n_photos)
    derive = surveiller_derive()
    alertes = controle_qualite(metriques, derive, seuil_ecart_min, seuil_latence_ms)
    try:
        journaliser_mlflow(stats, metriques, alertes, simuler_echec)
    except Exception as exc:  # MLflow arrêté : le pipeline ne doit pas échouer pour autant
        get_run_logger().warning(f"MLflow indisponible : {exc}")
    if alertes and bloquer_si_alerte:
        raise RuntimeError(f"{len(alertes)} alerte(s) : réentraînement nécessaire")
    return alertes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect Mangaka")
    parser.add_argument("--simuler-echec", action="store_true")
    parser.add_argument("--serve", action="store_true", help="CT planifié chaque lundi à 3 h")
    args = parser.parse_args()
    if args.serve:
        # Continuous Training périodique : le flow tourne chaque semaine (cron).
        mangaka_pipeline.serve(name="ct-hebdomadaire", cron="0 3 * * 1")
    else:
        mangaka_pipeline(simuler_echec=args.simuler_echec)
