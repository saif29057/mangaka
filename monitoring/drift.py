"""Monitoring du modèle : détection de dérive des données (data drift) en entrée.

Idée : les photos envoyées en production doivent ressembler à celles de l'entraînement.
On compare trois caractéristiques simples de chaque image (luminance, saturation, contraste)
entre un lot de référence (photos d'entraînement) et un lot « production », avec un test de
Kolmogorov-Smirnov à deux échantillons (scipy). Si p < seuil pour une caractéristique,
la distribution a changé : on signale une dérive (et donc un possible réentraînement, CT).

Lots « production » évalués :
  - controle  : d'autres photos d'entraînement, jamais vues par la référence (pas de dérive
                attendue : sert à vérifier que le test ne crie pas au loup) ;
  - test      : les photos de test du jeu de données (constat réel : elles sont plus saturées
                et plus contrastées que les photos d'entraînement, donc une dérive est détectée) ;
  - assombri  : les photos de test assombries et bruitées (dérive simulée, photos de nuit).

Usage :
    python -m monitoring.drift                 # rapport + log MLflow (http://localhost:5000)
    python -m monitoring.drift --no-mlflow     # rapport seulement
Sorties : monitoring/reports/drift_report.json et drift_report.html
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "raw" / "train_photo"
TEST_DIR = ROOT / "data" / "raw" / "test_photo"
REPORTS_DIR = ROOT / "monitoring" / "reports"
FEATURES = ("luminance", "saturation", "contraste")


def list_images(folder: Path, n: int, seed: int = 0) -> list[Path]:
    """Échantillon reproductible de n images du dossier."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(seed).shuffle(files)
    return files[:n]


def image_features(image: Image.Image) -> dict[str, float]:
    """Luminance moyenne, saturation moyenne et contraste (écart-type de la luminance)."""
    image = image.convert("RGB").resize((128, 128))
    luminance = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    saturation = np.asarray(image.convert("HSV"), dtype=np.float32)[..., 1] / 255.0
    return {
        "luminance": float(luminance.mean()),
        "saturation": float(saturation.mean()),
        "contraste": float(luminance.std()),
    }


def degrade(image: Image.Image, seed: int) -> Image.Image:
    """Simule une dérive : photo de nuit (assombrie, désaturée) avec du bruit de capteur."""
    image = ImageEnhance.Brightness(image.convert("RGB")).enhance(0.45)
    image = ImageEnhance.Color(image).enhance(0.6)
    noise = np.random.default_rng(seed).normal(0, 12, (image.height, image.width, 3))
    array = np.clip(np.asarray(image, dtype=np.float32) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def batch_features(paths: list[Path], degraded: bool = False) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {f: [] for f in FEATURES}
    for i, path in enumerate(paths):
        image = Image.open(path)
        if degraded:
            image = degrade(image, seed=i)
        for name, value in image_features(image).items():
            values[name].append(value)
    return values


def compare(reference: dict, current: dict, alpha: float) -> dict:
    """Test KS par caractéristique : statistique, p-value et décision de dérive."""
    results = {}
    for name in FEATURES:
        stat, p_value = ks_2samp(reference[name], current[name])
        results[name] = {
            "ks_stat": round(float(stat), 4),
            "p_value": float(p_value),
            "moyenne_reference": round(float(np.mean(reference[name])), 4),
            "moyenne_production": round(float(np.mean(current[name])), 4),
            "derive": bool(p_value < alpha),
        }
    return results


def write_reports(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "drift_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    for lot, features in report["lots"].items():
        for name, r in features.items():
            color = "#fdd" if r["derive"] else "#dfd"
            rows.append(
                f"<tr style='background:{color}'><td>{html.escape(lot)}</td><td>{name}</td>"
                f"<td>{r['moyenne_reference']}</td><td>{r['moyenne_production']}</td>"
                f"<td>{r['ks_stat']}</td><td>{r['p_value']:.2e}</td>"
                f"<td>{'DÉRIVE' if r['derive'] else 'ok'}</td></tr>"
            )
    html_path = out_dir / "drift_report.html"
    html_path.write_text(
        "<!DOCTYPE html><html lang='fr'><meta charset='utf-8'><title>Rapport de dérive</title>"
        "<body style='font-family:sans-serif'><h1>Rapport de dérive des données</h1>"
        f"<p>{report['date']} · référence : {report['n_reference']} photos d'entraînement · "
        f"test de Kolmogorov-Smirnov, seuil p &lt; {report['alpha']}</p>"
        "<table border='1' cellpadding='6' style='border-collapse:collapse'>"
        "<tr><th>Lot</th><th>Caractéristique</th><th>Moy. référence</th><th>Moy. production</th>"
        "<th>KS</th><th>p-value</th><th>Décision</th></tr>"
        + "".join(rows)
        + "</table></body></html>",
        encoding="utf-8",
    )
    return json_path, html_path


def log_to_mlflow(report: dict, files: tuple[Path, Path]) -> None:
    """Journalise les statistiques KS et les rapports dans MLflow (expérience dédiée)."""
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment("monitoring-derive")
    with mlflow.start_run(run_name=f"drift-{datetime.now():%Y%m%d-%H%M%S}"):
        mlflow.log_params({"n_reference": report["n_reference"], "alpha": report["alpha"]})
        for lot, features in report["lots"].items():
            for name, r in features.items():
                mlflow.log_metric(f"{lot}_{name}_ks", r["ks_stat"])
                mlflow.log_metric(f"{lot}_{name}_derive", int(r["derive"]))
            mlflow.log_metric(f"{lot}_derive", int(any(r["derive"] for r in features.values())))
        for path in files:
            mlflow.log_artifact(str(path), artifact_path="drift")


def run_drift(
    n_reference: int = 200, n_current: int = 100, alpha: float = 0.01, use_mlflow: bool = True
) -> dict:
    """Calcule la dérive, écrit les rapports et renvoie le résumé (utilisé par le flow Prefect)."""
    train_paths = list_images(TRAIN_DIR, n_reference + n_current)
    reference = batch_features(train_paths[:n_reference])
    test_paths = list_images(TEST_DIR, n_current, seed=1)
    lots = {
        "controle": compare(reference, batch_features(train_paths[n_reference:]), alpha),
        "test": compare(reference, batch_features(test_paths), alpha),
        "assombri": compare(reference, batch_features(test_paths, degraded=True), alpha),
    }
    report = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "n_reference": n_reference,
        "n_production": n_current,
        "alpha": alpha,
        "lots": lots,
        "derive_detectee": {lot: any(r["derive"] for r in f.values()) for lot, f in lots.items()},
    }
    files = write_reports(report, REPORTS_DIR)
    if use_mlflow:
        try:
            log_to_mlflow(report, files)
        except Exception as exc:  # MLflow arrêté : le rapport local reste disponible
            print(f"MLflow indisponible, rapport local seulement : {exc}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Détection de dérive (test KS)")
    parser.add_argument("--n-reference", type=int, default=200)
    parser.add_argument("--n-current", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    report = run_drift(args.n_reference, args.n_current, args.alpha, not args.no_mlflow)
    for lot, drift in report["derive_detectee"].items():
        print(f"Lot {lot:9s} : {'DÉRIVE DÉTECTÉE' if drift else 'pas de dérive'}")
        for name, r in report["lots"][lot].items():
            print(f"   {name:10s} KS={r['ks_stat']:.3f}  p={r['p_value']:.2e}")
    print(f"Rapports : {REPORTS_DIR}")


if __name__ == "__main__":
    main()
