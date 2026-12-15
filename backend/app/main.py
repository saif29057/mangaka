"""API FastAPI : transfert de style anime (photo -> Hayao / Shinkai / baseline CycleGAN)."""

from __future__ import annotations

import base64
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .inference import (
    MAX_SIDE,
    MODEL_VERSION,
    STYLE_INFO,
    InvalidImageError,
    ModelNotReadyError,
    StyleTransferEngine,
    decode_image,
    png_bytes,
    side_by_side,
)
from .schemas import (
    ErrorResponse,
    HealthResponse,
    ModelMetadata,
    PredictionResponse,
    Style,
    StyleInfo,
)

engine = StyleTransferEngine()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(engine.load)
    yield


app = FastAPI(
    title="Anime Style Transfer API",
    description="Transforme une photo en image de style anime (Hayao, Shinkai, CycleGAN).",
    version=MODEL_VERSION,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Monitoring système et modèle, lu par Prometheus sur /metrics puis affiché dans Grafana.
# Les métriques du processus (CPU, mémoire, descripteurs) sont exposées par défaut.
PREDICTIONS = Counter(
    "mangaka_predictions_total",
    "Nombre de prédictions, par style, moteur (onnx/dummy) et statut (ok/error)",
    ["style", "engine", "status"],
)
INFERENCE_LATENCY = Histogram(
    "mangaka_inference_latency_seconds",
    "Durée d'inférence côté serveur, par style",
    ["style"],
    buckets=(0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10),
)
HTTP_ERRORS = Counter("mangaka_http_errors_total", "Réponses HTTP en erreur, par code", ["code"])


@app.middleware("http")
async def count_http_errors(request: Request, call_next):
    """Compte toutes les réponses 4xx/5xx (image invalide, modèle non prêt, validation...)."""
    response = await call_next(request)
    if response.status_code >= 400:
        HTTP_ERRORS.labels(code=str(response.status_code)).inc()
    return response


ERRORS = {
    400: {"model": ErrorResponse, "description": "Le fichier n'est pas une image valide"},
    503: {"model": ErrorResponse, "description": "Modèle non instancié"},
}


def load_metrics() -> dict[str, float | None]:
    """Lit models/metrics.json (écrit par src/models/evaluate.py) s'il existe."""
    metrics: dict[str, float | None] = {"fid": None, "lpips": None}
    path = Path(engine.models_dir) / "metrics.json"
    if path.is_file():
        metrics.update(json.loads(path.read_text(encoding="utf-8")))
    return metrics


MIX_FORM = Form(
    None,
    ge=0.0,
    le=1.0,
    description=(
        "Interpolation des poids Hayao -> Shinkai (0 à 1). Remplace style si fourni ;"
        " ignoré avec le style cyclegan (architecture différente)."
    ),
)
INTENSITY_FORM = Form(
    1.0,
    ge=0.0,
    le=2.0,
    description="Dosage du style : 0 = photo, 1 = sortie du modèle, 2 = style accentué",
)


async def run_inference(file: UploadFile, style: Style, mix: float | None, intensity: float):
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Modèle non instancié.")
    data = await file.read()
    engine_name = engine.engine_for(style)
    try:
        image = decode_image(data)
        output, latency_ms = await run_in_threadpool(engine.stylize, image, style, mix, intensity)
    except InvalidImageError as exc:
        PREDICTIONS.labels(style.value, engine_name, "error").inc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelNotReadyError as exc:
        PREDICTIONS.labels(style.value, engine_name, "error").inc()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    PREDICTIONS.labels(style.value, engine_name, "ok").inc()
    INFERENCE_LATENCY.labels(style.value).observe(latency_ms / 1000.0)
    return image, output, latency_ms


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    """Métriques au format Prometheus (scrapées toutes les 5 s par le service prometheus)."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
async def health() -> HealthResponse:
    """État du serveur, présence du GPU et version du modèle chargé."""
    return HealthResponse(
        status="ok" if engine.ready else "loading",
        gpu_available=engine.gpu_available(),
        model_loaded=engine.ready,
        model_version=MODEL_VERSION,
    )


@app.get(
    "/model/metadata",
    response_model=ModelMetadata,
    responses={503: ERRORS[503]},
    tags=["model"],
)
async def model_metadata() -> ModelMetadata:
    """Nom, architecture, métriques de validation et styles disponibles."""
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Modèle non instancié.")
    styles = [
        StyleInfo(
            name=style,
            label=STYLE_INFO[style][0],
            description=STYLE_INFO[style][1],
            engine=engine.engine_for(style),
        )
        for style in Style
    ]
    return ModelMetadata(
        name="anime-style-transfer",
        architecture=(
            "AnimeGAN (générateur feed-forward, un modèle par style)"
            " + baseline CycleGAN (générateur ResNet, Hayao)"
        ),
        version=MODEL_VERSION,
        input_size=MAX_SIDE,
        metrics=load_metrics(),
        classes=list(Style),
        styles=styles,
        can_mix=engine.can_mix,
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses=ERRORS,
    tags=["inference"],
)
async def predict(
    file: UploadFile = File(..., description="Photo à transformer"),
    style: Style = Form(Style.hayao, description="Style d'anime cible"),
    mix: float | None = MIX_FORM,
    intensity: float = INTENSITY_FORM,
) -> PredictionResponse:
    """Reçoit une image, applique le style et retourne le résultat en JSON."""
    _, output, latency_ms = await run_inference(file, style, mix, intensity)
    applied_mix = round(mix * 10) / 10 if engine.applies_mix(style, mix) else None
    return PredictionResponse(
        style=style,
        engine=engine.engine_for(style),
        width=output.width,
        height=output.height,
        mix=applied_mix,
        intensity=intensity,
        latency_ms=round(latency_ms, 2),
        image_base64=base64.b64encode(png_bytes(output)).decode("ascii"),
    )


@app.post(
    "/predict/visualize",
    responses={
        200: {"content": {"image/png": {}}, "description": "Planche avant / après"},
        **ERRORS,
    },
    response_class=Response,
    tags=["inference"],
)
async def predict_visualize(
    file: UploadFile = File(..., description="Photo à transformer"),
    style: Style = Form(Style.hayao, description="Style d'anime cible"),
    mix: float | None = MIX_FORM,
    intensity: float = INTENSITY_FORM,
) -> Response:
    """Retourne une image PNG : l'original à gauche, la version anime à droite."""
    image, output, latency_ms = await run_inference(file, style, mix, intensity)
    return Response(
        content=png_bytes(side_by_side(image, output)),
        media_type="image/png",
        headers={"X-Inference-Latency-Ms": f"{latency_ms:.2f}"},
    )
