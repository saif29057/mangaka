"""Lecture de params.yaml : les hyperparamètres servent de valeurs par défaut à argparse."""

from __future__ import annotations

from pathlib import Path

import yaml

PARAMS_FILE = Path(__file__).resolve().parents[2] / "params.yaml"


def load_params(section: str, path: Path = PARAMS_FILE) -> dict:
    """Retourne la section demandée de params.yaml ({} si le fichier ou la section manque).

    Les clés portent le nom des arguments argparse (ex. lr_g pour --lr-g) : il suffit
    ensuite d'appeler parser.set_defaults(**load_params("train")).
    """
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return dict(data.get(section) or {})
