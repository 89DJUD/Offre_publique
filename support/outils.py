from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import psycopg
import yaml
from pgvector.psycopg import register_vector

RACINE = Path(__file__).resolve().parent.parent


@lru_cache
def charger_config(chemin: str | Path | None = None) -> dict[str, Any]:
    """Lit config.yaml une seule fois et renvoie son contenu."""
    chemin = Path(chemin) if chemin else RACINE / "config.yaml"
    with open(chemin, encoding="utf-8") as f:
        return yaml.safe_load(f)


def variable(nom: str, defaut: str | None = None) -> str:
    """Lit une variable d'environnement. Les secrets ne sont jamais écrits dans le code."""
    valeur = os.environ.get(nom, defaut)
    if valeur is None:
        raise RuntimeError(f"Variable d'environnement manquante : {nom} (relancer docker compose up --build --wait)")
    return valeur

def connexion(url: str | None = None) -> psycopg.Connection:
    """Ajoute le type vector lors de la première connexion."""
    conn = psycopg.connect(url or variable("DATABASE_URL"), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn
