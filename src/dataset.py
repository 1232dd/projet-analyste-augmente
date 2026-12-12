"""Chargement partagé du dataset configuré par le projet."""

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")


def charger_dataset() -> pd.DataFrame:
    """Charge le CSV configuré et normalise les espaces des noms de colonnes."""
    chemin = Path(os.getenv("DATASET_PATH", "data/dataset.csv"))
    if not chemin.is_absolute():
        chemin = RACINE / chemin
    if not chemin.is_file():
        raise FileNotFoundError(f"Dataset introuvable : {chemin}")

    df = pd.read_csv(chemin)
    if df.empty:
        raise ValueError(f"Le dataset est vide : {chemin}")

    colonnes = [" ".join(str(colonne).split()) for colonne in df.columns]
    if len(set(colonnes)) != len(colonnes):
        raise ValueError("Le dataset contient des noms de colonnes identiques après nettoyage des espaces.")
    df.columns = colonnes
    return df
