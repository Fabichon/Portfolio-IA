"""
Chargement de la configuration et contrôle de la reproductibilité.

Ce module n'a aucun contenu métier. Il existe pour qu'il n'y ait qu'UN SEUL
endroit dans le projet où l'on lit `config.yaml` et où l'on fixe les graines
aléatoires : c'est la première source de non-reproductibilité quand on laisse
chaque script le refaire à sa manière.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

# Racine du projet : partie3_differential_ml/
RACINE = Path(__file__).resolve().parent.parent


def charger_config(chemin: str | Path | None = None) -> dict:
    """Charge le fichier de configuration YAML.

    Paramètres
    ----------
    chemin : chemin du fichier ; par défaut `<RACINE>/config.yaml`.

    Retour
    ------
    dict : la configuration complète, telle qu'écrite dans le YAML.
    """
    chemin = Path(chemin) if chemin is not None else RACINE / "config.yaml"
    with open(chemin, "r", encoding="utf-8") as flux:
        return yaml.safe_load(flux)


def fixer_graine(graine: int) -> None:
    """Fixe la graine de `random`, `numpy` et `torch` (CPU et CUDA).

    À appeler au début de chaque script d'expérience, et à nouveau juste avant
    de construire un modèle lorsqu'on veut que deux modèles comparés partent
    exactement des mêmes poids initiaux (cf. `entrainement.entrainer`).
    """
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(graine)


def appareil(cfg: dict) -> torch.device:
    """Retourne l'appareil de calcul demandé par la configuration.

    "auto" -> CUDA si disponible, sinon CPU. MPS est volontairement écarté :
    il ne supporte pas la float64 exigée par la porte de validation n°5.
    """
    demande = str(cfg.get("appareil", "auto")).lower()
    if demande == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(demande)


def generateur(graine: int, dispositif: torch.device) -> torch.Generator:
    """Crée un générateur aléatoire torch dédié aux tirages de données.

    Séparer le flux aléatoire des données de celui de l'initialisation des
    poids permet de rejouer exactement le même dataset tout en changeant
    l'initialisation du réseau (et réciproquement).
    """
    gen = torch.Generator(device=dispositif)
    gen.manual_seed(int(graine))
    return gen


def dossier_resultats(cfg: dict) -> Path:
    """Retourne (en le créant au besoin) le dossier de sortie des résultats."""
    dossier = RACINE / cfg["sorties"]["dossier"]
    dossier.mkdir(parents=True, exist_ok=True)
    return dossier
