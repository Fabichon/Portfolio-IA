"""Fixtures partagées et mise du projet sur le chemin d'import."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import appareil, charger_config, generateur  # noqa: E402
from src.simulateur import generer_donnees_spot_fixe  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> dict:
    """Configuration du projet, chargée une fois pour toute la session."""
    return charger_config()


@pytest.fixture(scope="session")
def dispositif(cfg) -> torch.device:
    return appareil(cfg)


@pytest.fixture(scope="session")
def echantillon_convergence(cfg, dispositif):
    """Un unique tirage de 2 000 000 de trajectoires au spot de référence.

    Partagé par les portes 2, 3 et 4 : elles doivent porter sur LES MÊMES
    tirages aléatoires, en particulier la porte 4 qui compare l'autodiff à la
    formule analytique trajectoire par trajectoire.

    Calculé en float64 : on compare des moyennes à 1e-4 près sur deux millions
    de termes, la simple précision n'est pas suffisante pour que la tolérance
    mesure la convergence Monte Carlo plutôt que l'erreur d'arrondi.
    """
    n = int(cfg["validation"]["n_trajectoires_convergence"])
    gen = generateur(cfg["graine"], dispositif)
    return generer_donnees_spot_fixe(
        n,
        cfg["reference"]["S0"],
        cfg,
        generateur=gen,
        dispositif=dispositif,
        dtype=torch.float64,
    )
