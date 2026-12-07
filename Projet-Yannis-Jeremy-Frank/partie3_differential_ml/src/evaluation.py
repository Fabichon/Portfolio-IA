"""
Métriques d'erreur et grille d'évaluation.

C'est le SEUL endroit du projet où la formule fermée de Black-Scholes est
confrontée aux sorties d'un modèle. Elle n'intervient jamais en amont : ni dans
les labels, ni dans la normalisation, ni dans la décision d'arrêt anticipé. Si
elle fuitait dans l'une de ces étapes, les courbes seraient spectaculaires et
sans valeur.
"""

from __future__ import annotations

import numpy as np

from . import analytique
from .entrainement import predire, predire_gamma


def rmse(prediction: np.ndarray, reference: np.ndarray) -> float:
    """Racine de l'erreur quadratique moyenne.

    Attention à l'unité : appliquée au prix, elle s'exprime en EUROS, pas en
    pourcentage. Appliquée au delta, elle est sans dimension.
    """
    prediction, reference = np.asarray(prediction), np.asarray(reference)
    return float(np.sqrt(np.mean((prediction - reference) ** 2)))


def grille_test(cfg: dict) -> np.ndarray:
    """Grille régulière de spots où l'erreur est mesurée. Forme (m,).

    Elle est strictement incluse dans le domaine d'entraînement
    [S_min, S_max] : on mesure de l'interpolation, pas de l'extrapolation
    involontaire. Le comportement hors domaine est un sujet à part, traité
    dans la synthèse commune.
    """
    ev = cfg["evaluation"]
    return np.linspace(
        ev["S_test_min"], ev["S_test_max"], int(ev["n_points_test"])
    )


def verite_terrain(cfg: dict, S: np.ndarray) -> dict[str, np.ndarray]:
    """Prix, delta et gamma exacts sur la grille. Formes (m,) chacune."""
    ref = cfg["reference"]
    args = (S, ref["K"], ref["T"], ref["r"], ref["sigma"])
    return {
        "prix": analytique.prix_call(*args),
        "delta": analytique.delta_call(*args),
        "gamma": analytique.gamma_call(*args),
    }


def erreurs_modele(modele, normaliseur, cfg: dict, S=None, exact=None) -> dict:
    """RMSE du prix et du delta d'un modèle entraîné, sur la grille de test.

    MÉTRIQUES DE PERFORMANCE : `rmse_prix`, `rmse_delta`, et les deux mesures de
    gamma ci-dessous. Ce sont elles, et elles seules, qui vont dans les tableaux
    et les courbes de résultats.

    GAMMA — critère d'utilisabilité, pas commentaire de figure. Un gamma négatif
    sur un call est une impossibilité financière : le prix d'un call est convexe
    en S. Un modèle qui en produit est rejeté par un desk quelle que soit sa
    RMSE, parce qu'il prescrit de vendre du sous-jacent quand le marché monte.
    D'où `fraction_gamma_negatif` et `gamma_min`, rapportées au même titre que
    les RMSE.

    DIAGNOSTIC, NON COMPARABLE AUX MÉTRIQUES DE PERFORMANCE : `biais_prix` et
    `rmse_prix_forme`. La décomposition

        prix_prédit − prix_exact = biais + résidu,   biais = moyenne de l'écart

    retire un décalage estimé SUR LA GRILLE DE TEST, donc à partir de la vérité
    terrain. `rmse_prix_forme` est de ce fait une RMSE corrigée par un oracle :
    elle éclaire le mécanisme (le terme différentiel contraint la pente, pas la
    constante d'intégration) mais elle ne mesure pas une performance atteignable
    et ne doit jamais être mise en regard de `rmse_prix`.

    Retour
    ------
    dict : "rmse_prix" (€), "rmse_delta" (—), "fraction_gamma_negatif" (—),
           "gamma_min" (—), "rmse_gamma" (—)          [performance]
           "biais_prix" (€, signé), "rmse_prix_forme" (€)   [diagnostic]
           "prix", "delta", "gamma" prédits, formes (m,).
    """
    S = grille_test(cfg) if S is None else S
    exact = verite_terrain(cfg, S) if exact is None else exact
    prix, delta = predire(modele, normaliseur, S)

    # Le gamma n'est défini ici que pour une entrée scalaire : au-delà,
    # `grad_outputs=ones` sommerait les lignes de la hessienne au lieu d'en
    # extraire la diagonale (cf. `predire_gamma`). Le modèle à deux entrées de
    # la phase 4 est évalué sur son delta, pas sur son gamma.
    unidimensionnel = normaliseur.x_ect.numel() == 1
    gamma = predire_gamma(modele, normaliseur, S) if unidimensionnel else None

    ecart = prix - exact["prix"]
    biais = float(np.mean(ecart))
    return {
        # --- performance ---
        "rmse_prix": rmse(prix, exact["prix"]),
        "rmse_delta": rmse(delta, exact["delta"]),
        "rmse_gamma": rmse(gamma, exact["gamma"]) if unidimensionnel else float("nan"),
        "fraction_gamma_negatif": float(np.mean(gamma < 0.0))
        if unidimensionnel
        else float("nan"),
        "gamma_min": float(np.min(gamma)) if unidimensionnel else float("nan"),
        # --- diagnostic (utilise la vérité terrain pour retirer le biais) ---
        "biais_prix": biais,
        "rmse_prix_forme": float(np.sqrt(np.mean((ecart - biais) ** 2))),
        # --- courbes brutes ---
        "prix": prix,
        "delta": delta,
        "gamma": gamma,
    }
