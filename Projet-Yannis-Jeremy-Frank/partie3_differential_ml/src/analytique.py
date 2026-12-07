"""
Formules fermées de Black-Scholes pour un call européen.

RÔLE DANS LE PROJET : vérité terrain, uniquement. Ces formules servent à
valider le simulateur et à mesurer l'erreur des réseaux. Elles ne fournissent
JAMAIS de label d'entraînement — le réseau n'apprend que sur des trajectoires
Monte Carlo bruitées. C'est ce qui rend la démarche transposable à un produit
pour lequel aucune formule fermée n'existe.

Toutes les fonctions acceptent des scalaires ou des tableaux numpy diffusables
entre eux et retournent un tableau de la forme diffusée.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    """Calcule les deux quantités intermédiaires standard de Black-Scholes.

    Retour
    ------
    (d1, d2) : deux tableaux de la forme diffusée à partir de (S, K, T, r, sigma).
    """
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    vol_totale = sigma * np.sqrt(T)  # écart-type du log-rendement sur [0, T]
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vol_totale
    d2 = d1 - vol_totale
    return d1, d2


def prix_call(S, K, T, r, sigma):
    """Prix d'un call européen.

    V = S · N(d1) − K · e^(−rT) · N(d2)

    Formes : entrées diffusables -> sortie de la forme diffusée.
    Cas de référence (100, 100, 1, 0.05, 0.20) -> 10.4506 €.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def delta_call(S, K, T, r, sigma):
    """Delta : ∂V/∂S = N(d1).

    C'est la quantité de sous-jacent à détenir pour couvrir une unité d'option.
    Cas de référence -> 0.63683.
    """
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.cdf(d1)


def vega_call(S, K, T, r, sigma):
    """Vega : ∂V/∂σ = S · φ(d1) · √T, PAR UNITÉ DE VOLATILITÉ.

    Attention à la convention : les desks citent souvent le vega « par point de
    vol », c'est-à-dire divisé par 100. Ici on reste sur la dérivée mathématique.
    Cas de référence -> 37.5240 (soit 37.52 arrondi).
    """
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def derivee_maturite_call(S, K, T, r, sigma):
    """∂V/∂T — dérivée par rapport à la MATURITÉ RÉSIDUELLE.

        ∂V/∂T = S · φ(d1) · σ / (2√T) + r · K · e^(−rT) · N(d2)

    Attention à la convention de signe : le « thêta » d'un desk est l'inverse,
    −∂V/∂T, car il mesure l'érosion du prix quand le TEMPS PASSE, alors qu'ici
    T est le temps qu'il RESTE. Pour un call, ∂V/∂T > 0.

    Cas de référence (100, 100, 1, 0.05, 0.20) -> 6.4138.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    return S * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T)) + r * K * np.exp(
        -r * T
    ) * norm.cdf(d2)


def derivee_strike_call(S, K, T, r, sigma):
    """∂V/∂K = −e^(−rT) · N(d2). Négative : un strike plus haut vaut moins cher."""
    _, d2 = _d1_d2(S, K, T, r, sigma)
    K, T, r = map(np.asarray, (K, T, r))
    return -np.exp(-r * T) * norm.cdf(d2)


def rho_call(S, K, T, r, sigma):
    """ρ = ∂V/∂r = K · T · e^(−rT) · N(d2)."""
    _, d2 = _d1_d2(S, K, T, r, sigma)
    K, T, r = map(np.asarray, (K, T, r))
    return K * T * np.exp(-r * T) * norm.cdf(d2)


def toutes_derivees(S, K, T, r, sigma) -> dict:
    """Les cinq dérivées premières, dans l'ordre des entrées (S, K, T, r, σ).

    Sert de vérité terrain au modèle à cinq paramètres de la phase 5.
    """
    args = (S, K, T, r, sigma)
    return {
        "S": delta_call(*args),
        "K": derivee_strike_call(*args),
        "T": derivee_maturite_call(*args),
        "r": rho_call(*args),
        "sigma": vega_call(*args),
    }


def gamma_call(S, K, T, r, sigma):
    """Gamma : ∂²V/∂S² = φ(d1) / (S · σ · √T).

    C'est la courbure du prix — la grandeur que le projet cherche à faire
    percevoir au modèle. Un réseau qui interpole bien le prix mais dont le
    gamma oscille est inutilisable en couverture.
    """
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))
