"""
Couverture en delta discrète et PnL résiduel — le test métier.

C'est le seul test qu'un desk reconnaîtrait. Un modèle peut afficher une
excellente RMSE sur le prix et produire une couverture inutilisable.

LE PROTOCOLE, ET LES DEUX CONTRAINTES QUI LE RENDENT INTERPRÉTABLE.

1. VARIABLES ALÉATOIRES COMMUNES. Les trois stratégies comparées — delta
   analytique, delta du réseau classique, delta du twin network — sont
   appliquées aux MÊMES trajectoires. Chaque écart de PnL est alors imputable à
   la seule règle de couverture, et non à un tirage plus ou moins favorable.
   Mieux : les trois fréquences de rebalancement sont extraites d'une même
   trajectoire fine, de pas ppcm(12, 52, 252) = 3276, de sorte que passer de 12
   à 252 rebalancements ne change QUE la fréquence.

2. MÊME PRIX DE VENTE. Le call est vendu au prix analytique Black-Scholes dans
   les trois cas. Si chaque stratégie vendait à son propre prix, le PnL
   mélangerait erreur de pricing et erreur de couverture, et la comparaison ne
   voudrait plus rien dire.

COMPTABILITÉ. À t = 0 on vend le call (encaisse V0), on achète Δ0 actions. Entre
deux dates la trésorerie capitalise au taux sans risque, et à chaque
rebalancement on ajuste la position en actions. À l'échéance on liquide et on
paie le payoff :

    PnL = trésorerie_T + Δ_dernier · S_T − max(S_T − K, 0)

Une couverture parfaite en temps continu donnerait PnL = 0 pour toute
trajectoire. En temps discret il subsiste une erreur, d'écart-type décroissant
en 1/√(nombre de pas) : c'est l'erreur de couverture discrète, et c'est la
référence à laquelle comparer les modèles.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def pas_grille_fine(pas_rebalancement) -> int:
    """Plus petit commun multiple des fréquences — le pas de la trajectoire fine.

    Pour {12, 52, 252} il vaut 3276. Simuler une seule fois sur cette grille et
    en extraire des sous-échantillons garantit que les trois fréquences voient
    la même réalisation du sous-jacent.
    """
    fin = 1
    for pas in pas_rebalancement:
        fin = fin * int(pas) // math.gcd(fin, int(pas))
    return fin


def simuler_chemins(
    n_trajectoires: int,
    pas_rebalancement,
    cfg: dict,
    generateur: torch.Generator | None = None,
    dispositif: torch.device | None = None,
) -> dict[int, np.ndarray]:
    """Trajectoires du sous-jacent, sous-échantillonnées à chaque fréquence.

    La diffusion est simulée sur la grille fine (ppcm) puis découpée. Le calcul
    se fait par blocs de trajectoires pour ne pas conserver en mémoire la
    matrice complète des incréments.

    Retour
    ------
    dict {n_pas: (n_trajectoires, n_pas + 1)} — les chemins du spot, colonne 0
    au temps 0 et dernière colonne à l'échéance.
    """
    dispositif = dispositif or torch.device("cpu")
    ref = cfg["reference"]
    S0, T, r, sigma = ref["S0"], ref["T"], ref["r"], ref["sigma"]

    n_fin = pas_grille_fine(pas_rebalancement)
    dt = T / n_fin
    derive = (r - 0.5 * sigma**2) * dt
    volatilite = sigma * math.sqrt(dt)

    taille_bloc = int(cfg["exp3_pnl_couverture"]["taille_bloc_simulation"])
    chemins = {int(p): [] for p in pas_rebalancement}

    for debut in range(0, n_trajectoires, taille_bloc):
        m = min(taille_bloc, n_trajectoires - debut)
        Z = torch.randn(m, n_fin, generator=generateur, device=dispositif)
        log_chemin = torch.cumsum(derive + volatilite * Z, dim=1)
        # Colonne 0 = instant initial, d'où la concaténation d'un zéro.
        log_chemin = torch.cat(
            [torch.zeros(m, 1, device=dispositif, dtype=log_chemin.dtype), log_chemin],
            dim=1,
        )
        chemin_fin = (S0 * torch.exp(log_chemin)).cpu().numpy()

        for pas in pas_rebalancement:
            saut = n_fin // int(pas)
            chemins[int(pas)].append(chemin_fin[:, :: saut])

    return {pas: np.concatenate(blocs, axis=0) for pas, blocs in chemins.items()}


def pnl_couverture(
    chemin: np.ndarray, fournisseur_delta, cfg: dict, prix_vente: float
) -> np.ndarray:
    """PnL résiduel d'une couverture en delta discrète. Forme (n_trajectoires,).

    Paramètres
    ----------
    chemin : (M, n_pas + 1) trajectoires du spot
    fournisseur_delta : callable(S, tau) -> (M,) — S et tau sont des tableaux
        (M,) ; `tau` est la maturité RÉSIDUELLE à la date considérée. C'est le
        seul point par lequel les trois stratégies diffèrent.
    prix_vente : prix auquel le call est vendu, IDENTIQUE pour les trois
        stratégies (prix analytique Black-Scholes).
    """
    ref = cfg["reference"]
    K, T, r = ref["K"], ref["T"], ref["r"]
    n_pas = chemin.shape[1] - 1
    dt = T / n_pas
    capitalisation = math.exp(r * dt)

    # t = 0 : on encaisse la prime et on constitue la couverture initiale.
    delta_courant = fournisseur_delta(chemin[:, 0], np.full(chemin.shape[0], T))
    tresorerie = prix_vente - delta_courant * chemin[:, 0]

    for i in range(1, n_pas):
        tresorerie *= capitalisation
        tau = T - i * dt
        delta_nouveau = fournisseur_delta(chemin[:, i], np.full(chemin.shape[0], tau))
        # Acheter (Δ_nouveau − Δ_courant) actions coûte cette quantité fois le spot.
        tresorerie -= (delta_nouveau - delta_courant) * chemin[:, i]
        delta_courant = delta_nouveau

    tresorerie *= capitalisation  # dernier intervalle, jusqu'à l'échéance
    S_T = chemin[:, -1]
    return tresorerie + delta_courant * S_T - np.maximum(S_T - K, 0.0)


def statistiques_pnl(pnl: np.ndarray, niveau_var: float) -> dict[str, float]:
    """Moyenne, écart-type et VaR du PnL résiduel.

    La VaR est exprimée en PERTE POSITIVE : c'est l'opposé du quantile bas du
    PnL. Une VaR 99 % de 3 € signifie « dans 1 % des cas on perd au moins 3 € ».
    """
    quantile = float(np.percentile(pnl, (1.0 - niveau_var) * 100.0))
    return {
        "moyenne": float(np.mean(pnl)),
        "ecart_type": float(np.std(pnl, ddof=1)),
        "var": -quantile,
        "quantile_bas": quantile,
        "pire": float(np.min(pnl)),
    }


def fournisseur_analytique(cfg: dict):
    """Stratégie de référence : le delta Black-Scholes exact."""
    from . import analytique

    ref = cfg["reference"]

    def delta(S, tau):
        return analytique.delta_call(S, ref["K"], tau, ref["r"], ref["sigma"])

    return delta


def fournisseur_reseau(modele, normaliseur):
    """Stratégie pilotée par un réseau à deux entrées (S, τ).

    Le delta est la PREMIÈRE composante du gradient du réseau — la dérivée par
    rapport au spot. La seconde composante est la dérivée en maturité, dont on
    ne se sert pas ici.
    """
    from .entrainement import predire

    def delta(S, tau):
        X = np.column_stack([np.asarray(S), np.asarray(tau)])
        _, gradient = predire(modele, normaliseur, X)
        return gradient[:, 0]

    return delta
