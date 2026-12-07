"""
Montée en dimension — phase 5.

DEUX RÉGIMES, ET POURQUOI ILS SONT LE VRAI TEST DE LA MÉTHODE.

1. CINQ PARAMÈTRES (S₀, K, T, r, σ). Le réseau apprend la surface de prix
   complète. La formule fermée reste disponible comme vérité terrain, donc on
   peut encore tout vérifier.

2. PANIER DE CINQ SOUS-JACENTS CORRÉLÉS. Payoff = max(Σ wᵢ·Sᵢ(T) − K, 0). Il
   n'existe PAS de formule fermée : la vérité terrain devient un Monte Carlo de
   référence à très grand nombre de trajectoires. C'est le régime où
   Crank-Nicolson ne tourne plus — le coût d'une grille en O(N^d) est
   rédhibitoire dès 4 ou 5 dimensions — et où une régression polynomiale
   exigerait de deviner quels termes croisés ajouter.

L'ARGUMENT THÉORIQUE QUE CETTE PHASE TESTE. En dimension d, un échantillon
classique porte UN scalaire ; un échantillon différentiel porte 1 + d nombres.
Le rapport d'information croît donc avec la dimension, et c'est de là que doit
venir le facteur annoncé par Huge & Savine — facteur qu'on n'a PAS retrouvé en
1D (rapport de précision mesuré : 2.18). Si l'argument est juste, l'écart entre
twin network et réseau classique doit se creuser de 1 à 5 puis à 5 actifs.
"""

from __future__ import annotations

import numpy as np
import torch

from .simulateur import _tenseur, deriver_pathwise, payoff_call_actualise

# Ordre canonique des entrées du modèle à cinq paramètres. Il est fixé ici une
# fois pour toutes : toute permutation entre l'entraînement et l'évaluation
# donnerait des résultats faux mais plausibles.
PARAMETRES = ("S", "K", "T", "r", "sigma")


# =============================================================================
# Régime 1 — cinq paramètres, formule fermée disponible
# =============================================================================


def echantillonner_parametres(S0, K, T, r, sigma, Z) -> dict[str, torch.Tensor]:
    """Échantillons différentiels dérivés par rapport aux CINQ paramètres.

    Le code est le même qu'en 1D : on marque les entrées `requires_grad`, on
    compose le payoff, on appelle `autograd`. Passer de une à cinq dérivées ne
    demande aucune formule supplémentaire — c'est exactement ce qui distingue
    cette approche d'un calcul de Grecques codé à la main.

    Formes : chaque argument (n, 1). Retour "X" et "dYdX" en (n, 5).
    """
    entrees = [t.detach().clone().requires_grad_(True) for t in (S0, K, T, r, sigma)]
    S0_v, K_v, T_v, r_v, sigma_v = entrees

    S_T = S0_v * torch.exp(
        (r_v - 0.5 * sigma_v**2) * T_v + sigma_v * torch.sqrt(T_v) * Z
    )
    Y = payoff_call_actualise(S_T, K_v, r_v, T_v)
    gradients = deriver_pathwise(Y, tuple(entrees))

    return {
        "X": torch.cat([t.detach() for t in entrees], dim=1),
        "Y": Y.detach(),
        "dYdX": torch.cat(gradients, dim=1),
        "S_T": S_T.detach(),
    }


def tirer_parametres(
    n: int, cfg: dict, generateur=None, dispositif=None, dtype=torch.float32
) -> list[torch.Tensor]:
    """Tire `n` jeux (S, K, T, r, σ) du domaine commun aux trois parties.

    POINT D'ENTRÉE UNIQUE du domaine. Les données d'entraînement, les points de
    test et le fichier exporté au groupe passent tous par ici : trois tirages
    écrits séparément finiraient par diverger, et l'écart passerait pour un
    effet de méthode.

    LE STRIKE EST TIRÉ EN MONEYNESS, `K = m·S`. Le tirer indépendamment de `S`
    engendre des options absurdes — un spot de 150 contre un strike de 50 vaut
    son intrinsèque et a un delta de 1 — qui n'apprennent rien et pèsent lourd
    dans une RMSE exprimée en euros. Le domaine est celui du protocole commun
    (`../donnees_communes/PROTOCOLE_DONNEES.md`).

    Retour : cinq tenseurs (n, 1) dans l'ordre canonique `PARAMETRES`.
    """
    dispositif = dispositif or torch.device("cpu")
    bornes = cfg["dimension"]["parametres"]

    def uniforme(cle):
        bas, haut = bornes[cle]
        u = torch.rand(n, 1, generator=generateur, device=dispositif, dtype=dtype)
        return bas + u * (haut - bas)

    S = uniforme("S")
    K = uniforme("moneyness") * S
    return [S, K, uniforme("T"), uniforme("r"), uniforme("sigma")]


def generer_donnees_parametres(
    n: int, cfg: dict, generateur=None, dispositif=None, dtype=torch.float32
) -> dict[str, torch.Tensor]:
    """Échantillons différentiels sur le domaine commun à cinq paramètres."""
    dispositif = dispositif or torch.device("cpu")
    # Les paramètres d'abord, la normale ensuite : même ordre de consommation du
    # flux aléatoire que `generer_donnees_panier`, pour que les deux régimes se
    # lisent pareil.
    colonnes = tirer_parametres(n, cfg, generateur, dispositif, dtype)
    Z = torch.randn(n, 1, generator=generateur, device=dispositif, dtype=dtype)
    return echantillonner_parametres(*colonnes, Z)


# =============================================================================
# Régime 2 — panier de sous-jacents corrélés, sans formule fermée
# =============================================================================


def matrice_cholesky(n_actifs: int, correlation: float, dispositif, dtype):
    """Facteur de Cholesky d'une corrélation uniforme ρ entre tous les actifs.

    Retour : (n_actifs, n_actifs), triangulaire inférieure L telle que L·Lᵀ = C.
    """
    C = torch.full((n_actifs, n_actifs), float(correlation), device=dispositif, dtype=dtype)
    C.fill_diagonal_(1.0)
    return torch.linalg.cholesky(C)


def echantillonner_panier(
    S0: torch.Tensor, K, T, r, sigma: torch.Tensor, L: torch.Tensor, Z: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Échantillons différentiels d'un call sur panier corrélé.

        A(T) = Σ wᵢ · Sᵢ(T),   payoff = e^(−rT) · max(A(T) − K, 0)

    Le gradient rendu par autodiff a une composante par sous-jacent : chaque
    trajectoire porte donc 1 + d nombres au lieu de 1.

    Paramètres
    ----------
    S0 : (n, d) spots initiaux
    sigma : (d,) volatilités
    L : (d, d) facteur de Cholesky de la corrélation
    Z : (n, d) normales indépendantes ; L·Z les corrèle

    Retour : "X" (n, d), "Y" (n, 1), "dYdX" (n, d), "A_T" (n, 1)
    """
    S0 = S0.detach().clone().requires_grad_(True)
    d = S0.shape[1]

    # Z_correle[i, j] = Σ_k L[j, k] · Z[i, k]
    Z_correle = Z @ L.T
    T = _tenseur(T, S0)
    r = _tenseur(r, S0)
    S_T = S0 * torch.exp(
        (r - 0.5 * sigma**2) * T + sigma * torch.sqrt(T) * Z_correle
    )
    A_T = S_T.mean(dim=1, keepdim=True)  # panier équipondéré
    Y = payoff_call_actualise(A_T, K, r, T)
    (dYdS0,) = deriver_pathwise(Y, S0)

    return {
        "X": S0.detach(),
        "Y": Y.detach(),
        "dYdX": dYdS0,
        "A_T": A_T.detach(),
        "S_T": S_T.detach(),
    }


def delta_panier_formule(S0, S_T, A_T, K, r, T, n_actifs: int) -> torch.Tensor:
    """Expression analytique du delta pathwise du panier — RÉSERVÉE AUX TESTS.

        ∂Y/∂Sᵢ(0) = e^(−rT) · 1_{A(T)>K} · wᵢ · Sᵢ(T) / Sᵢ(0)

    avec wᵢ = 1/d pour un panier équipondéré. Le pipeline ne l'appelle jamais.
    """
    K = _tenseur(K, S_T)
    r = _tenseur(r, S_T)
    T = _tenseur(T, S_T)
    dans_la_monnaie = (A_T > K).to(S_T.dtype)
    return torch.exp(-r * T) * dans_la_monnaie * (S_T / S0) / n_actifs


def generer_donnees_panier(
    n: int, cfg: dict, generateur=None, dispositif=None, dtype=torch.float32
) -> dict[str, torch.Tensor]:
    """Jeu d'entraînement du panier : spots uniformes, une trajectoire chacun."""
    dispositif = dispositif or torch.device("cpu")
    par = cfg["dimension"]["panier"]
    ref = cfg["reference"]
    d = int(par["n_actifs"])

    bas, haut = par["S_min"], par["S_max"]
    u = torch.rand(n, d, generator=generateur, device=dispositif, dtype=dtype)
    S0 = bas + u * (haut - bas)
    Z = torch.randn(n, d, generator=generateur, device=dispositif, dtype=dtype)

    sigma = torch.full((d,), float(par["sigma"]), device=dispositif, dtype=dtype)
    L = matrice_cholesky(d, float(par["correlation"]), dispositif, dtype)
    return echantillonner_panier(S0, par["K"], ref["T"], ref["r"], sigma, L, Z)


def reference_monte_carlo_panier(
    S0_test: torch.Tensor, cfg: dict, n_trajectoires: int, generateur=None,
    dispositif=None, taille_bloc: int = 200_000,
) -> dict[str, np.ndarray]:
    """Vérité terrain du panier par Monte Carlo à grand nombre de trajectoires.

    Il n'existe pas de formule fermée pour un call sur panier arithmétique :
    c'est précisément le régime qui justifie la méthode. La référence est donc
    elle-même un Monte Carlo, dont on rapporte l'erreur-type pour qu'on puisse
    juger si l'erreur des modèles est mesurable ou noyée dedans.

    Paramètres
    ----------
    S0_test : (m, d) points où évaluer la référence
    n_trajectoires : trajectoires PAR point de test

    Retour
    ------
    "prix" (m,), "delta" (m, d), "erreur_type_prix" (m,)
    """
    dispositif = dispositif or torch.device("cpu")
    par = cfg["dimension"]["panier"]
    ref = cfg["reference"]
    d = int(par["n_actifs"])
    dtype = S0_test.dtype

    sigma = torch.full((d,), float(par["sigma"]), device=dispositif, dtype=dtype)
    L = matrice_cholesky(d, float(par["correlation"]), dispositif, dtype)

    prix, deltas, erreurs = [], [], []
    for i in range(S0_test.shape[0]):
        somme_y, somme_y2, somme_d, total = 0.0, 0.0, None, 0
        for debut in range(0, n_trajectoires, taille_bloc):
            m = min(taille_bloc, n_trajectoires - debut)
            S0 = S0_test[i : i + 1].expand(m, d).contiguous()
            Z = torch.randn(m, d, generator=generateur, device=dispositif, dtype=dtype)
            ech = echantillonner_panier(S0, par["K"], ref["T"], ref["r"], sigma, L, Z)
            y = ech["Y"].squeeze(1)
            somme_y += float(y.sum())
            somme_y2 += float((y**2).sum())
            bloc_d = ech["dYdX"].sum(dim=0)
            somme_d = bloc_d if somme_d is None else somme_d + bloc_d
            total += m
        moyenne = somme_y / total
        variance = max(somme_y2 / total - moyenne**2, 0.0)
        prix.append(moyenne)
        erreurs.append(np.sqrt(variance / total))
        deltas.append((somme_d / total).cpu().numpy())

    return {
        "prix": np.array(prix),
        "delta": np.stack(deltas),
        "erreur_type_prix": np.array(erreurs),
    }
