"""
Portes de validation de la partie 3 — NON NÉGOCIABLES.

Ces cinq tests doivent passer AVANT toute expérience. Si l'un échoue, on
s'arrête et on corrige : une expérience lancée sur un simulateur faux ou sur un
gradient qui ne se rétropropage pas produit des courbes qui ont l'air correctes
et ne veulent rien dire.

Cas de référence : S = K = 100, T = 1, r = 0.05, σ = 0.20.

  porte 1 — les formules fermées redonnent prix / delta / vega tabulés
  porte 2 — le prix Monte Carlo converge vers le prix analytique
  porte 3 — le delta pathwise moyen converge vers le delta analytique
  porte 4 — l'autodiff retrouve la formule pathwise, trajectoire par trajectoire
  porte 5 — le gradient du réseau entraîné coïncide avec un quotient différentiel

Un sixième test, complémentaire, vérifie que le garde-fou sur les activations
non lisses est bien actif.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src import analytique
from src.config import fixer_graine, generateur
from src.entrainement import entrainer, predire, predire_gamma
from src.reseau import ReseauJumeau, construire
from src.dimension import (
    PARAMETRES,
    delta_panier_formule,
    echantillonner_panier,
    echantillonner_parametres,
    generer_donnees_panier,
)
from src.couverture import (
    fournisseur_analytique,
    pnl_couverture,
    simuler_chemins,
    statistiques_pnl,
)
from src.simulateur import (
    delta_pathwise_formule,
    echantillonner_avec_maturite,
    generer_donnees,
    generer_donnees_spot_fixe,
    separer_entrainement_validation,
)


# =============================================================================
# Porte 1 — formules fermées
# =============================================================================


def test_porte1_formules_analytiques(cfg):
    """Les formules fermées reproduisent les valeurs de référence."""
    ref = cfg["reference"]
    tol = float(cfg["validation"]["tol_analytique"])
    args = (ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"])

    prix = float(analytique.prix_call(*args))
    delta = float(analytique.delta_call(*args))
    vega = float(analytique.vega_call(*args))

    assert abs(prix - ref["prix_exact"]) < tol, f"prix = {prix:.6f}"
    assert abs(delta - ref["delta_exact"]) < tol, f"delta = {delta:.6f}"
    # La table de l'énoncé donne le vega arrondi à 37.52 ; la configuration
    # retient sa valeur exacte 37.5240, ce qui permet la même tolérance de 1e-4
    # sur les trois grandeurs.
    assert abs(vega - ref["vega_exact"]) < tol, f"vega = {vega:.6f}"

    print(
        f"\n[porte 1] prix = {prix:.6f} €  delta = {delta:.6f}  vega = {vega:.6f}"
    )

    # Cohérence interne : le gamma doit être positif (le prix est convexe).
    assert float(analytique.gamma_call(*args)) > 0


# =============================================================================
# Porte 2 — convergence du prix Monte Carlo
# =============================================================================


def test_porte2_convergence_prix_monte_carlo(cfg, echantillon_convergence):
    """Le payoff actualisé moyen converge vers le prix Black-Scholes.

    Critère : écart inférieur à 2 erreurs-types, où l'erreur-type est
    l'écart-type empirique des payoffs divisé par √n.
    """
    ref = cfg["reference"]
    seuil = float(cfg["validation"]["seuil_erreurs_types"])

    Y = echantillon_convergence["Y"]
    n = Y.numel()
    moyenne = float(Y.mean())
    erreur_type = float(Y.std()) / math.sqrt(n)
    exact = float(
        analytique.prix_call(ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"])
    )
    ecart = abs(moyenne - exact)

    print(
        f"\n[porte 2] prix MC = {moyenne:.4f} €  |  BS = {exact:.4f} €  |  "
        f"écart = {ecart:.4f} = {ecart / erreur_type:.2f} erreur(s)-type(s)  "
        f"(ET = {erreur_type:.4f}, n = {n})"
    )
    assert ecart < seuil * erreur_type


# =============================================================================
# Porte 3 — convergence du delta pathwise
# =============================================================================


def test_porte3_convergence_delta_pathwise(cfg, echantillon_convergence):
    """Le delta pathwise moyen converge vers N(d1).

    C'est le résultat qui justifie toute la méthode : la dérivée d'une moyenne
    de payoffs est la moyenne des dérivées pathwise (interversion licite ici,
    le payoff du call étant lipschitzien).
    """
    ref = cfg["reference"]
    seuil = float(cfg["validation"]["seuil_erreurs_types"])

    D = echantillon_convergence["dYdS0"]
    n = D.numel()
    moyenne = float(D.mean())
    erreur_type = float(D.std()) / math.sqrt(n)
    exact = float(
        analytique.delta_call(ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"])
    )
    ecart = abs(moyenne - exact)

    print(
        f"\n[porte 3] delta MC = {moyenne:.5f}  |  BS = {exact:.5f}  |  "
        f"écart = {ecart:.5f} = {ecart / erreur_type:.2f} erreur(s)-type(s)  "
        f"(ET = {erreur_type:.5f}, n = {n})"
    )
    assert ecart < seuil * erreur_type


# =============================================================================
# Porte 4 — l'autodiff retrouve la dérivée pathwise, trajectoire par trajectoire
# =============================================================================


def test_porte4_autodiff_egale_formule_pathwise(cfg, echantillon_convergence):
    """`torch.autograd.grad` = e^(−rT)·1_{S_T>K}·S_T/S0 sur chaque trajectoire.

    Comparaison point à point (pas en moyenne) : c'est ce qui prouve que
    l'autodiff dérive réellement le simulateur, et pas quelque chose qui lui
    ressemble en espérance.
    """
    ref = cfg["reference"]
    tol = float(cfg["validation"]["tol_pathwise"])

    S0 = echantillon_convergence["S0"]
    S_T = echantillon_convergence["S_T"]
    autodiff = echantillon_convergence["dYdS0"]

    # Le payoff n'est pas dérivable en S_T = K ; la probabilité de ce cas est
    # nulle, on vérifie qu'aucune trajectoire ne tombe dessus plutôt que de
    # traiter un cas qui ne se présente pas.
    assert not torch.any(S_T == ref["K"]), "trajectoire exactement au strike"

    formule = delta_pathwise_formule(S0, S_T, ref["K"], ref["r"], ref["T"])
    ecart_max = float((autodiff - formule).abs().max())

    print(f"\n[porte 4] écart max autodiff/formule = {ecart_max:.3e} (n = {S0.numel()})")
    assert ecart_max < tol


def test_porte4bis_autodiff_en_simple_precision(cfg, dispositif):
    """Même vérification dans la précision réellement utilisée à l'entraînement.

    La porte 4 tourne en float64 pour que la tolérance mesure l'autodiff et non
    l'arrondi. Ce test complémentaire confirme que le pipeline de production,
    en float32, tient lui aussi la tolérance de 1e-5.
    """
    ref = cfg["reference"]
    tol = float(cfg["validation"]["tol_pathwise"])
    gen = generateur(cfg["graine"], dispositif)
    ech = generer_donnees_spot_fixe(
        100_000, ref["S0"], cfg, generateur=gen, dispositif=dispositif,
        dtype=torch.float32,
    )
    formule = delta_pathwise_formule(
        ech["S0"], ech["S_T"], ref["K"], ref["r"], ref["T"]
    )
    ecart_max = float((ech["dYdS0"] - formule).abs().max())

    print(f"\n[porte 4 bis] écart max en float32 = {ecart_max:.3e}")
    assert ecart_max < tol


# =============================================================================
# Porte 5 — le gradient du réseau entraîné est bien le vrai gradient
# =============================================================================


def test_porte5_gradient_reseau_vs_differences_finies(cfg, dispositif):
    """Vérifie que `create_graph=True` fait bien ce qu'on croit.

    On entraîne un réseau, puis on compare le gradient qu'il renvoie dans son
    forward à un quotient différentiel centré calculé sur ses PROPRES sorties :

        (f(x + h) − f(x − h)) / (2h)

    Si les deux coïncident, la quantité que la loss différentielle contraint
    est bien la dérivée du réseau — et non un tenseur détaché qui n'aurait
    aucun chemin de rétropropagation vers les poids.

    Tout se passe en float64 : en simple précision, un quotient différentiel
    plafonne autour de 1e-3 d'erreur d'arrondi, la tolérance de 1e-4 serait
    inatteignable pour des raisons numériques et non méthodologiques.
    """
    tol = float(cfg["validation"]["tol_gradient_reseau"])
    h = float(cfg["validation"]["pas_differences_finies"])

    gen = generateur(cfg["graine"], dispositif)
    donnees = generer_donnees(
        512, cfg, generateur=gen, dispositif=dispositif, dtype=torch.float64
    )
    train, val = separer_entrainement_validation(
        donnees, cfg["entrainement"]["fraction_validation"], generateur=gen
    )
    modele, normaliseur, _ = entrainer(
        train["S0"],
        train["Y"],
        train["dYdS0"],
        cfg,
        lambda_differentiel=1.0,
        validation=val,
        dispositif=dispositif,
        dtype=torch.float64,
    )

    # Points d'évaluation en variable normalisée, couvrant le domaine appris.
    x = torch.linspace(-1.5, 1.5, 101, dtype=torch.float64, device=dispositif).reshape(-1, 1)

    _, gradient_autodiff = modele(x)

    with torch.no_grad():
        avant = modele.net(x + h)
        arriere = modele.net(x - h)
    gradient_fini = (avant - arriere) / (2.0 * h)

    ecart_max = float((gradient_autodiff.detach() - gradient_fini).abs().max())
    print(f"\n[porte 5] écart max autodiff/différences finies = {ecart_max:.3e}")
    assert ecart_max < tol


def test_porte5bis_create_graph_est_indispensable(cfg, dispositif):
    """Le complément indispensable de la porte 5.

    Comparer le gradient à un quotient différentiel vérifie que sa VALEUR est
    correcte — or cette valeur est exactement la même avec ou sans
    `create_graph=True`. Ce que ce drapeau change, c'est que ∇V reste RATTACHÉ
    au graphe, donc dérivable par rapport aux poids. Sans lui, la loss
    différentielle n'a aucun chemin de retour et l'on entraîne silencieusement
    un réseau classique.

    On le vérifie des deux côtés :
      - avec create_graph=True  -> la loss sur ∇V produit des gradients de
        poids non nuls ;
      - avec create_graph=False -> ∇V est détaché, et PyTorch refuse même de
        rétropropager.
    """
    fixer_graine(cfg["graine"])
    modele = construire(cfg, dispositif=dispositif, dtype=torch.float64)
    x = torch.linspace(-1.0, 1.0, 32, dtype=torch.float64, device=dispositif).reshape(-1, 1)
    cible = torch.full_like(x, 0.5)

    # --- Cas nominal : le forward du projet, avec create_graph=True ---------
    _, gradient = modele(x)
    assert gradient.requires_grad, "∇V détaché : create_graph a été perdu"
    perte_differentielle = ((gradient - cible) ** 2).mean()
    modele.zero_grad(set_to_none=True)
    perte_differentielle.backward()
    norme = sum(
        float(p.grad.abs().sum()) for p in modele.parameters() if p.grad is not None
    )
    print(f"\n[porte 5 bis] |∂L_diff/∂poids| avec create_graph=True : {norme:.3e}")
    assert norme > 0, "la loss différentielle n'atteint pas les poids"

    # --- Contre-épreuve : le même calcul sans create_graph ------------------
    x2 = x.clone().requires_grad_(True)
    y2 = modele.net(x2)
    (gradient_detache,) = torch.autograd.grad(
        y2, x2, grad_outputs=torch.ones_like(y2), create_graph=False
    )
    assert not gradient_detache.requires_grad
    with pytest.raises(RuntimeError):
        ((gradient_detache - cible) ** 2).mean().backward()


# =============================================================================
# Porte 6 — la double dérivation automatique (gamma)
# =============================================================================


def _prix_call_torch(S, K, T, r, sigma):
    """Prix Black-Scholes écrit en torch, pour être dérivé automatiquement.

    Sert uniquement de fonction test dont on connaît la dérivée seconde exacte.
    `torch.special.ndtr` est la fonction de répartition normale centrée réduite.
    """
    vol = sigma * torch.sqrt(torch.as_tensor(T, dtype=S.dtype))
    d1 = (torch.log(S / K) + (r + 0.5 * sigma**2) * T) / vol
    d2 = d1 - vol
    actualisation = torch.exp(torch.as_tensor(-r * T, dtype=S.dtype))
    return S * torch.special.ndtr(d1) - K * actualisation * torch.special.ndtr(d2)


def test_porte6a_double_autodiff_retrouve_le_gamma(cfg):
    """Dériver DEUX fois le prix BS par autodiff redonne Γ = φ(d₁)/(S·σ·√T).

    Même esprit que la porte 4, un cran plus haut : on vérifie que la mécanique
    de dérivation seconde — celle qui produira le gamma du réseau — est correcte,
    sur une fonction dont la dérivée seconde est connue en formule fermée.
    """
    ref = cfg["reference"]
    S = torch.linspace(60.0, 140.0, 200, dtype=torch.float64).reshape(-1, 1)
    S.requires_grad_(True)

    V = _prix_call_torch(S, ref["K"], ref["T"], ref["r"], ref["sigma"])
    (delta,) = torch.autograd.grad(
        V, S, grad_outputs=torch.ones_like(V), create_graph=True
    )
    (gamma,) = torch.autograd.grad(delta, S, grad_outputs=torch.ones_like(delta))

    gamma_exact = analytique.gamma_call(
        S.detach().numpy().ravel(), ref["K"], ref["T"], ref["r"], ref["sigma"]
    )
    ecart = float(
        np.max(np.abs(gamma.detach().numpy().ravel() - gamma_exact))
    )
    print(f"\n[porte 6a] écart max gamma autodiff/formule = {ecart:.3e}")
    assert ecart < 1e-10


def test_porte6b_gamma_du_reseau_vs_differences_finies(cfg, dispositif):
    """Le gamma du réseau coïncide avec un quotient différentiel sur son delta.

    Valide la chaîne complète : double dérivation ET dénormalisation
    ∂²y/∂x² = ∂²ỹ/∂x̃² · σ_y/σ_x². Une erreur d'échelle ici passerait inaperçue
    dans la porte 6a, qui ne fait intervenir aucun normaliseur.
    """
    tol = float(cfg["validation"]["tol_gradient_reseau"])
    gen = generateur(cfg["graine"], dispositif)
    donnees = generer_donnees(
        512, cfg, generateur=gen, dispositif=dispositif, dtype=torch.float64
    )
    train, val = separer_entrainement_validation(
        donnees, cfg["entrainement"]["fraction_validation"], generateur=gen
    )
    modele, normaliseur, _ = entrainer(
        train["S0"], train["Y"], train["dYdS0"], cfg, lambda_differentiel=1.0,
        validation=val, dispositif=dispositif, dtype=torch.float64,
    )

    S = np.linspace(70.0, 130.0, 61)
    h = 1e-3  # en euros : le pas doit être petit devant l'échelle de S (~100)
    gamma = predire_gamma(modele, normaliseur, S)
    _, delta_avant = predire(modele, normaliseur, S + h)
    _, delta_arriere = predire(modele, normaliseur, S - h)
    gamma_fini = (delta_avant - delta_arriere) / (2.0 * h)

    ecart = float(np.max(np.abs(gamma - gamma_fini)))
    print(f"\n[porte 6b] écart max gamma autodiff/différences finies = {ecart:.3e}")
    assert ecart < tol


# =============================================================================
# Porte 7 — la dérivée pathwise par rapport à la maturité résiduelle
# =============================================================================


def test_porte7_derivee_pathwise_en_maturite(cfg, dispositif):
    """∂Y/∂τ moyen converge vers ∂V/∂T = S·φ(d₁)·σ/(2√T) + r·K·e^(−rT)·N(d₂).

    Le modèle de la phase 4 prend deux entrées ; l'autodiff rend donc deux
    dérivées pathwise par trajectoire. Celle en maturité doit être validée comme
    l'a été celle en spot (portes 3 et 4), sans quoi on entraînerait sur un label
    faux sans s'en apercevoir.
    """
    ref = cfg["reference"]
    seuil = float(cfg["validation"]["seuil_erreurs_types"])
    n = int(cfg["validation"]["n_trajectoires_convergence"])

    gen = generateur(cfg["graine"], dispositif)
    S0 = torch.full((n, 1), float(ref["S0"]), device=dispositif, dtype=torch.float64)
    tau = torch.full((n, 1), float(ref["T"]), device=dispositif, dtype=torch.float64)
    Z = torch.randn(n, 1, generator=gen, device=dispositif, dtype=torch.float64)
    ech = echantillonner_avec_maturite(
        S0, tau, ref["K"], ref["r"], ref["sigma"], Z
    )

    derivee = ech["dYdX"][:, 1]
    moyenne = float(derivee.mean())
    erreur_type = float(derivee.std()) / math.sqrt(n)
    exact = float(
        analytique.derivee_maturite_call(
            ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"]
        )
    )
    ecart = abs(moyenne - exact)

    print(
        f"\n[porte 7] dV/dT pathwise = {moyenne:.4f}  |  BS = {exact:.4f}  |  "
        f"écart = {ecart:.4f} = {ecart / erreur_type:.2f} erreur(s)-type(s)"
    )
    assert ecart < seuil * erreur_type

    # La dérivée en spot doit rester correcte dans ce simulateur à deux entrées.
    delta_moyen = float(ech["dYdX"][:, 0].mean())
    assert abs(delta_moyen - ref["delta_exact"]) < 0.01, f"delta = {delta_moyen}"


# =============================================================================
# Porte 8 — le moteur de couverture lui-même
# =============================================================================


def test_porte8_couverture_analytique_converge(cfg, dispositif):
    """Couvert par le delta EXACT, le PnL résiduel doit tendre vers zéro en 1/√n.

    C'est la porte qui valide le moteur de couverture avant de lui confier des
    deltas de réseau. Deux propriétés théoriques de la couverture discrète :
      - le PnL moyen est nul (la couverture est autofinancée et sans biais) ;
      - son écart-type décroît comme 1/√(nombre de rebalancements).
    Si le moteur avait une erreur de comptabilité — un facteur d'actualisation
    oublié, un décalage d'indice — l'une des deux échouerait.
    """
    ref = cfg["reference"]
    pas = [16, 64, 256]  # rapports de 4, donc écart-type divisé par 2 à chaque fois
    n_trajectoires = 20000

    gen = generateur(cfg["graine"], dispositif)
    chemins = simuler_chemins(n_trajectoires, pas, cfg, gen, dispositif)
    prix_vente = float(
        analytique.prix_call(ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"])
    )
    delta_exact = fournisseur_analytique(cfg)

    ecarts_types = []
    for p in pas:
        pnl = pnl_couverture(chemins[p], delta_exact, cfg, prix_vente)
        stats = statistiques_pnl(pnl, float(cfg["exp3_pnl_couverture"]["niveau_var"]))
        erreur_type = stats["ecart_type"] / math.sqrt(n_trajectoires)
        ecarts_types.append(stats["ecart_type"])
        print(
            f"\n[porte 8] {p:4d} rebalancements : PnL moyen = "
            f"{stats['moyenne']:+.4f} € ({abs(stats['moyenne']) / erreur_type:.2f} "
            f"erreur-type)  écart-type = {stats['ecart_type']:.4f} €"
        )
        # Le PnL moyen doit être nul, à l'erreur Monte Carlo près.
        assert abs(stats["moyenne"]) < 4.0 * erreur_type

    # Quadrupler la fréquence doit diviser l'écart-type par environ deux.
    for avant, apres in zip(ecarts_types, ecarts_types[1:]):
        rapport = avant / apres
        print(f"[porte 8] rapport d'écarts-types = {rapport:.3f} (attendu ≈ 2)")
        assert 1.7 < rapport < 2.3


# =============================================================================
# Porte 9 — les CINQ dérivées pathwise du modèle multi-paramètres
# =============================================================================


def test_porte9_cinq_derivees_pathwise(cfg, dispositif):
    """Les cinq dérivées pathwise convergent vers les cinq Grecques fermées.

    Passer de une à cinq entrées ne demande aucune formule supplémentaire : le
    même `autograd.grad` rend les cinq. Encore faut-il le vérifier, sinon on
    entraînerait sur quatre labels faux sans que rien ne le signale — l'erreur
    la plus coûteuse possible, parce qu'elle produit des courbes crédibles.
    """
    ref = cfg["reference"]
    seuil = float(cfg["validation"]["seuil_erreurs_types"])
    n = int(cfg["validation"]["n_trajectoires_convergence"])
    gen = generateur(cfg["graine"], dispositif)

    constante = lambda v: torch.full(  # noqa: E731
        (n, 1), float(v), device=dispositif, dtype=torch.float64)
    Z = torch.randn(n, 1, generator=gen, device=dispositif, dtype=torch.float64)
    ech = echantillonner_parametres(
        constante(ref["S0"]), constante(ref["K"]), constante(ref["T"]),
        constante(ref["r"]), constante(ref["sigma"]), Z,
    )

    exactes = analytique.toutes_derivees(
        ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"]
    )
    print()
    for indice, nom in enumerate(PARAMETRES):
        colonne = ech["dYdX"][:, indice]
        moyenne = float(colonne.mean())
        erreur_type = float(colonne.std()) / math.sqrt(n)
        exact = float(exactes[nom])
        ecart = abs(moyenne - exact)
        print(
            f"[porte 9] dV/d{nom:<5} pathwise = {moyenne:+10.5f}  |  BS = "
            f"{exact:+10.5f}  |  {ecart / erreur_type:.2f} erreur(s)-type(s)"
        )
        assert ecart < seuil * erreur_type, f"dérivée en {nom}"


# =============================================================================
# Porte 10 — le panier, validé par dégénérescence
# =============================================================================


def test_porte10_panier_parfaitement_correle_est_un_call(cfg, dispositif):
    """Un panier de 5 actifs identiques et parfaitement corrélés EST un call.

    Il n'existe pas de formule fermée pour un panier arithmétique — c'est tout
    l'intérêt du régime. Mais il existe un cas dégénéré où la réponse est
    connue : avec ρ = 1, des volatilités égales et des spots égaux, les cinq
    sous-jacents ne font qu'un et le panier se réduit exactement à un call
    vanille. Le simulateur doit alors retrouver 10.4506 €.

    C'est aussi un contrôle du delta : chaque ∂Y/∂Sᵢ doit valoir N(d₁)/5, et
    leur somme le delta du call.
    """
    ref = cfg["reference"]
    par = cfg["dimension"]["panier"]
    seuil = float(cfg["validation"]["seuil_erreurs_types"])
    d = int(par["n_actifs"])
    n = 500_000
    gen = generateur(cfg["graine"], dispositif)

    # Cholesky d'une corrélation identiquement égale à 1 : la matrice est
    # singulière, on écrit donc L directement plutôt que de la factoriser.
    L = torch.zeros(d, d, device=dispositif, dtype=torch.float64)
    L[:, 0] = 1.0

    S0 = torch.full((n, d), float(ref["S0"]), device=dispositif, dtype=torch.float64)
    sigma = torch.full((d,), float(ref["sigma"]), device=dispositif, dtype=torch.float64)
    Z = torch.randn(n, d, generator=gen, device=dispositif, dtype=torch.float64)
    ech = echantillonner_panier(S0, ref["K"], ref["T"], ref["r"], sigma, L, Z)

    Y = ech["Y"].squeeze(1)
    moyenne = float(Y.mean())
    erreur_type = float(Y.std()) / math.sqrt(n)
    exact = float(
        analytique.prix_call(ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"])
    )
    print(
        f"\n[porte 10] panier ρ=1 : prix = {moyenne:.4f} €  |  call vanille = "
        f"{exact:.4f} €  |  {abs(moyenne - exact) / erreur_type:.2f} erreur(s)-type(s)"
    )
    assert abs(moyenne - exact) < seuil * erreur_type

    delta_total = float(ech["dYdX"].sum(dim=1).mean())
    delta_exact = float(
        analytique.delta_call(ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"])
    )
    print(f"[porte 10] somme des cinq deltas = {delta_total:.5f}  |  N(d₁) = "
          f"{delta_exact:.5f}")
    assert abs(delta_total - delta_exact) < 0.005


def test_porte10bis_delta_panier_vs_formule(cfg, dispositif):
    """L'autodiff du panier retrouve wᵢ·e^(−rT)·1_{A>K}·Sᵢ(T)/Sᵢ(0), point à point.

    Même exigence que la porte 4, transposée au panier : la comparaison est
    faite trajectoire par trajectoire et actif par actif, pas en moyenne.
    """
    ref = cfg["reference"]
    par = cfg["dimension"]["panier"]
    tol = float(cfg["validation"]["tol_pathwise"])
    d = int(par["n_actifs"])
    gen = generateur(cfg["graine"], dispositif)

    donnees = generer_donnees_panier(
        200_000, cfg, generateur=gen, dispositif=dispositif, dtype=torch.float64
    )
    formule = delta_panier_formule(
        donnees["X"], donnees["S_T"], donnees["A_T"], par["K"], ref["r"], ref["T"], d
    )
    ecart_max = float((donnees["dYdX"] - formule).abs().max())
    print(f"\n[porte 10 bis] écart max autodiff/formule (panier) = {ecart_max:.3e}")
    assert ecart_max < tol


# =============================================================================
# Test complémentaire — le garde-fou sur les activations non lisses
# =============================================================================


def test_activation_relu_refusee(cfg):
    """Une activation non lisse doit être refusée explicitement, pas tolérée.

    Avec un ReLU le réseau est affine par morceaux : delta en escalier, gamma
    nul presque partout. Comme on entraîne sur des dérivées, la méthode perd
    son objet — le code doit le dire plutôt que de produire silencieusement des
    courbes fausses.
    """
    with pytest.raises(ValueError, match="escalier|lisse|refusée|ReLU"):
        ReseauJumeau(activation="relu")


def test_baseline_et_twin_partagent_leur_initialisation(cfg, dispositif):
    """Deux entraînements de λ différents doivent partir des mêmes poids.

    C'est la condition de la « baseline honnête » : si l'initialisation
    différait, une partie de l'écart mesuré en phase 2 ne serait que du bruit
    d'initialisation.
    """
    fixer_graine(cfg["graine"])
    poids_a = construire(cfg, dispositif=dispositif).net[0].weight.detach().clone()
    fixer_graine(cfg["graine"])
    poids_b = construire(cfg, dispositif=dispositif).net[0].weight.detach().clone()
    assert torch.equal(poids_a, poids_b)
