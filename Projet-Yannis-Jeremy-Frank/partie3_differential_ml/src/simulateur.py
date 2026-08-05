"""
Simulateur Monte Carlo différentiable et dérivées pathwise.

DEUX IDÉES À RETENIR, ce sont elles qui font toute la partie 3.

1. UN SEUL TIRAGE PAR ÉCHANTILLON.
   Le label `Y` d'un point `S0` est le payoff actualisé d'une unique
   trajectoire. C'est un estimateur NON BIAISÉ mais TRÈS BRUITÉ de
   E[payoff | S0], c'est-à-dire du prix. On ne moyenne surtout pas plusieurs
   trajectoires : le réseau, en minimisant une erreur quadratique, calcule
   lui-même l'espérance conditionnelle. Le bruit est absorbé par la régression,
   et pour un budget de calcul donné on couvre beaucoup plus de valeurs de S0.

2. LA DÉRIVÉE PATHWISE N'EST PAS CODÉE À LA MAIN.
   Le payoff d'une trajectoire est une fonction dérivable de S0 (presque
   partout), obtenue par composition d'opérations élémentaires. `autograd`
   dérive cette composition et rend
       ∂Y/∂S0 = e^(−rT) · 1_{S_T > K} · S_T / S0
   sans qu'on ait écrit cette formule nulle part — elle ne sert que de
   référence de test (`delta_pathwise_formule`). C'est ce qui rend la méthode
   générique : le jour où le payoff devient une option asiatique, une barrière
   ou un panier, le code de génération des labels ne change pas d'une ligne.
"""

from __future__ import annotations

import torch


def _tenseur(valeur, reference: torch.Tensor) -> torch.Tensor:
    """Convertit un scalaire en tenseur aligné sur `reference` (dtype, device)."""
    if isinstance(valeur, torch.Tensor):
        return valeur
    return torch.as_tensor(valeur, dtype=reference.dtype, device=reference.device)


def simuler_sous_jacent(S0, T, r, sigma, Z) -> torch.Tensor:
    """Valeur terminale du sous-jacent sous la probabilité risque-neutre.

    S_T = S0 · exp((r − σ²/2)·T + σ·√T·Z),  Z ~ N(0, 1)

    Formes
    ------
    S0, T, r, sigma, Z : tenseurs diffusables, typiquement (n, 1).
    Retour : (n, 1).

    Note : un seul pas de diffusion suffit — la loi de S_T est exacte, il n'y a
    aucun biais de discrétisation à craindre ici.
    """
    T = _tenseur(T, Z)
    r = _tenseur(r, Z)
    sigma = _tenseur(sigma, Z)
    derive = (r - 0.5 * sigma**2) * T
    diffusion = sigma * torch.sqrt(T) * Z
    return S0 * torch.exp(derive + diffusion)


def payoff_call_actualise(S_T, K, r, T) -> torch.Tensor:
    """Payoff actualisé d'un call européen : e^(−rT) · max(S_T − K, 0).

    Formes : (n, 1) -> (n, 1).
    """
    K = _tenseur(K, S_T)
    r = _tenseur(r, S_T)
    T = _tenseur(T, S_T)
    return torch.exp(-r * T) * torch.clamp(S_T - K, min=0.0)


def deriver_pathwise(sortie: torch.Tensor, entrees) -> tuple[torch.Tensor, ...]:
    """Dérive une sortie scalaire par échantillon par rapport à ses entrées.

    `grad_outputs=ones` somme les dérivées sur le batch ; comme le payoff de
    l'échantillon i ne dépend que des entrées de l'échantillon i, le résultat
    est bien la dérivée individuelle de chaque trajectoire (et non une somme
    croisée).

    Ici `create_graph` reste à False : on veut la valeur numérique de la
    dérivée, pas un graphe pour rétropropager à travers elle. C'est l'inverse
    du forward du twin network (cf. `reseau.py`).
    """
    if isinstance(entrees, torch.Tensor):
        entrees = (entrees,)
    return torch.autograd.grad(
        sortie, tuple(entrees), grad_outputs=torch.ones_like(sortie)
    )


def echantillonner(
    S0: torch.Tensor, K, T, r, sigma, Z: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Produit un jeu d'échantillons différentiels à partir de spots donnés.

    Paramètres
    ----------
    S0 : (n, 1) spots initiaux. Le tenseur est détaché puis marqué
         `requires_grad` : c'est la feuille par rapport à laquelle on dérive.
    Z  : (n, 1) tirages normaux centrés réduits — un par échantillon.

    Retour (toutes les valeurs sont détachées du graphe)
    ------
    dict avec :
      "S0"    (n, 1) spots
      "Y"     (n, 1) payoffs actualisés, labels de prix bruités
      "dYdS0" (n, 1) deltas pathwise, labels différentiels bruités
      "S_T"   (n, 1) valeurs terminales, utiles aux tests
    """
    S0 = S0.detach().clone().requires_grad_(True)
    S_T = simuler_sous_jacent(S0, T, r, sigma, Z)
    Y = payoff_call_actualise(S_T, K, r, T)
    (dYdS0,) = deriver_pathwise(Y, S0)
    # "X" et "dYdX" sont les noms génériques (d entrées) ; "S0" et "dYdS0" sont
    # conservés parce qu'ils disent explicitement de quoi il s'agit en 1D.
    return {
        "X": S0.detach(),
        "dYdX": dYdS0.detach(),
        "S0": S0.detach(),
        "Y": Y.detach(),
        "dYdS0": dYdS0.detach(),
        "S_T": S_T.detach(),
    }


def generer_donnees(
    n: int,
    cfg: dict,
    generateur: torch.Generator | None = None,
    dispositif: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Jeu d'entraînement : spots uniformes sur [S_min, S_max], un tirage chacun.

    Les paramètres K, T, r, sigma sont ceux du cas de référence : en phase 1
    le seul degré de liberté est le spot, conformément au prototype.

    Retour : cf. `echantillonner`. Formes (n, 1).
    """
    dispositif = dispositif or torch.device("cpu")
    ech = cfg["echantillonnage"]
    ref = cfg["reference"]

    unif = torch.rand(n, 1, generator=generateur, device=dispositif, dtype=dtype)
    S0 = ech["S_min"] + unif * (ech["S_max"] - ech["S_min"])
    Z = torch.randn(n, 1, generator=generateur, device=dispositif, dtype=dtype)

    return echantillonner(S0, ref["K"], ref["T"], ref["r"], ref["sigma"], Z)


def generer_donnees_spot_fixe(
    n: int,
    S0_valeur: float,
    cfg: dict,
    generateur: torch.Generator | None = None,
    dispositif: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Même chose, mais tous les échantillons partent du même spot.

    Sert aux portes de validation 2, 3 et 4 : on veut estimer le prix et le
    delta en un point précis (S0 = 100) et les comparer à la formule fermée.
    """
    dispositif = dispositif or torch.device("cpu")
    ref = cfg["reference"]
    S0 = torch.full((n, 1), float(S0_valeur), device=dispositif, dtype=dtype)
    Z = torch.randn(n, 1, generator=generateur, device=dispositif, dtype=dtype)
    return echantillonner(S0, ref["K"], ref["T"], ref["r"], ref["sigma"], Z)


def separer_entrainement_validation(
    donnees: dict[str, torch.Tensor],
    fraction_validation: float,
    generateur: torch.Generator | None = None,
) -> tuple[dict, dict]:
    """Coupe un jeu d'échantillons en entraînement / validation.

    Le jeu de validation est étiqueté par Monte Carlo, exactement comme le jeu
    d'entraînement : il est TOUT AUSSI BRUITÉ. C'est voulu — la formule fermée
    ne doit intervenir qu'au moment de mesurer l'erreur finale, jamais dans une
    décision prise pendant l'entraînement (arrêt anticipé compris), sous peine
    de fuite de données.

    Le budget de trajectoires `n` recouvre les deux jeux : la validation coûte
    des trajectoires elle aussi, et les compter gratuitement fausserait la
    courbe d'efficacité de données.

    Retour : (entrainement, validation), deux dicts de même structure que
    l'entrée, aux formes (n_train, ·) et (n_val, ·).
    """
    # "X" existe dans tous les régimes ; "S0" n'existe qu'en une dimension.
    reference = donnees["X"] if "X" in donnees else donnees["S0"]
    n = reference.shape[0]
    n_validation = max(1, int(round(fraction_validation * n)))
    if n_validation >= n:
        raise ValueError(f"Budget trop faible pour une validation : n = {n}")

    permutation = torch.randperm(n, generator=generateur, device=reference.device)
    idx_validation, idx_entrainement = permutation[:n_validation], permutation[n_validation:]
    decouper = lambda idx: {cle: val[idx] for cle, val in donnees.items()}  # noqa: E731
    return decouper(idx_entrainement), decouper(idx_validation)


def echantillonner_avec_maturite(
    S0: torch.Tensor, tau: torch.Tensor, K, r, sigma, Z: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Échantillons différentiels à DEUX entrées : le spot et la maturité résiduelle.

    C'est l'extension qu'exige la phase 4. Une couverture en delta sur [0, T]
    réclame Δ(S_t, T−t) à chaque date de rebalancement : un réseau fonction du
    seul spot, à maturité figée, ne peut pas la fournir.

    Rien ne change dans la méthode. Le payoff reste une composition
    d'opérations dérivables, et `autograd` rend cette fois DEUX dérivées
    pathwise pour le prix d'une seule trajectoire :

        ∂Y/∂S0  = e^(−rτ) · 1_{S_τ>K} · S_τ / S0
        ∂Y/∂τ   (dérivée par rapport à la maturité résiduelle)

    On ne code aucune des deux : c'est tout l'intérêt. En dimension 5, ou sur un
    panier, la génération des labels resterait ce même appel.

    Paramètres
    ----------
    S0, tau, Z : (n, 1) chacun — un tirage par échantillon.

    Retour (valeurs détachées)
    ------
    "X"     (n, 2) entrées [S0, tau]
    "Y"     (n, 1) payoffs actualisés
    "dYdX"  (n, 2) gradient pathwise [∂Y/∂S0, ∂Y/∂τ]
    "S0", "tau", "S_T" (n, 1)
    """
    S0 = S0.detach().clone().requires_grad_(True)
    tau = tau.detach().clone().requires_grad_(True)

    S_T = simuler_sous_jacent(S0, tau, r, sigma, Z)
    Y = payoff_call_actualise(S_T, K, r, tau)
    dS0, dtau = deriver_pathwise(Y, (S0, tau))

    return {
        "X": torch.cat([S0.detach(), tau.detach()], dim=1),
        "S0": S0.detach(),
        "tau": tau.detach(),
        "Y": Y.detach(),
        "dYdX": torch.cat([dS0, dtau], dim=1),
        "S_T": S_T.detach(),
    }


def generer_donnees_maturite(
    n: int,
    cfg: dict,
    generateur: torch.Generator | None = None,
    dispositif: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Jeu d'entraînement à deux entrées : S0 ~ U[S_min, S_max], τ ~ U[τ_min, T].

    τ_min est strictement positif et vaut par défaut un jour de bourse. Deux
    raisons, à énoncer comme limites :
      - la diffusion fait intervenir √τ, dont la dérivée explose en τ = 0 ;
      - à l'approche de l'échéance, le delta tend vers une fonction en escalier
        que le réseau, lisse par construction, ne peut que lisser.
    Le dernier rebalancement d'une couverture à `n` pas se fait à τ = T/n : il
    faut donc τ_min ≤ T/n pour ne pas extrapoler.
    """
    dispositif = dispositif or torch.device("cpu")
    ech = cfg["echantillonnage"]
    ref = cfg["reference"]

    tirage = lambda: torch.rand(  # noqa: E731
        n, 1, generator=generateur, device=dispositif, dtype=dtype
    )
    S0 = ech["S_min"] + tirage() * (ech["S_max"] - ech["S_min"])
    tau = ech["tau_min"] + tirage() * (ref["T"] - ech["tau_min"])
    Z = torch.randn(n, 1, generator=generateur, device=dispositif, dtype=dtype)

    return echantillonner_avec_maturite(S0, tau, ref["K"], ref["r"], ref["sigma"], Z)


def preparer_jeu_maturite(
    n: int,
    indice_graine: int,
    cfg: dict,
    dispositif: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict, dict]:
    """Équivalent de `preparer_jeu` pour le modèle à deux entrées."""
    gen = _generateur_jeu(indice_graine, n, dispositif)
    donnees = generer_donnees_maturite(
        n, cfg, generateur=gen, dispositif=dispositif, dtype=dtype
    )
    fraction = float(cfg["entrainement"]["fraction_validation"])
    return separer_entrainement_validation(donnees, fraction, gen)


def preparer_jeu(
    n: int,
    indice_graine: int,
    cfg: dict,
    dispositif: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[dict, dict]:
    """Construit LE jeu (entraînement, validation) d'un point d'expérience.

    Point d'entrée unique : les scripts d'expérience ET le script d'export
    passent par ici, de sorte que le fichier livré aux collègues contienne
    exactement les tirages sur lesquels les modèles ont été entraînés. Deux
    chemins de génération séparés dériveraient tôt ou tard l'un de l'autre.

    Paramètres
    ----------
    n : budget TOTAL de trajectoires (entraînement + validation)
    indice_graine : 0, 1, ... — indice de répétition, pilote le flux aléatoire

    Retour : (train, validation), cf. `separer_entrainement_validation`.
    """
    gen = _generateur_jeu(indice_graine, n, dispositif)
    donnees = generer_donnees(n, cfg, generateur=gen, dispositif=dispositif, dtype=dtype)
    fraction = float(cfg["entrainement"]["fraction_validation"])
    return separer_entrainement_validation(donnees, fraction, gen)


def _generateur_jeu(indice_graine: int, n: int, dispositif) -> torch.Generator:
    """Flux aléatoire d'un point d'expérience, fonction de (répétition, budget)."""
    from .config import generateur as _gen

    return _gen(1000 * (indice_graine + 1) + n, dispositif or torch.device("cpu"))


def delta_pathwise_formule(S0, S_T, K, r, T) -> torch.Tensor:
    """Expression analytique du delta pathwise — RÉSERVÉE AUX TESTS.

        ∂Y/∂S0 = e^(−rT) · 1_{S_T > K} · S_T / S0

    Le pipeline d'entraînement ne l'appelle jamais : c'est précisément le fait
    de ne pas en avoir besoin qui fait l'intérêt de l'autodiff. Elle existe ici
    pour la porte de validation n°4, qui vérifie trajectoire par trajectoire
    que `autograd` retrouve bien cette formule.
    """
    K = _tenseur(K, S_T)
    r = _tenseur(r, S_T)
    T = _tenseur(T, S_T)
    dans_la_monnaie = (S_T > K).to(S_T.dtype)
    return torch.exp(-r * T) * dans_la_monnaie * S_T / S0
