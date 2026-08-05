"""
Boucle d'entraînement, loss composite et arrêt anticipé.

    L = MSE(Ṽ − Ṽ_cible) + λ · MSE(∇Ṽ − ∇Ṽ_cible)

sur les variables NORMALISÉES (le tilde), sans quoi λ ne pilote rien.

BASELINE HONNÊTE. Le réseau classique et le twin network sortent de cette même
fonction : même classe de modèle, mêmes hyperparamètres, même ordre de batches,
MÊMES POIDS INITIAUX, même protocole d'arrêt. Seule la valeur de
`lambda_differentiel` change — λ = 0 donne exactement la baseline. C'est un
piège classique : instancier deux fois le modèle à la suite suffit à leur donner
des initialisations différentes, donc à mélanger l'effet de la méthode avec du
bruit d'initialisation.

BUDGET DE CALCUL. Il n'est pas fixé a priori : un nombre d'époques figé
confondrait efficacité de données et budget de calcul. Le budget est décidé par
un arrêt anticipé sur un jeu de validation tenu à part, lui aussi étiqueté par
Monte Carlo (jamais par la formule fermée — elle n'entre nulle part dans la
boucle d'entraînement). Le nombre de pas de gradient réellement consommés est
retourné dans l'historique, pour qu'on puisse répondre à l'objection « le twin
ne gagne-t-il pas simplement parce qu'il s'entraîne plus longtemps ? ».
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from .config import fixer_graine, generateur
from .normalisation import Normaliseur
from .reseau import construire


def _maj_moyenne_mobile(modele_moyen, modele, decroissance: float) -> None:
    """Moyenne mobile exponentielle des poids (Polyak-Ruppert).

    POURQUOI C'EST NÉCESSAIRE ICI, et pas seulement confortable.

    Le terme différentiel de la loss contraint la PENTE ∂V/∂S. La constante
    d'intégration, elle, n'est vue que par le terme de valeur, dont les labels
    sont des payoffs d'une seule trajectoire : son rapport signal/bruit est
    catastrophique. Résultat mesuré sans moyennage : la forme de la courbe est
    apprise (RMSE delta ≈ 0.013) mais son NIVEAU exécute une marche aléatoire
    de ±2 € d'une époque à l'autre, et la RMSE prix n'est presque que ce
    décalage vertical.

    Cette marche est NON BIAISÉE — le payoff est un estimateur sans biais du
    prix — donc la moyenner l'estime. C'est exactement ce que fait la moyenne
    mobile, sans utiliser la moindre information de la formule fermée.
    """
    with torch.no_grad():
        for p_moyen, p in zip(modele_moyen.parameters(), modele.parameters()):
            p_moyen.mul_(decroissance).add_(p, alpha=1.0 - decroissance)


def _perte_composite(y_pred, d_pred, y_cible, d_cible, lam: float, mse):
    """Loss composite, avec ses deux composantes séparées pour le journal.

    Retour : (perte totale, perte de valeur, perte de gradient), tenseurs 0-d.
    """
    perte_valeur = mse(y_pred, y_cible)
    perte_gradient = mse(d_pred, d_cible)
    totale = perte_valeur + lam * perte_gradient if lam > 0 else perte_valeur
    return totale, perte_valeur, perte_gradient


def entrainer(
    X: torch.Tensor,
    Y: torch.Tensor,
    dYdX: torch.Tensor,
    cfg: dict,
    lambda_differentiel: float | None = None,
    graine: int | None = None,
    validation: dict | None = None,
    arret_anticipe: bool = True,
    rappel=None,
    dispositif: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
):
    """Entraîne un réseau sur des labels (valeur, gradient) bruités.

    Paramètres
    ----------
    X    : (n, d) spots (variables brutes)
    Y    : (n, 1) payoffs actualisés d'une trajectoire — labels de prix bruités
    dYdX : (n, d) deltas pathwise — labels différentiels bruités
    cfg  : configuration complète
    lambda_differentiel : poids du terme de gradient. None -> valeur du YAML.
                          0.0 -> réseau classique (baseline).
    graine : graine du run. Fixe à la fois l'initialisation des poids et
             l'ordre des batches, pour que deux valeurs de λ soient comparées
             toutes choses égales par ailleurs.
    validation : dict {"S0": (m, d), "Y": (m, 1), "dYdS0": (m, d)} de labels
                 Monte Carlo tenus à part. Requis si `arret_anticipe`.
    arret_anticipe : si False, entraîne jusqu'au plafond `pas_max` — sert au
                     run de contrôle qui vérifie que la baseline ne perd pas
                     seulement parce qu'elle s'est arrêtée trop tôt.
    rappel : callable(pas, modele, normaliseur) appelée à chaque évaluation.
             Réservée au diagnostic hors ligne (tracer l'erreur vraie au fil de
             l'entraînement) ; elle n'influence jamais l'optimisation.

    Retour
    ------
    modele       : ReseauJumeau entraîné, restauré à ses meilleurs poids
    normaliseur  : Normaliseur ajusté sur (X, Y) d'entraînement uniquement
    historique   : dict décrit dans le corps de la fonction
    """
    par = cfg["entrainement"]
    lam = (
        par["lambda_differentiel"]
        if lambda_differentiel is None
        else float(lambda_differentiel)
    )
    graine = int(cfg["graine"] if graine is None else graine)
    dispositif = dispositif or X.device

    X = X.to(device=dispositif, dtype=dtype)
    Y = Y.to(device=dispositif, dtype=dtype)
    dYdX = dYdX.to(device=dispositif, dtype=dtype)

    # Normalisation AVANT la loss (cf. normalisation.py). Les statistiques sont
    # estimées sur le seul jeu d'entraînement, puis appliquées telles quelles à
    # la validation : sinon celle-ci fuiterait dans le prétraitement.
    normaliseur = Normaliseur(X, Y)
    Xn, Yn, Dn = normaliseur.normaliser(X, Y, dYdX)

    Xv = Yv = Dv = None
    if validation is not None:
        # Les jeux portent des noms génériques ("X", "dYdX") comme des noms
        # explicites en 1D ("S0", "dYdS0") : on accepte les deux.
        v_x = validation["X"] if "X" in validation else validation["S0"]
        v_d = validation["dYdX"] if "dYdX" in validation else validation["dYdS0"]
        Xv, Yv, Dv = normaliseur.normaliser(
            v_x.to(device=dispositif, dtype=dtype),
            validation["Y"].to(device=dispositif, dtype=dtype),
            v_d.to(device=dispositif, dtype=dtype),
        )
    if arret_anticipe and Xv is None:
        raise ValueError("L'arrêt anticipé exige un jeu de validation.")

    # Graine fixée juste avant la construction : baseline et twin partent des
    # mêmes poids initiaux.
    fixer_graine(graine)
    modele = construire(cfg, n_entrees=X.shape[1], dispositif=dispositif, dtype=dtype)

    optimiseur = torch.optim.Adam(modele.parameters(), lr=float(par["learning_rate"]))
    # Le budget se compte en PAS DE GRADIENT, pas en époques : à budget d'époques
    # fixé, un jeu de 64 trajectoires ne recevrait que 1 pas par époque contre 52
    # pour un jeu de 16384, soit un budget de calcul 50 fois moindre. On
    # mélangerait alors l'effet de la taille du jeu et celui du temps
    # d'entraînement — précisément le confondant qu'on cherche à écarter.
    pas_max = int(par["pas_max"])
    nom_scheduler = str(par.get("scheduler", "")).lower()

    if nom_scheduler == "cosine":
        planificateur = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiseur, T_max=pas_max
        )
    else:
        # Par défaut : pas de recuit. La stabilisation de l'itéré est obtenue
        # par le moyennage des poids, qui ne demande pas de connaître d'avance
        # la durée du run — ce que l'arrêt anticipé interdit par construction.
        planificateur = None
    mse = nn.MSELoss()

    n = Xn.shape[0]
    taille_batch = min(int(par["taille_batch"]), n)
    # Flux aléatoire dédié à l'ordre des batches : identique d'un λ à l'autre.
    gen_batch = generateur(graine, dispositif)

    lam_validation = float(par["lambda_validation"])
    pas_entre_evaluations = int(par["pas_entre_evaluations"])
    patience_evaluations = int(par["patience_evaluations"])
    min_delta = float(par["min_delta_relatif"])

    # Modèle moyenné : c'est LUI qu'on surveille et c'est LUI qu'on retourne.
    decroissance = float(par["decroissance_moyenne_mobile"])
    modele_moyen = copy.deepcopy(modele)
    for p in modele_moyen.parameters():
        p.requires_grad_(False)

    meilleure_perte = float("inf")
    meilleur_pas = -1
    meilleurs_poids = copy.deepcopy(modele_moyen.state_dict())
    evaluations_sans_amelioration = 0
    journal: list[dict] = []
    pas = 0
    arret_demande = False

    while pas < pas_max and not arret_demande:
        permutation = torch.randperm(n, generator=gen_batch, device=dispositif)
        for debut in range(0, n, taille_batch):
            indices = permutation[debut : debut + taille_batch]
            # Le forward renvoie toujours (V, ∇V), y compris pour la baseline :
            # le coût par pas reste ainsi comparable entre les deux modèles.
            y_pred, d_pred = modele(Xn[indices])
            perte, _, _ = _perte_composite(
                y_pred, d_pred, Yn[indices], Dn[indices], lam, mse
            )
            optimiseur.zero_grad(set_to_none=True)
            perte.backward()
            optimiseur.step()
            if planificateur is not None:
                planificateur.step()
            pas += 1

            # Le premier pas amorce la moyenne mobile : la démarrer sur les
            # poids d'initialisation la biaiserait durablement.
            if pas == 1:
                modele_moyen.load_state_dict(modele.state_dict())
            else:
                _maj_moyenne_mobile(modele_moyen, modele, decroissance)

            # --- Surveillance sur le jeu de validation bruité ---------------
            if pas % pas_entre_evaluations == 0 or pas >= pas_max:
                if rappel is not None:
                    rappel(pas, modele_moyen, normaliseur)
                if Xv is not None:
                    y_val, d_val = modele_moyen(Xv)
                    # Critère de sélection IDENTIQUE pour les deux modèles :
                    # `lambda_validation`, et non le λ d'entraînement. Voir la
                    # justification dans config.yaml.
                    perte_val, val_valeur, val_gradient = _perte_composite(
                        y_val.detach(), d_val.detach(), Yv, Dv, lam_validation, mse
                    )
                    perte_val = float(perte_val)
                    journal.append(
                        {
                            "pas": pas,
                            "perte_validation": perte_val,
                            "perte_validation_valeur": float(val_valeur),
                            "perte_validation_gradient": float(val_gradient),
                            "lr": optimiseur.param_groups[0]["lr"],
                        }
                    )
                    if perte_val < meilleure_perte * (1.0 - min_delta):
                        meilleure_perte = perte_val
                        meilleur_pas = pas
                        meilleurs_poids = copy.deepcopy(modele_moyen.state_dict())
                        evaluations_sans_amelioration = 0
                    else:
                        evaluations_sans_amelioration += 1
                        if (
                            arret_anticipe
                            and evaluations_sans_amelioration >= patience_evaluations
                        ):
                            arret_demande = True

            if pas >= pas_max or arret_demande:
                break

    # On retourne le modèle MOYENNÉ, restauré à son meilleur point de contrôle.
    modele_retourne = modele_moyen
    if meilleur_pas >= 0:
        modele_retourne.load_state_dict(meilleurs_poids)

    historique = {
        "journal": journal,
        "lambda": lam,
        "meilleure_perte_validation": meilleure_perte,
        # Pas de gradient consommés au total, et pas jusqu'aux poids retenus :
        # c'est le second chiffre qui répond à l'objection du budget de calcul.
        "pas_effectues": pas,
        "pas_jusqu_au_meilleur": max(meilleur_pas, 0),
        "n_entrainement": n,
        "n_validation": 0 if Xv is None else Xv.shape[0],
        "arret_anticipe_declenche": bool(arret_anticipe and pas < pas_max),
    }
    return modele_retourne, normaliseur, historique


def predire(modele, normaliseur: Normaliseur, S) -> tuple[np.ndarray, np.ndarray]:
    """Prédit prix et delta EN UNITÉS D'ORIGINE sur une grille de spots.

    Paramètres
    ----------
    S : (m,) ou (m, d) grille de spots, numpy ou torch.

    Retour
    ------
    prix  : (m,) prix prédits, en euros
    delta : (m,) si d = 1, sinon (m, d) — sans dimension

    Le delta n'est pas obtenu par différences finies : c'est le gradient exact
    du réseau, produit par le même forward que pendant l'entraînement.
    """
    parametre = next(modele.parameters())
    X = torch.as_tensor(np.asarray(S), dtype=parametre.dtype, device=parametre.device)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    Xn, _, _ = normaliseur.normaliser(X)
    y_n, d_n = modele(Xn)
    prix, delta = normaliseur.denormaliser(y_n.detach(), d_n.detach())

    prix = prix.cpu().numpy().ravel()
    delta = delta.cpu().numpy()
    return prix, delta.ravel() if delta.shape[1] == 1 else delta


def predire_gamma(modele, normaliseur: Normaliseur, S) -> np.ndarray:
    """Gamma prédit, ∂²V/∂S², par DOUBLE dérivation automatique. Forme (m,).

    On dérive deux fois de suite le réseau par rapport à son entrée : le premier
    `autograd.grad` doit donc porter `create_graph=True`, faute de quoi il n'y
    aurait plus de graphe à dériver une seconde fois. C'est le même mécanisme que
    dans le forward du twin network, poussé d'un cran.

    Dénormalisation : avec x̃ = (x−μ_x)/σ_x et ỹ = (y−μ_y)/σ_y,

        ∂²ỹ/∂x̃² = (σ_x²/σ_y) · ∂²y/∂x²    donc    ∂²y/∂x² = ∂²ỹ/∂x̃² · σ_y/σ_x²

    Restriction : implémenté pour une entrée scalaire (d = 1). En dimension
    supérieure, `grad_outputs=ones` sommerait les lignes de la hessienne au lieu
    d'en extraire la diagonale.
    """
    parametre = next(modele.parameters())
    X = torch.as_tensor(np.asarray(S), dtype=parametre.dtype, device=parametre.device)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[1] != 1:
        raise NotImplementedError("predire_gamma n'est défini que pour d = 1.")

    Xn, _, _ = normaliseur.normaliser(X)
    with torch.enable_grad():
        xn = Xn.clone().requires_grad_(True)
        y = modele.net(xn)
        (derivee_premiere,) = torch.autograd.grad(
            y, xn, grad_outputs=torch.ones_like(y), create_graph=True
        )
        (derivee_seconde,) = torch.autograd.grad(
            derivee_premiere, xn, grad_outputs=torch.ones_like(derivee_premiere)
        )

    gamma = derivee_seconde.detach() * normaliseur.y_ect / normaliseur.x_ect**2
    return gamma.cpu().numpy().ravel()
