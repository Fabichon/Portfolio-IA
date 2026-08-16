"""
Expérience 4 — montée en dimension. La question laissée ouverte par la phase 2.

En 1D, le rapport de précision mesuré entre twin network et réseau classique est
de 2.18 [1.50 ; 2.52] : un ordre de grandeur en nombre de trajectoires, pas les
100 à 1000 annoncés par Huge & Savine. L'explication proposée était que le gain
croît avec la dimension. Cette expérience la met à l'épreuve.

L'ARGUMENT. En dimension d, un échantillon classique porte UN scalaire ; un
échantillon différentiel en porte 1 + d. Le rapport d'information par
trajectoire croît donc linéairement avec la dimension, et l'écart entre les deux
méthodes devrait se creuser.

DEUX RÉGIMES.

  1. CINQ PARAMÈTRES (S, K, T, r, σ) — la formule fermée reste disponible, donc
     la vérité terrain est exacte.
  2. PANIER DE CINQ SOUS-JACENTS CORRÉLÉS — aucune formule fermée n'existe pour
     un panier arithmétique. La vérité terrain est un Monte Carlo de référence à
     400 000 trajectoires par point de test, dont on rapporte l'erreur-type pour
     vérifier qu'elle ne noie pas l'erreur des modèles. C'est le régime où
     Crank-Nicolson, en O(N^d), ne tourne plus.

Le protocole d'entraînement est INCHANGÉ depuis la phase 2 : même réseau, même
arrêt anticipé, même critère de sélection, mêmes poids initiaux entre les deux
modèles. Seule la dimension des entrées change.

Lancement :  python experiences/exp4_dimension.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src import analytique
from src.config import appareil, charger_config, dossier_resultats, generateur
from src.dimension import (
    PARAMETRES,
    generer_donnees_panier,
    generer_donnees_parametres,
    reference_monte_carlo_panier,
    tirer_parametres,
)
from src.entrainement import entrainer, predire
from src.evaluation import rmse
from src.figures import figure_dimension
from src.simulateur import separer_entrainement_validation

CHAMPS_CSV = [
    "regime", "dimension", "n_budget", "graine", "modele",
    "rmse_prix", "rmse_delta", "rmse_gradient_moyen", "pas_jusqu_au_meilleur",
    "arret_anticipe_declenche",
]


def points_test_parametres(cfg, generateur_, dispositif):
    """Points de test tirés dans le domaine d'entraînement, vérité analytique.

    Le tirage passe par `tirer_parametres`, celui-là même qui produit les données
    d'entraînement : les points de test tombent ainsi par construction dans le
    domaine appris, et l'on ne mesure jamais de l'extrapolation par accident.
    """
    m = int(cfg["dimension"]["n_points_test"])
    colonnes = tirer_parametres(m, cfg, generateur_, dispositif)
    X = torch.cat(colonnes, dim=1).cpu().numpy()

    exact = analytique.toutes_derivees(*[X[:, i] for i in range(5)])
    return X, {
        "prix": analytique.prix_call(*[X[:, i] for i in range(5)]),
        "gradient": np.stack([exact[c] for c in PARAMETRES], axis=1),
    }


def points_test_panier(cfg, generateur_, dispositif, sortie: Path,
                       nom_cache: str = "exp4_reference_panier.csv"):
    """Points de test du panier + vérité terrain Monte Carlo, mise en cache.

    La référence coûte cher ; on l'écrit sur disque pour qu'une ré-analyse ne la
    recalcule pas, et pour qu'elle soit partageable et vérifiable.

    `nom_cache` est paramétrable parce que la référence dépend de la corrélation :
    le balayage en ρ (exp5) a besoin d'un fichier par valeur de ρ, sous peine de
    relire silencieusement la référence d'un autre panier.
    """
    par = cfg["dimension"]["panier"]
    d = int(par["n_actifs"])
    m = int(cfg["dimension"]["n_points_test"])
    n_ref = int(cfg["dimension"]["n_trajectoires_reference"])
    cache = sortie / nom_cache

    if cache.exists():
        brut = np.loadtxt(cache, delimiter=",", skiprows=1)
        X, prix, gradient = brut[:, :d], brut[:, d], brut[:, d + 1 : 2 * d + 1]
        print(f"  référence relue depuis {cache.name}")
        return X, {"prix": prix, "gradient": gradient}

    print(f"  calcul de la référence Monte Carlo : {m} points × {n_ref} trajectoires...")
    u = torch.rand(m, d, generator=generateur_, device=dispositif, dtype=torch.float64)
    S0 = par["S_min"] + u * (par["S_max"] - par["S_min"])
    ref = reference_monte_carlo_panier(
        S0, cfg, n_ref, generateur=generateur_, dispositif=dispositif
    )
    X = S0.cpu().numpy()
    print(f"  erreur-type médiane de la référence : "
          f"{np.median(ref['erreur_type_prix']):.4f} €")

    entete = ([f"S{i}" for i in range(d)] + ["prix"]
              + [f"delta{i}" for i in range(d)] + ["erreur_type_prix"])
    np.savetxt(
        cache,
        np.column_stack([X, ref["prix"], ref["delta"], ref["erreur_type_prix"]]),
        delimiter=",", header=",".join(entete), comments="",
    )
    return X, {"prix": ref["prix"], "gradient": ref["delta"]}


def evaluer(modele, normaliseur, X_test, exact) -> dict:
    """RMSE du prix, du delta (∂V/∂S₀) et du gradient complet."""
    prix, gradient = predire(modele, normaliseur, X_test)
    if gradient.ndim == 1:
        gradient = gradient.reshape(-1, 1)
    return {
        "rmse_prix": rmse(prix, exact["prix"]),
        # Colonne 0 = dérivée par rapport au premier spot : le delta.
        "rmse_delta": rmse(gradient[:, 0], exact["gradient"][:, 0]),
        # Moyenne des RMSE composante par composante. Les composantes n'ont pas
        # la même unité (un vega n'est pas un delta) : c'est un indicateur de
        # suivi, pas une grandeur physique.
        "rmse_gradient_moyen": float(np.mean([
            rmse(gradient[:, j], exact["gradient"][:, j])
            for j in range(gradient.shape[1])
        ])),
    }


def executer_regime(nom, generer, X_test, exact, cfg, dispositif, lignes):
    """Boucle budgets × graines × modèles pour un régime donné."""
    tailles = cfg["dimension"]["tailles"]
    n_graines = int(cfg["dimension"]["n_graines"])
    lam_twin = float(cfg["entrainement"]["lambda_differentiel"])
    fraction = float(cfg["entrainement"]["fraction_validation"])
    dimension = X_test.shape[1]

    for n in tailles:
        resume = {}
        for j in range(n_graines):
            graine = int(cfg["graine"]) + j
            gen = generateur(1000 * (j + 1) + n, dispositif)
            donnees = generer(n, cfg, generateur=gen, dispositif=dispositif)
            train, val = separer_entrainement_validation(donnees, fraction, gen)

            for cle, lam in (("classique", 0.0), ("twin", lam_twin)):
                modele, normaliseur, hist = entrainer(
                    train["X"], train["Y"], train["dYdX"], cfg,
                    lambda_differentiel=lam, graine=graine, validation=val,
                    dispositif=dispositif,
                )
                err = evaluer(modele, normaliseur, X_test, exact)
                resume.setdefault(cle, []).append(err)
                lignes.append({
                    "regime": nom, "dimension": dimension, "n_budget": n,
                    "graine": graine, "modele": cle,
                    "pas_jusqu_au_meilleur": hist["pas_jusqu_au_meilleur"],
                    # Diagnostic indispensable en dimension : si l'arrêt anticipé
                    # ne se déclenche pas, c'est le plafond de pas qui a arrêté
                    # l'entraînement et les deux modèles sont sous-entraînés.
                    "arret_anticipe_declenche": hist["arret_anticipe_declenche"],
                    **err,
                })

        med = lambda c, k: np.median([e[k] for e in resume[c]])  # noqa: E731
        print(
            f"  n = {n:6d} | delta : classique {med('classique','rmse_delta'):.4f} "
            f"vs twin {med('twin','rmse_delta'):.4f} "
            f"(×{med('classique','rmse_delta') / med('twin','rmse_delta'):.2f}) "
            f"| prix : {med('classique','rmse_prix'):7.3f} vs "
            f"{med('twin','rmse_prix'):7.3f} €"
        )


def relire_lignes(chemin_csv: Path, regimes_a_garder: set[str]) -> list[dict]:
    """Relit le CSV et retient les lignes des régimes qu'on NE rejoue PAS.

    Sans cela, relancer un seul régime effacerait l'autre du fichier, et la
    figure comme l'analyse deviendraient muettes sur la moitié de la phase.

    Les types sont restaurés : le CSV rend des chaînes, or `executer_regime`
    produit des entiers, des flottants et des booléens, et le mélange des deux
    casserait les comparaisons `l["n_budget"] == n` de la construction des
    matrices.
    """
    if not chemin_csv.exists() or not regimes_a_garder:
        return []
    entiers = {"dimension", "n_budget", "graine", "pas_jusqu_au_meilleur"}
    flottants = {"rmse_prix", "rmse_delta", "rmse_gradient_moyen"}
    gardees = []
    with open(chemin_csv, newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            if ligne["regime"] not in regimes_a_garder:
                continue
            for cle in entiers:
                ligne[cle] = int(ligne[cle])
            for cle in flottants:
                ligne[cle] = float(ligne[cle])
            ligne["arret_anticipe_declenche"] = ligne["arret_anticipe_declenche"] == "True"
            gardees.append(ligne)
    print(f"  {len(gardees)} lignes conservées depuis {chemin_csv.name} "
          f"({', '.join(sorted(regimes_a_garder))})")
    return gardees


def main() -> None:
    analyseur = argparse.ArgumentParser(description="Phase 5 — montée en dimension")
    analyseur.add_argument(
        "--regime", choices=("parametres", "panier", "tous"), default="tous",
        help="régime à (re)jouer ; les lignes de l'autre sont relues du CSV existant",
    )
    args = analyseur.parse_args()
    a_jouer = {"parametres", "panier"} if args.regime == "tous" else {args.regime}

    cfg = charger_config()
    dispositif = appareil(cfg)
    sortie = dossier_resultats(cfg)
    depart = time.time()
    chemin_csv = sortie / "exp4_dimension.csv"
    lignes: list[dict] = relire_lignes(chemin_csv, {"parametres", "panier"} - a_jouer)

    if "parametres" in a_jouer:
        print("=== Régime 1 : cinq paramètres (S, K, T, r, σ) ===")
        gen_test = generateur(cfg["graine"] + 9999, dispositif)
        X_test, exact = points_test_parametres(cfg, gen_test, dispositif)
        executer_regime("parametres", generer_donnees_parametres, X_test, exact,
                        cfg, dispositif, lignes)

    if "panier" in a_jouer:
        print(f"\n=== Régime 2 : panier de {cfg['dimension']['panier']['n_actifs']} "
              f"sous-jacents corrélés (ρ = {cfg['dimension']['panier']['correlation']}) ===")
        gen_test = generateur(cfg["graine"] + 8888, dispositif)
        X_test_p, exact_p = points_test_panier(cfg, gen_test, dispositif, sortie)
        executer_regime("panier", generer_donnees_panier, X_test_p, exact_p,
                        cfg, dispositif, lignes)

    with open(chemin_csv, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.DictWriter(flux, fieldnames=CHAMPS_CSV)
        redacteur.writeheader()
        redacteur.writerows(lignes)
    print(f"\nCSV  -> {chemin_csv}")

    matrices = {}
    regimes_presents = {l["regime"] for l in lignes}
    for regime in ("parametres", "panier"):
        if regime not in regimes_presents:
            continue
        matrices[regime] = {
            cle: {
                grandeur: np.array([
                    [l[grandeur] for l in lignes
                     if l["n_budget"] == n and l["modele"] == cle
                     and l["regime"] == regime]
                    for n in cfg["dimension"]["tailles"]
                ])
                for grandeur in ("rmse_prix", "rmse_delta")
            }
            for cle in ("classique", "twin")
        }
    print("FIG  ->", figure_dimension(
        cfg["dimension"]["tailles"], matrices, sortie / "exp4_dimension.png",
        dpi=int(cfg["sorties"]["dpi"])))
    print(f"\nTerminé en {time.time() - depart:.0f}s. "
          f"Analyse : python experiences/analyse_exp4.py")


if __name__ == "__main__":
    main()
