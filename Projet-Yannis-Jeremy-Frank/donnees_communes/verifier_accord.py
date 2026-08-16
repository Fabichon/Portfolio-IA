"""
Test de conformité : les trois chaînes du projet parlent-elles des mêmes options ?

C'est le script qui donne son sens au mot « raccord ». Chaque partie du projet
fabrique ses prix autrement ; rien ne garantit a priori que les trois soient
d'accord, et un désaccord passerait pour un écart de MÉTHODE dans le tableau de
synthèse alors qu'il ne serait qu'un écart de DONNÉES.

On tire donc un jeu de points UNE fois, depuis le tirage du protocole commun, et
on les fait traverser les trois chaînes :

  ① Crank-Nicolson          — partie 1, résolution de l'EDP
  ② formule fermée          — la vérité terrain, deux implémentations
                              indépendantes qui doivent coïncider
  ③ Monte Carlo différentiable — partie 3, moyenne des payoffs d'un grand nombre
                              de trajectoires, plus la moyenne des deltas
                              pathwise

Trois critères, tous BLOQUANTS :

  A. les deux implémentations de la formule fermée coïncident à 1e-10 ;
  B. Crank-Nicolson s'écarte de la formule fermée de moins de 1e-2 € ;
  C. la moyenne Monte Carlo s'en écarte de moins de 3 erreurs-types — sur le
     prix ET sur le delta.

Le critère C mérite un mot. On ne compare pas une moyenne Monte Carlo à une
tolérance en euros : elle porte sa propre incertitude, et une tolérance fixe
déclarerait un désaccord dès qu'on augmente le nombre de points ou un accord dès
qu'on le baisse. On la compare à son erreur-type, c'est-à-dire qu'on teste si
l'écart est explicable par le bruit d'échantillonnage.

Lancement :  python verifier_accord.py
             python verifier_accord.py --n-points 20 --n-trajectoires 100000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

DOSSIER = Path(__file__).resolve().parent
PARTIE3 = DOSSIER.parent / "partie3_differential_ml"
if str(PARTIE3) not in sys.path:
    sys.path.insert(0, str(PARTIE3))

from generateur_crank_nicolson import (  # noqa: E402
    GRAINE,
    generer_donnees_aleatoires,
    methode_crank_nicolson_black_scholes,
    prix_black_scholes,
    sensibilites_black_scholes,
)
from src import analytique  # noqa: E402
from src.dimension import echantillonner_parametres  # noqa: E402

TOL_FORMULES = 1.0e-10  # critère A : deux implémentations de la même formule
TOL_CRANK_NICOLSON = 1.0e-2  # critère B : en euros
SEUIL_ERREURS_TYPES = 3.0  # critère C


def chaine_monte_carlo(point: dict, n_trajectoires: int, generateur):
    """Prix et delta d'UN point, par moyenne de trajectoires différentielles.

    On réutilise `echantillonner_parametres` de la partie 3 sans la modifier :
    c'est exactement le code qui fabrique les labels d'entraînement. Le tester
    ici, c'est tester la chaîne réelle et non une reconstitution.

    Retour : (prix, erreur-type du prix, delta, erreur-type du delta).
    """
    colonnes = [
        torch.full((n_trajectoires, 1), float(point[cle]), dtype=torch.float64)
        for cle in ("S", "K", "T", "r", "sigma")
    ]
    Z = torch.randn(n_trajectoires, 1, generator=generateur, dtype=torch.float64)
    echantillon = echantillonner_parametres(*colonnes, Z)

    Y = echantillon["Y"].squeeze(1).numpy()
    # Colonne 0 du gradient = dérivée par rapport au spot, c'est-à-dire le delta.
    D = echantillon["dYdX"][:, 0].numpy()
    racine = np.sqrt(n_trajectoires)
    return Y.mean(), Y.std() / racine, D.mean(), D.std() / racine


def main() -> None:
    analyseur = argparse.ArgumentParser(description="Test de conformité des trois chaînes")
    analyseur.add_argument("--n-points", type=int, default=40)
    analyseur.add_argument("--n-trajectoires", type=int, default=200000)
    analyseur.add_argument("--graine", type=int, default=GRAINE)
    args = analyseur.parse_args()

    print(f"Tirage de {args.n_points} points du domaine commun, graine {args.graine}.")
    rng = np.random.default_rng(args.graine)
    X = generer_donnees_aleatoires(args.n_points, rng)

    # ------------------------------------------------------------------
    # Critère A — les deux implémentations de la formule fermée
    #
    # Le prix ET les cinq dérivées, parce que le fichier commun les livre
    # désormais toutes : une convention de signe divergente sur dV_dT, ou un
    # vega par point de vol d'un côté et par unité de l'autre, produirait des
    # colonnes fausses que rien d'autre n'attraperait.
    # ------------------------------------------------------------------
    args_bs = (X["S"], X["K"], X["T"], X["r"], X["sigma"])
    exact_local = np.asarray(prix_black_scholes(*args_bs))
    exact_partie3 = np.asarray(analytique.prix_call(*args_bs))
    delta_exact = np.asarray(analytique.delta_call(*args_bs))

    sens_local = sensibilites_black_scholes(*args_bs)
    sens_partie3 = analytique.toutes_derivees(*args_bs)
    sens_partie3["gamma"] = analytique.gamma_call(*args_bs)
    # `toutes_derivees` nomme ses clés par la variable dérivée (S, K, T, r,
    # sigma) ; le fichier commun les nomme par leur nom de marché.
    correspondance = {"delta": "S", "dV_dK": "K", "dV_dT": "T",
                      "rho": "r", "vega": "sigma", "gamma": "gamma"}

    ecarts = {"prix": np.abs(exact_local - exact_partie3).max()}
    for nom, cle in correspondance.items():
        ecarts[nom] = np.abs(
            np.asarray(sens_local[nom]) - np.asarray(sens_partie3[cle])
        ).max()

    print("\n① / ②  Les deux implémentations de la formule fermée")
    for nom, ecart in ecarts.items():
        print(f"    {nom:<8} écart maximal {ecart:.3e}")
    print(f"    (tolérance {TOL_FORMULES:.0e})")
    critere_a = max(ecarts.values()) <= TOL_FORMULES

    # ------------------------------------------------------------------
    # Critère B — Crank-Nicolson contre la formule fermée
    # ------------------------------------------------------------------
    prix_cn = np.array([
        methode_crank_nicolson_black_scholes(
            X["S"][i], X["K"][i], X["T"][i], X["r"][i], X["sigma"][i]
        )
        for i in range(args.n_points)
    ])
    ecart_cn = prix_cn - exact_partie3

    print("\n①  Crank-Nicolson contre la formule fermée")
    print(f"    moyenne {np.mean(ecart_cn):+.6f} €   écart-type {np.std(ecart_cn):.6f} €")
    print(f"    maximum {np.abs(ecart_cn).max():.6f} €   "
          f"(tolérance {TOL_CRANK_NICOLSON:.0e} €)")
    critere_b = np.abs(ecart_cn).max() <= TOL_CRANK_NICOLSON

    # ------------------------------------------------------------------
    # Critère C — la chaîne Monte Carlo de la partie 3
    # ------------------------------------------------------------------
    print(f"\n③  Monte Carlo différentiable, {args.n_trajectoires} trajectoires par point")
    generateur = torch.Generator()
    generateur.manual_seed(args.graine)

    ecarts_prix, ecarts_delta = [], []
    for i in range(args.n_points):
        point = {cle: X[cle][i] for cle in ("S", "K", "T", "r", "sigma")}
        prix_mc, et_prix, delta_mc, et_delta = chaine_monte_carlo(
            point, args.n_trajectoires, generateur
        )
        ecarts_prix.append((prix_mc - exact_partie3[i]) / et_prix)
        ecarts_delta.append((delta_mc - delta_exact[i]) / et_delta)

    ecarts_prix = np.array(ecarts_prix)
    ecarts_delta = np.array(ecarts_delta)
    print(f"    prix  : écart en erreurs-types, moyenne {ecarts_prix.mean():+.2f}, "
          f"max |.| {np.abs(ecarts_prix).max():.2f}")
    print(f"    delta : écart en erreurs-types, moyenne {ecarts_delta.mean():+.2f}, "
          f"max |.| {np.abs(ecarts_delta).max():.2f}")
    print(f"    (seuil {SEUIL_ERREURS_TYPES:.0f} erreurs-types)")
    critere_c = (np.abs(ecarts_prix).max() <= SEUIL_ERREURS_TYPES
                 and np.abs(ecarts_delta).max() <= SEUIL_ERREURS_TYPES)

    # ------------------------------------------------------------------
    print("\n" + "=" * 68)
    for nom, ok in (("A  formules fermées identiques", critere_a),
                    ("B  Crank-Nicolson conforme", critere_b),
                    ("C  Monte Carlo conforme (prix et delta)", critere_c)):
        print(f"  {'PASSÉ ' if ok else 'ÉCHOUÉ'}  {nom}")
    print("=" * 68)

    if not (critere_a and critere_b and critere_c):
        raise SystemExit(
            "\nLes trois chaînes ne sont PAS d'accord. Tant que ce test échoue, "
            "un écart mesuré entre les trois parties du projet n'est pas "
            "interprétable : il peut venir des données et non des méthodes."
        )
    print("\nLes trois chaînes parlent bien des mêmes options.")


if __name__ == "__main__":
    main()
