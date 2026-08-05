"""
Analyse du balayage de corrélation — pourquoi le gain décroît-il avec la dimension ?

L'HYPOTHÈSE. Le gain du twin network est censé croître avec la dimension parce
qu'un échantillon différentiel porte 1 + d nombres au lieu de 1. Cet argument de
comptage suppose que les d dérivées soient d informations DISTINCTES. Sur un
panier corrélé elles ne le sont pas : les composantes du gradient pathwise sont
quasi colinéaires, et le contenu informationnel effectif d'un échantillon est
bien inférieur à 1 + d.

LA PRÉDICTION, POSÉE AVANT DE REGARDER : si l'hypothèse est juste, le rapport de
précision doit CROÎTRE quand ρ décroît.

POURQUOI LE TEST EST APPARIÉ. Les jeux d'entraînement sont tirés avec le même
générateur pour toutes les corrélations : à graine fixée, les spots initiaux et
les normales Z sont IDENTIQUES d'un ρ à l'autre, seule la matrice de Cholesky
change. Les graines sont donc appariées entre corrélations, et l'on peut
rééchantillonner UN SEUL jeu d'indices par tirage bootstrap puis comparer les
rapports obtenus. Un bootstrap indépendant par ρ perdrait cet appariement et
gonflerait inutilement les intervalles.

Lancement :  python experiences/analyse_exp5.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
sys.path.insert(0, str(RACINE / "experiences"))

from analyse_exp4 import charger  # noqa: E402
from src.config import charger_config, dossier_resultats, fixer_graine  # noqa: E402
from exp5_correlation_panier import etiquette  # noqa: E402

N_BOOTSTRAP = 10000


def matrice(donnees, regime, tailles, modele) -> np.ndarray:
    """(len(tailles), n_graines) des RMSE du delta."""
    return np.array([
        [float(l["rmse_delta"]) for l in donnees[(regime, n, modele)]] for n in tailles
    ])


def rapports_apparies(matrices_par_rho, n_tirages=N_BOOTSTRAP):
    """Tirages bootstrap du rapport de précision, APPARIÉS entre corrélations.

    À chaque tirage, un seul jeu d'indices de graines est tiré et réutilisé pour
    toutes les corrélations : les différences entre ρ sont donc calculées sur les
    mêmes graines, ce qui élimine la variabilité commune.

    Retour : {rho: (n_tirages,)} des rapports classique / twin.
    """
    quelconque = next(iter(matrices_par_rho.values()))
    n_graines = quelconque["classique"].shape[1]
    sortie = {rho: [] for rho in matrices_par_rho}
    for _ in range(n_tirages):
        idx = np.random.randint(0, n_graines, n_graines)
        for rho, mats in matrices_par_rho.items():
            a = np.median(mats["classique"][:, idx], axis=1)
            b = np.median(mats["twin"][:, idx], axis=1)
            sortie[rho].append(float(np.exp(np.mean(np.log(a) - np.log(b)))))
    return {rho: np.array(v) for rho, v in sortie.items()}


def intervalle(echantillon):
    return (float(np.median(echantillon)), float(np.percentile(echantillon, 2.5)),
            float(np.percentile(echantillon, 97.5)))


def main() -> None:
    cfg = charger_config()
    sortie = dossier_resultats(cfg)
    fixer_graine(cfg["graine"])

    correlations = [float(c) for c in cfg["dimension"]["correlations"]]
    tailles = np.array(cfg["dimension"]["tailles"])
    donnees = charger(sortie / "exp5_correlation_panier.csv")

    n_graines = len(donnees[(etiquette(correlations[0]), tailles[0], "twin")])
    print(f"=== Panier de {cfg['dimension']['panier']['n_actifs']} actifs — "
          f"balayage de corrélation, {n_graines} graines ===\n")

    # --- Condition de validité ----------------------------------------------
    for rho in correlations:
        drapeaux = [
            l["arret_anticipe_declenche"] == "True"
            for n in tailles for m in ("classique", "twin")
            for l in donnees[(etiquette(rho), n, m)]
        ]
        print(f"  ρ = {rho:.2f} : arrêt anticipé déclenché "
              f"{sum(drapeaux)}/{len(drapeaux)} fois")

    # --- Tableau des RMSE ----------------------------------------------------
    for rho in correlations:
        reg = etiquette(rho)
        print(f"\n--- ρ = {rho:.2f} — RMSE delta, médiane [Q1 ; Q3] " + "-" * 24)
        print(f"{'n':>7} | {'classique':>26} | {'twin':>26} | rapport")
        for n in tailles:
            med = []
            cellules = []
            for m in ("classique", "twin"):
                v = np.array([float(l["rmse_delta"]) for l in donnees[(reg, n, m)]])
                med.append(np.median(v))
                cellules.append(f"{np.median(v):8.4f} [{np.percentile(v,25):7.4f} ;"
                                f"{np.percentile(v,75):7.4f}]")
            print(f"{n:7d} | {cellules[0]:>26} | {cellules[1]:>26} | "
                  f"×{med[0]/med[1]:.2f}")

    # --- Le test -------------------------------------------------------------
    matrices_par_rho = {
        rho: {m: matrice(donnees, etiquette(rho), tailles, m)
              for m in ("classique", "twin")}
        for rho in correlations
    }
    tirages = rapports_apparies(matrices_par_rho)

    print("\n=== Le rapport de précision dépend-il de la corrélation ? ===")
    print(f"{'ρ':>6} | {'rapport de précision':>30}")
    for rho in correlations:
        m, bas, haut = intervalle(tirages[rho])
        print(f"{rho:6.2f} | ×{m:5.2f} IC95% [{bas:5.2f} ; {haut:5.2f}]")

    rho_bas, rho_haut = min(correlations), max(correlations)
    difference = tirages[rho_bas] - tirages[rho_haut]
    d, d_bas, d_haut = intervalle(difference)
    print(f"\n  Différence appariée  rapport(ρ={rho_bas:.2f}) − rapport(ρ={rho_haut:.2f}) :"
          f"  {d:+.3f}  IC95% [{d_bas:+.3f} ; {d_haut:+.3f}]")

    # Trois issues distinctes, et le SENS compte : un intervalle qui exclut zéro
    # par le bas dirait que la colinéarité aide, c'est-à-dire l'inverse de
    # l'hypothèse. Ne tester que l'exclusion reviendrait à annoncer une
    # confirmation là où l'on mesure le contraire.
    if d_bas <= 0.0 <= d_haut:
        print("\n  L'IC CONTIENT ZÉRO : le rapport de précision ne dépend pas")
        print("  détectablement de la corrélation. L'hypothèse de colinéarité des")
        print("  dérivées est ÉCARTÉE comme explication de la décroissance en")
        print("  dimension — qui reste donc inexpliquée. C'est un résultat, pas")
        print("  un échec : une explication plausible de moins à traîner.")
    elif d > 0.0:
        print("\n  L'IC EXCLUT ZÉRO PAR LE HAUT : le rapport CROÎT quand la")
        print("  corrélation décroît. L'hypothèse est CORROBORÉE — l'argument de")
        print("  comptage (1 + d nombres par échantillon) ne se matérialise pas")
        print("  parce que les d dérivées ne portent pas d informations distinctes.")
    else:
        print("\n  L'IC EXCLUT ZÉRO PAR LE BAS : le rapport DÉCROÎT quand la")
        print("  corrélation décroît, soit l'inverse de la prédiction. L'hypothèse")
        print("  de colinéarité est RÉFUTÉE.")

    # --- Corroborée, oui — mais suffisante ? ---------------------------------
    # Une hypothèse peut aller dans le bon sens et n'expliquer qu'une miette de
    # ce qu'elle prétend expliquer. La question à poser n'est donc pas seulement
    # « l'effet existe-t-il ? » mais « de quelle part de l'écart rend-il
    # compte ? ». On la mesure : à ρ = 0, les cinq dérivées sont aussi
    # indépendantes que ce produit le permet ; si la colinéarité était TOUTE
    # l'explication, le rapport devrait y rejoindre celui de la 1D.
    print("\n=== L'hypothèse suffit-elle à expliquer la décroissance ? ===")
    donnees_1d = charger(sortie / "exp1_efficacite_donnees.csv", cle_regime="_absent_")
    n_min_1d = int(cfg["exp1_efficacite_donnees"]["n_min_asymptotique"])
    tailles_1d = [n for n in cfg["exp1_efficacite_donnees"]["tailles"] if n >= n_min_1d]
    mat_1d = {
        m: np.array([[float(l["rmse_delta"]) for l in donnees_1d[("1d", n, m)]]
                     for n in tailles_1d])
        for m in ("classique", "twin")
    }

    # Les deux expériences sont indépendantes : on rééchantillonne leurs graines
    # séparément. L'écart se mesure en LOG, échelle dans laquelle un rapport de
    # précision est un décalage vertical et où les parts s'additionnent.
    n_graines_1d = mat_1d["classique"].shape[1]
    parts = []
    for k in range(N_BOOTSTRAP):
        idx = np.random.randint(0, n_graines_1d, n_graines_1d)
        a = np.median(mat_1d["classique"][:, idx], axis=1)
        b = np.median(mat_1d["twin"][:, idx], axis=1)
        log_1d = float(np.mean(np.log(a) - np.log(b)))
        log_haut = np.log(tirages[rho_haut][k])
        log_bas = np.log(tirages[rho_bas][k])
        ecart_total = log_1d - log_haut
        if ecart_total > 0:
            parts.append((log_bas - log_haut) / ecart_total)
    p, p_bas, p_haut = intervalle(np.array(parts))

    r1d = intervalle(np.array([
        float(np.exp(np.mean(np.log(np.median(mat_1d["classique"][:, i], axis=1))
                             - np.log(np.median(mat_1d["twin"][:, i], axis=1)))))
        for i in (np.random.randint(0, n_graines_1d, n_graines_1d)
                  for _ in range(N_BOOTSTRAP))
    ]))
    print(f"  rapport en 1 dimension                    : ×{r1d[0]:.2f} "
          f"[{r1d[1]:.2f} ; {r1d[2]:.2f}]")
    print(f"  rapport sur panier décorrélé (ρ = {rho_bas:.2f})     : "
          f"×{intervalle(tirages[rho_bas])[0]:.2f}")
    print(f"  rapport sur panier corrélé   (ρ = {rho_haut:.2f})     : "
          f"×{intervalle(tirages[rho_haut])[0]:.2f}")
    print(f"\n  Part de l'écart 1D → panier expliquée par la corrélation : "
          f"{100*p:.0f} %  IC95% [{100*p_bas:.0f} % ; {100*p_haut:.0f} %]")
    print("  (parts calculées en log, échelle où un rapport de précision est un")
    print("   décalage vertical)")
    if p_haut < 0.9:
        print("\n  L'hypothèse est CORROBORÉE mais NON SUFFISANTE : même avec des")
        print("  actifs décorrélés, le rapport reste très en dessous de la 1D. La")
        print("  colinéarité des dérivées est un mécanisme réel et mesurable, elle")
        print("  n'explique qu'une fraction de la décroissance. Le reste demeure")
        print("  sans explication établie.")
    else:
        print("\n  L'hypothèse rend compte de l'essentiel de l'écart.")

    print("\n  Réserve de lecture : ρ change aussi la DIFFICULTÉ du problème (à")
    print("  ρ élevé le panier a une volatilité effective plus grande, et les RMSE")
    print("  des DEUX modèles montent). Le rapport de précision compare deux")
    print("  modèles sur le MÊME problème, ce qui neutralise l'essentiel de cet")
    print("  effet, mais pas par construction : on ne peut pas exclure que le")
    print("  rapport se comprime simplement parce que le problème est plus dur.")


if __name__ == "__main__":
    main()
