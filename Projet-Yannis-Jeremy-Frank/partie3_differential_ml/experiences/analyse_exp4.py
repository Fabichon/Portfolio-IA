"""
Analyse de la montée en dimension — la question centrale de la phase 5.

LE GAIN CROÎT-IL AVEC LA DIMENSION ?

En 1D, le rapport de précision mesuré est de 2.18 [1.50 ; 2.52] : un ordre de
grandeur en trajectoires, pas les 100 à 1000 annoncés. L'explication avancée
était que chaque échantillon différentiel porte 1 + d nombres au lieu de 1, si
bien que l'avantage doit croître avec d.

Ce script confronte cette prédiction aux mesures, avec la même méthode qu'en
phase 2 : loi de puissance sur le régime asymptotique, bootstrap apparié sur les
graines, et refus de commenter un écart dont l'intervalle de confiance contient
la valeur neutre.

Il vérifie aussi une condition sans laquelle rien n'est interprétable : que
l'arrêt anticipé se soit bien déclenché. Si les entraînements butent sur le
plafond de pas, les deux modèles sont sous-entraînés et l'on compare deux
apprentissages inachevés.

Lancement :  python experiences/analyse_exp4.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import charger_config, dossier_resultats, fixer_graine

N_BOOTSTRAP = 10000


def ajuster(tailles, valeurs):
    """log(RMSE) = log(C) + p·log(n) -> (pente, ordonnée)."""
    p, c = np.polyfit(np.log(tailles), np.log(valeurs), 1)
    return float(p), float(c)


def rapport_precision(tailles, mat_a, mat_b, n_tirages=N_BOOTSTRAP):
    """Bootstrap apparié du rapport de précision classique / twin.

    Même définition qu'en phase 2 : écart vertical moyen entre les deux
    ajustements, exponentié. Le gain horizontal en découle sous hypothèse de
    pente commune, mais son intervalle n'est pas exploitable dès que la pente
    ajustée frôle zéro — on ne le rapporte donc qu'à titre indicatif.
    """
    n_graines = mat_a.shape[1]
    rapports, gains, diff_pentes = [], [], []
    for _ in range(n_tirages):
        idx = np.random.randint(0, n_graines, n_graines)
        a = np.median(mat_a[:, idx], axis=1)
        b = np.median(mat_b[:, idx], axis=1)
        ecart_log = float(np.mean(np.log(a) - np.log(b)))
        pa, _ = ajuster(tailles, a)
        pb, _ = ajuster(tailles, b)
        rapports.append(np.exp(ecart_log))
        gains.append(np.exp(-ecart_log / (0.5 * (pa + pb))))
        diff_pentes.append(pb - pa)
    q = lambda x: (float(np.median(x)), float(np.percentile(x, 2.5)),  # noqa: E731
                   float(np.percentile(x, 97.5)))
    return q(np.array(rapports)), q(np.array(gains)), q(np.array(diff_pentes))


def charger(chemin, cle_regime="regime"):
    donnees = defaultdict(list)
    with open(chemin, newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            regime = ligne.get(cle_regime, "1d")
            donnees[(regime, int(ligne["n_budget"]), ligne["modele"])].append(ligne)
    return donnees


def main() -> None:
    cfg = charger_config()
    sortie = dossier_resultats(cfg)
    fixer_graine(cfg["graine"])

    donnees = charger(sortie / "exp4_dimension.csv")
    regimes = ["parametres", "panier"]
    tailles = np.array(cfg["dimension"]["tailles"])
    etiquettes = {"parametres": "cinq paramètres (d = 5)",
                  "panier": "panier de cinq actifs (d = 5)"}

    # --- Condition de validité : l'entraînement est-il allé à son terme ? ----
    print("=== L'arrêt anticipé s'est-il déclenché ? ===")
    print("    (sinon les modèles butent sur le plafond de pas et sont "
          "sous-entraînés)")
    for regime in regimes:
        for modele in ("classique", "twin"):
            drapeaux = [
                l["arret_anticipe_declenche"] == "True"
                for n in tailles for l in donnees[(regime, n, modele)]
            ]
            print(f"  {regime:>11} / {modele:>9} : "
                  f"{sum(drapeaux)}/{len(drapeaux)} entraînements arrêtés par la "
                  f"validation")

    # --- Tableaux ------------------------------------------------------------
    for regime in regimes:
        n_graines = len(donnees[(regime, tailles[0], "twin")])
        print(f"\n=== {etiquettes[regime]} — RMSE delta, médiane [Q1 ; Q3] sur "
              f"{n_graines} graines ===")
        print(f"{'n':>7} | {'classique':>26} | {'twin':>26} | rapport")
        for n in tailles:
            cellules, medianes = [], []
            for modele in ("classique", "twin"):
                v = np.array([float(l["rmse_delta"])
                              for l in donnees[(regime, n, modele)]])
                medianes.append(np.median(v))
                cellules.append(f"{np.median(v):8.4f} [{np.percentile(v,25):7.4f} ;"
                                f"{np.percentile(v,75):7.4f}]")
            print(f"{n:7d} | {cellules[0]:>26} | {cellules[1]:>26} | "
                  f"×{medianes[0]/medianes[1]:.2f}")

    # --- La comparaison qui répond à la question de la phase ----------------
    print("\n=== Le gain croît-il avec la dimension ? ===")
    print(f"{'régime':>28} | {'rapport de précision':>28} | {'gain horizontal':>26}")

    resultats = {}
    # Le point 1D vient de l'expérience 1, sur son propre régime asymptotique.
    donnees_1d = charger(sortie / "exp1_efficacite_donnees.csv", cle_regime="_absent_")
    n_min_1d = int(cfg["exp1_efficacite_donnees"]["n_min_asymptotique"])
    tailles_1d = np.array([n for n in cfg["exp1_efficacite_donnees"]["tailles"]
                           if n >= n_min_1d])
    mat = lambda d, r, t, m: np.array([  # noqa: E731
        [float(l["rmse_delta"]) for l in d[(r, n, m)]] for n in t])
    resultats["1d"] = rapport_precision(
        tailles_1d, mat(donnees_1d, "1d", tailles_1d, "classique"),
        mat(donnees_1d, "1d", tailles_1d, "twin"))
    for regime in regimes:
        resultats[regime] = rapport_precision(
            tailles, mat(donnees, regime, tailles, "classique"),
            mat(donnees, regime, tailles, "twin"))

    # Contrôle de capacité : mêmes régimes avec un réseau élargi. S'il n'est pas
    # inclus, on ne saurait pas distinguer une propriété de la méthode d'une
    # limite d'architecture (cf. experiences/controle_capacite.py).
    chemin_controle = sortie / "exp4_controle_capacite.csv"
    if chemin_controle.exists():
        donnees_c = charger(chemin_controle)
        for regime in regimes:
            resultats[f"{regime}_large"] = rapport_precision(
                tailles, mat(donnees_c, regime, tailles, "classique"),
                mat(donnees_c, regime, tailles, "twin"))

    noms = {
        "1d": "1 dimension (spot seul)",
        **etiquettes,
        "parametres_large": "  idem, réseau élargi ×4",
        "panier_large": "  idem, réseau élargi ×4",
    }
    ordre = ["1d"]
    for regime in regimes:
        ordre.append(regime)
        if f"{regime}_large" in resultats:
            ordre.append(f"{regime}_large")
    for cle in ordre:
        (r, rb, rh), (g, gb, gh), _ = resultats[cle]
        print(f"{noms[cle]:>28} | ×{r:5.2f} IC95% [{rb:5.2f} ; {rh:5.2f}] | "
              f"×{g:6.1f} [{gb:5.1f} ; {gh:7.1f}]")

    print("\n  Lecture : le rapport de précision est la grandeur bien déterminée ;")
    print("  le gain horizontal en découle sous hypothèse de pente commune et son")
    print("  intervalle explose dès que la pente ajustée frôle zéro.")

    # Le verdict doit distinguer le SENS de l'écart. Un intervalle qui exclut la
    # valeur 1D par le BAS établit une décroissance, donc réfute l'hypothèse —
    # ne tester que l'exclusion reviendrait à annoncer une croissance là où l'on
    # mesure exactement le contraire.
    r_1d = resultats["1d"][0][0]
    for regime in regimes:
        r_d, ic_bas, ic_haut = resultats[regime][0]
        print(f"\n  {etiquettes[regime]} : rapport ×{r_d:.2f} "
              f"IC95% [{ic_bas:.2f} ; {ic_haut:.2f}] contre ×{r_1d:.2f} en 1D.")
        if ic_bas <= r_1d <= ic_haut:
            print("    L'IC CONTIENT la valeur 1D -> aucun effet de la dimension "
                  "n'est établi.")
        elif r_d > r_1d:
            print("    L'IC EXCLUT la valeur 1D par le HAUT -> le gain CROÎT avec "
                  "la dimension : hypothèse vérifiée.")
        else:
            print("    L'IC EXCLUT la valeur 1D par le BAS -> le gain DÉCROÎT avec "
                  "la dimension.\n    L'hypothèse avancée en phase 2 pour expliquer "
                  "l'absence du facteur 100-1000\n    est RÉFUTÉE par cette mesure.")

        cle_large = f"{regime}_large"
        if cle_large in resultats:
            r_l, bas_l, haut_l = resultats[cle_large][0]
            print(f"    Contrôle de capacité (réseau ×4) : ×{r_l:.2f} "
                  f"IC95% [{bas_l:.2f} ; {haut_l:.2f}]")
            if bas_l <= r_1d <= haut_l:
                print("      -> avec plus de capacité, l'écart avec la 1D n'est "
                      "plus significatif : la\n         décroissance mesurée était "
                      "au moins en partie un artefact d'architecture.")
            elif r_l > r_1d:
                print("      -> avec plus de capacité, le rapport DÉPASSE la 1D : "
                      "la mesure nominale\n         était bien un artefact de "
                      "capacité.")
            else:
                print("      -> le rapport reste sous la valeur 1D même avec quatre "
                      "fois plus de\n         neurones : la décroissance n'est PAS "
                      "un artefact de capacité.")


if __name__ == "__main__":
    main()
