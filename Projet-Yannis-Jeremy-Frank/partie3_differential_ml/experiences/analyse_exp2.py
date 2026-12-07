"""
Analyse du balayage de λ — confrontation aux prédictions posées d'avance.

Les trois prédictions de l'expérience 2, écrites AVANT de voir les résultats
(cf. en-tête de `exp2_etude_lambda.py`) :

  P1. `biais_prix` se dégrade quand λ augmente
  P2. `rmse_prix_forme` reste stable ou s'améliore
  P3. `rmse_delta` s'améliore puis plafonne
  P4 (secondaire). `fraction_gamma_negatif` s'effondre avant que `rmse_delta`
      ne bouge

Ce script teste chacune, avec la dispersion sur les graines. Une prédiction
n'est déclarée vérifiée que si l'effet dépasse l'écart inter-quartile — la
médiane seule ne permet pas de juger si un écart veut dire quelque chose.

Lancement :  python experiences/analyse_exp2.py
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
from src.figures import figure_etude_lambda

N_BOOTSTRAP = 10000


def main() -> None:
    cfg = charger_config()
    sortie = dossier_resultats(cfg)
    fixer_graine(cfg["graine"])

    par_lambda = defaultdict(list)
    with open(sortie / "exp2_etude_lambda.csv", newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            par_lambda[float(ligne["lambda"])].append(ligne)
    lambdas = sorted(par_lambda)

    colonnes = [
        ("biais_prix_diagnostic_oracle", "|biais| prix (€)", True, "diagnostic"),
        ("rmse_prix_forme_diagnostic_oracle", "forme prix (€)", False, "diagnostic"),
        ("rmse_delta", "RMSE delta", False, "performance"),
        ("fraction_gamma_negatif", "fraction Γ<0", False, "performance"),
        ("rmse_prix", "RMSE prix (€)", False, "performance"),
    ]

    print(f"=== Balayage de λ — médiane [Q1 ; Q3] sur "
          f"{len(par_lambda[lambdas[0]])} graines ===")
    entete = f"{'λ':>8} |" + "".join(f" {e:>26} |" for _, e, _, _ in colonnes)
    print(entete)
    valeurs = {c: [] for c, _, _, _ in colonnes}
    for lam in lambdas:
        cellules = []
        for colonne, _, absolu, _ in colonnes:
            v = np.array([float(l[colonne]) for l in par_lambda[lam]])
            if absolu:
                v = np.abs(v)
            valeurs[colonne].append(v)
            cellules.append(
                f"{np.median(v):8.4f} [{np.percentile(v,25):7.4f} ;"
                f"{np.percentile(v,75):7.4f}]"
            )
        print(f"{lam:8g} |" + "".join(f" {c:>26} |" for c in cellules))

    def med(colonne):
        return np.array([np.median(v) for v in valeurs[colonne]])

    def compare(colonne, i, j, proportion: bool = False):
        """Bootstrap de l'effet de λ_i -> λ_j, sur graines appariées.

        Pour une PROPORTION (fraction de la grille où Γ < 0) on compare des
        DIFFÉRENCES et non des rapports : quand la médiane du dénominateur tombe
        à zéro, un rapport explose et son intervalle de confiance ne veut plus
        rien dire. La valeur neutre est alors 0 et non 1.

        Retour : (effet, borne basse, borne haute, valeur neutre)
        """
        a, b = valeurs[colonne][i], valeurs[colonne][j]
        effets = []
        for _ in range(N_BOOTSTRAP):
            idx = np.random.randint(0, len(a), len(a))
            ma, mb = np.median(a[idx]), np.median(b[idx])
            effets.append(mb - ma if proportion else mb / max(ma, 1e-12))
        e = np.array(effets)
        return (
            float(np.median(e)),
            float(np.percentile(e, 2.5)),
            float(np.percentile(e, 97.5)),
            0.0 if proportion else 1.0,
        )

    def verdict(effet, bas, haut, neutre, sens_attendu: int) -> str:
        """VÉRIFIÉE / RÉFUTÉE / NON CONCLUANTE, sans complaisance.

        `sens_attendu` : −1 si la prédiction est « diminue », +1 « augmente »,
        0 « reste stable ». Un intervalle qui contient la valeur neutre n'est
        jamais une vérification, sauf pour une prédiction de stabilité — et
        même alors, la largeur de l'intervalle doit être rapportée.
        """
        if bas <= neutre <= haut:
            return "STABILITÉ COMPATIBLE" if sens_attendu == 0 else "NON CONCLUANTE"
        observe = -1 if effet < neutre else +1
        if sens_attendu == 0:
            return "RÉFUTÉE (variation significative)"
        return "VÉRIFIÉE" if observe == sens_attendu else "RÉFUTÉE"

    print(f"\n=== Confrontation aux prédictions ({len(par_lambda[lambdas[0]])} "
          f"graines, {N_BOOTSTRAP} tirages, comparaisons appariées) ===")
    i0 = lambdas.index(0.0)
    i_max = len(lambdas) - 1
    d = med("rmse_delta")
    i_best = int(np.argmin(d))

    # P1 : le biais se dégrade-t-il quand λ augmente ?
    b = med("biais_prix_diagnostic_oracle")
    print(f"\nP1  |biais| prix — prédiction : SE DÉGRADE quand λ augmente")
    print("    médianes : " + "  ".join(f"{lam:g}:{v:.3f}" for lam, v in zip(lambdas, b)))
    for a, z in ((i0, i_best), (i_best, i_max), (i0, i_max)):
        e, bas, haut, neutre = compare("biais_prix_diagnostic_oracle", a, z)
        print(f"    λ={lambdas[a]:<6g} -> λ={lambdas[z]:<6g} : rapport {e:5.2f} "
              f"IC95% [{bas:5.2f} ; {haut:6.2f}]  ->  "
              f"{verdict(e, bas, haut, neutre, +1)}")

    # P2 : la forme reste-t-elle stable ou s'améliore-t-elle ?
    f = med("rmse_prix_forme_diagnostic_oracle")
    e, bas, haut, neutre = compare("rmse_prix_forme_diagnostic_oracle", i0, i_max)
    print(f"\nP2  forme prix — prédiction : STABLE OU MEILLEURE")
    print("    médianes : " + "  ".join(f"{lam:g}:{v:.3f}" for lam, v in zip(lambdas, f)))
    print(f"    λ=0 -> λ={lambdas[i_max]:g} : rapport {e:.2f} IC95% [{bas:.2f} ; {haut:.2f}]"
          f"  ->  {verdict(e, bas, haut, neutre, 0)}")

    # P3 : le delta s'améliore-t-il puis plafonne-t-il ?
    print(f"\nP3  RMSE delta — prédiction : S'AMÉLIORE PUIS PLAFONNE")
    print("    médianes : " + "  ".join(f"{lam:g}:{v:.4f}" for lam, v in zip(lambdas, d)))
    e, bas, haut, neutre = compare("rmse_delta", i0, i_best)
    print(f"    phase d'amélioration λ=0 -> λ={lambdas[i_best]:g} : rapport {e:.2f} "
          f"IC95% [{bas:.2f} ; {haut:.2f}]  ->  {verdict(e, bas, haut, neutre, -1)}")
    e, bas, haut, neutre = compare("rmse_delta", i_best, i_max)
    print(f"    phase de plateau  λ={lambdas[i_best]:g} -> λ={lambdas[i_max]:g} : "
          f"rapport {e:.2f} IC95% [{bas:.2f} ; {haut:.2f}]  ->  "
          f"{verdict(e, bas, haut, neutre, 0)}")

    # P4 : le gamma s'effondre-t-il, et continue-t-il après le plateau du delta ?
    g = med("fraction_gamma_negatif")
    print(f"\nP4  fraction Γ<0 — prédiction : S'EFFONDRE (comparaison en "
          f"DIFFÉRENCE, c'est une proportion)")
    print("    médianes : " + "  ".join(f"{lam:g}:{v:.1%}" for lam, v in zip(lambdas, g)))
    for a, z in ((i0, i_max), (i_best, i_max)):
        e, bas, haut, neutre = compare("fraction_gamma_negatif", a, z, proportion=True)
        print(f"    λ={lambdas[a]:<6g} -> λ={lambdas[z]:<6g} : différence {e:+.4f} "
              f"IC95% [{bas:+.4f} ; {haut:+.4f}]  ->  "
              f"{verdict(e, bas, haut, neutre, -1)}")
    print(f"    au-delà du minimum du delta (λ >= {lambdas[i_best]:g}) : "
          f"Γ<0 passe de {g[i_best]:.1%} à {g[i_max]:.1%} pendant que le delta "
          f"passe de {d[i_best]:.4f} à {d[i_max]:.4f}")

    # --- Figure, régénérée depuis le CSV (aucun réentraînement) -------------
    matrices = {
        "biais_prix": np.array([np.abs(v) for v in
                                valeurs["biais_prix_diagnostic_oracle"]]),
        "rmse_prix_forme": np.array(valeurs["rmse_prix_forme_diagnostic_oracle"]),
        "rmse_delta": np.array(valeurs["rmse_delta"]),
        "fraction_gamma_negatif": np.array(valeurs["fraction_gamma_negatif"]),
    }
    print("\nFIG  ->", figure_etude_lambda(
        lambdas, matrices, sortie / "exp2_etude_lambda.png",
        taille_dataset=int(cfg["exp2_etude_lambda"]["taille_dataset"]),
        dpi=int(cfg["sorties"]["dpi"]),
    ))


if __name__ == "__main__":
    main()
