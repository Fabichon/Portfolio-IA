"""
Analyse du PnL de couverture. Relit les CSV, ne réentraîne rien.

CE QU'ELLE MESURE, ET POURQUOI PAS SIMPLEMENT L'ÉCART-TYPE DU PnL.

L'écart-type brut du PnL mélange deux sources indépendantes :

    σ_total² ≈ σ_discrétisation² + σ_modèle²

La première est le plancher : elle subsisterait avec un delta parfait, et elle
décroît en 1/√(nombre de rebalancements). La seconde vient de l'erreur sur le
delta appris. Comparer les écarts-types bruts revient donc à comparer les
modèles à travers un plancher qui les domine à basse fréquence — c'est ce qui
fait paraître les deux réseaux équivalents à 12 rebalancements.

On isole donc σ_modèle par différence de variances, en prenant la stratégie
analytique comme plancher. Cette quantité doit être à peu près INDÉPENDANTE de
la fréquence de rebalancement : si elle l'est, la décomposition est validée par
les données elles-mêmes.

Lancement :  python experiences/analyse_exp3.py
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
from src.figures import figure_pnl_couverture

N_BOOTSTRAP = 10000


def main() -> None:
    cfg = charger_config()
    sortie = dossier_resultats(cfg)
    fixer_graine(cfg["graine"])

    par_cle = defaultdict(list)
    with open(sortie / "exp3_pnl_couverture.csv", newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            par_cle[(int(ligne["n_pas_rebalancement"]), ligne["strategie"])].append(ligne)
    frequences = sorted({f for f, _ in par_cle})
    n_graines = len(par_cle[(frequences[0], "twin")])

    col = lambda f, s, c: np.array(  # noqa: E731
        [float(l[c]) for l in par_cle[(f, s)]])

    print(f"=== PnL résiduel — médiane [Q1 ; Q3] sur {n_graines} graines "
          f"d'entraînement ===")
    print(f"{'freq':>5} | {'stratégie':>10} | {'écart-type (€)':>26} | "
          f"{'VaR 99 % (€)':>26} | ×plancher")
    for f in frequences:
        plancher = float(col(f, "analytique", "pnl_ecart_type")[0])
        for s in ("analytique", "classique", "twin"):
            e, v = col(f, s, "pnl_ecart_type"), col(f, s, "var_99")
            cellule = lambda x: (  # noqa: E731
                f"{np.median(x):8.3f} [{np.percentile(x,25):7.3f} ;"
                f"{np.percentile(x,75):7.3f}]")
            print(f"{f:5d} | {s:>10} | {cellule(e):>26} | {cellule(v):>26} | "
                  f"×{np.median(e)/plancher:.2f}")
        print()

    print("=== Erreur de couverture IMPUTABLE AU MODÈLE  "
          "√(σ_total² − σ_plancher²) ===")
    print("    Si la décomposition est juste, cette quantité ne doit pas dépendre")
    print("    de la fréquence de rebalancement.\n")
    print(f"{'freq':>5} | {'classique (€)':>16} | {'twin (€)':>16} | rapport")
    rapports = {}
    for f in frequences:
        c = col(f, "classique", "erreur_imputable_au_modele")
        t = col(f, "twin", "erreur_imputable_au_modele")
        # Bootstrap apparié : les deux modèles partagent la graine du jeu.
        tirages = [
            np.median(c[i]) / max(np.median(t[i]), 1e-12)
            for i in (np.random.randint(0, len(c), len(c)) for _ in range(N_BOOTSTRAP))
        ]
        r = np.array(tirages)
        rapports[f] = (float(np.median(r)), float(np.percentile(r, 2.5)),
                       float(np.percentile(r, 97.5)))
        print(f"{f:5d} | {np.median(c):16.3f} | {np.median(t):16.3f} | "
              f"×{rapports[f][0]:.2f} IC95% [{rapports[f][1]:.2f} ; {rapports[f][2]:.2f}]")

    variation = lambda x: np.max(x) / np.min(x)  # noqa: E731
    for s in ("classique", "twin"):
        valeurs = [np.median(col(f, s, "erreur_imputable_au_modele")) for f in frequences]
        print(f"\n  {s:>10} : {' -> '.join(f'{v:.3f}' for v in valeurs)} € "
              f"(rapport max/min {variation(valeurs):.2f})")
    print("  -> une valeur quasi constante confirme que la décomposition sépare "
          "bien\n     l'erreur de discrétisation de l'erreur de modèle.")

    # --- Figure, régénérée depuis les PnL bruts -----------------------------
    # Ce fichier n'est pas versionné (15 Mo, entièrement regénérable) : sur un
    # dépôt fraîchement cloné il faut d'abord relancer l'expérience.
    chemin_brut = sortie / "exp3_pnl_brut.csv"
    if not chemin_brut.exists():
        print(f"\n{chemin_brut.name} absent : les tableaux ci-dessus sont complets,")
        print("mais la figure demande les PnL bruts. Les régénérer avec :")
        print("    python experiences/exp3_pnl_couverture.py")
        return

    bruts = defaultdict(dict)
    accumulateur = defaultdict(lambda: defaultdict(list))
    with open(chemin_brut, newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            accumulateur[int(ligne["n_pas_rebalancement"])][ligne["strategie"]].append(
                float(ligne["pnl"]))
    stats = {}
    for f, strategies in accumulateur.items():
        bruts[f] = {s: np.array(v) for s, v in strategies.items()}
        stats[f] = {
            s: {"ecart_type": float(np.std(v, ddof=1)),
                "var": -float(np.percentile(v, (1 - float(
                    cfg["exp3_pnl_couverture"]["niveau_var"])) * 100))}
            for s, v in bruts[f].items()
        }
    print("\nFIG  ->", figure_pnl_couverture(
        dict(bruts), stats, sortie / "exp3_pnl_couverture.png",
        dpi=int(cfg["sorties"]["dpi"])))


if __name__ == "__main__":
    main()
