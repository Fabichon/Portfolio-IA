"""
Expérience 1 — efficacité de données. Production des résultats bruts.

Question : à budget de trajectoires égal, combien le twin network gagne-t-il sur
un réseau classique ? Et combien de trajectoires faut-il à celui-ci pour
l'égaler ?

PROTOCOLE, et ce qu'il neutralise.

- `n` est le BUDGET TOTAL de trajectoires simulées, validation comprise. Le jeu
  de validation coûte des trajectoires lui aussi ; ne pas les compter offrirait
  des données gratuites.
- Les deux modèles voient EXACTEMENT le même jeu de données, partent des mêmes
  poids initiaux, reçoivent les batches dans le même ordre et sont sélectionnés
  par le même critère de validation. Seul λ diffère.
- CONCESSION EXPLICITE : ce critère de sélection est la loss composite, donc la
  baseline bénéficie des labels différentiels POUR LA SÉLECTION DE MODÈLE,
  jamais pour l'entraînement. La comparaison en est rendue conservatrice.
- Le budget de calcul n'est pas fixé : il est décidé par arrêt anticipé et
  compté en PAS DE GRADIENT. Un run de contrôle rejoue la baseline sans arrêt
  anticipé, au plafond de pas.
- 5 graines par point.

Ce script écrit `resultats/exp1_efficacite_donnees.csv` et la figure à trois
panneaux. Les tableaux, ajustements et intervalles de confiance sont produits
par `analyse_exp1.py`, qui relit ce CSV — de sorte qu'on puisse ré-analyser
sans réentraîner.

Lancement :  python experiences/exp1_efficacite_donnees.py
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import appareil, charger_config, dossier_resultats
from src.entrainement import entrainer
from src.evaluation import erreurs_modele, grille_test, verite_terrain
from src.figures import figure_trois_panneaux
from src.simulateur import preparer_jeu

# Les deux colonnes suffixées `_diagnostic_oracle` retirent un décalage estimé
# sur la grille de test, donc à partir de la vérité terrain. Ce sont des
# diagnostics de mécanisme, PAS des mesures de performance atteignable, et elles
# ne doivent jamais être mises en regard de `rmse_prix`.
CHAMPS_CSV = [
    "n_budget", "graine", "modele", "lambda", "n_entrainement", "n_validation",
    "rmse_prix", "rmse_delta", "rmse_gamma",
    "fraction_gamma_negatif", "gamma_min",
    "biais_prix_diagnostic_oracle", "rmse_prix_forme_diagnostic_oracle",
    "pas_effectues", "pas_jusqu_au_meilleur", "arret_anticipe_declenche",
]


def main() -> None:
    cfg = charger_config()
    dispositif = appareil(cfg)
    sortie = dossier_resultats(cfg)
    exp = cfg["exp1_efficacite_donnees"]

    tailles = list(exp["tailles"])
    n_graines = int(exp["n_graines"])
    lam_twin = float(cfg["entrainement"]["lambda_differentiel"])

    S = grille_test(cfg)
    exact = verite_terrain(cfg, S)

    modeles = [("classique", 0.0, True), ("twin", lam_twin, True)]
    if bool(exp.get("controle_budget_max", False)):
        modeles.append(("controle", 0.0, False))

    lignes: list[dict] = []
    depart = time.time()

    for n in tailles:
        resume = {}
        for j in range(n_graines):
            graine = int(cfg["graine"]) + j
            # Point d'entrée unique et partagé avec exporter_dataset.py : les
            # deux modèles d'un même point voient rigoureusement le même jeu.
            train, val = preparer_jeu(n, j, cfg, dispositif)

            for cle, lam, arret in modeles:
                modele, normaliseur, hist = entrainer(
                    train["S0"], train["Y"], train["dYdS0"], cfg,
                    lambda_differentiel=lam, graine=graine, validation=val,
                    arret_anticipe=arret, dispositif=dispositif,
                )
                err = erreurs_modele(modele, normaliseur, cfg, S, exact)
                resume.setdefault(cle, []).append(err)
                lignes.append({
                    "n_budget": n, "graine": graine, "modele": cle, "lambda": lam,
                    "n_entrainement": hist["n_entrainement"],
                    "n_validation": hist["n_validation"],
                    "rmse_prix": err["rmse_prix"],
                    "rmse_delta": err["rmse_delta"],
                    "rmse_gamma": err["rmse_gamma"],
                    "fraction_gamma_negatif": err["fraction_gamma_negatif"],
                    "gamma_min": err["gamma_min"],
                    "biais_prix_diagnostic_oracle": err["biais_prix"],
                    "rmse_prix_forme_diagnostic_oracle": err["rmse_prix_forme"],
                    "pas_effectues": hist["pas_effectues"],
                    "pas_jusqu_au_meilleur": hist["pas_jusqu_au_meilleur"],
                    "arret_anticipe_declenche": hist["arret_anticipe_declenche"],
                })

        med = lambda cle, c: np.median([e[c] for e in resume[cle]])  # noqa: E731
        print(
            f"n = {n:6d} | delta : classique {med('classique','rmse_delta'):.4f} "
            f"vs twin {med('twin','rmse_delta'):.4f}  |  gamma<0 : "
            f"{med('classique','fraction_gamma_negatif'):.1%} vs "
            f"{med('twin','fraction_gamma_negatif'):.1%}  |  prix : "
            f"{med('classique','rmse_prix'):.3f} € vs {med('twin','rmse_prix'):.3f} €"
            f"   [{time.time() - depart:5.0f}s]"
        )

    chemin_csv = sortie / "exp1_efficacite_donnees.csv"
    with open(chemin_csv, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.DictWriter(flux, fieldnames=CHAMPS_CSV)
        redacteur.writeheader()
        redacteur.writerows(lignes)
    print(f"\nCSV  -> {chemin_csv}")

    # --- Figure à trois panneaux, sur un jeu de démonstration ----------------
    n_demo = int(exp["n_demo"])
    train, val = preparer_jeu(n_demo, 0, cfg, dispositif)
    predictions = {}
    for cle, lam in (("classique", 0.0), ("twin", lam_twin)):
        modele, normaliseur, _ = entrainer(
            train["S0"], train["Y"], train["dYdS0"], cfg, lambda_differentiel=lam,
            graine=int(cfg["graine"]), validation=val, dispositif=dispositif,
        )
        err = erreurs_modele(modele, normaliseur, cfg, S, exact)
        predictions[cle] = (err["prix"], err["delta"], err["gamma"])

    S0_demo = np.concatenate([
        train["S0"].cpu().numpy().ravel(), val["S0"].cpu().numpy().ravel()])
    Y_demo = np.concatenate([
        train["Y"].cpu().numpy().ravel(), val["Y"].cpu().numpy().ravel()])

    # Matrices (len(tailles), n_graines) reconstruites depuis les lignes du CSV,
    # pour le troisième panneau.
    matrices = {
        cle: {
            grandeur: np.array([
                [l[grandeur] for l in lignes
                 if l["n_budget"] == n and l["modele"] == cle]
                for n in tailles
            ])
            for grandeur in ("rmse_prix", "rmse_delta")
        }
        for cle, _, _ in modeles
    }
    chemin = figure_trois_panneaux(
        S, exact, (S0_demo, Y_demo), predictions, tailles, matrices,
        sortie / "exp1_trois_panneaux.png", n_demo=n_demo,
        dpi=int(cfg["sorties"]["dpi"]),
    )
    print(f"FIG  -> {chemin}")
    print(f"\nTerminé en {time.time() - depart:.0f}s. "
          f"Analyse : python experiences/analyse_exp1.py")


if __name__ == "__main__":
    main()
