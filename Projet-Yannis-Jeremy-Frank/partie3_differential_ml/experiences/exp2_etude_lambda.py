"""
Expérience 2 — étude de la pondération λ.

Balayage de λ à budget de trajectoires fixé. λ = 0 redonne le réseau classique,
λ → ∞ ignore le prix pour ne plus contraindre que la pente.

HYPOTHÈSE TESTÉE, POSÉE AVANT DE VOIR LES RÉSULTATS.

Le diagnostic de la phase 2 a établi que l'erreur de prix du twin network est
essentiellement un DÉCALAGE VERTICAL : le terme différentiel contraint la pente
∂V/∂S, tandis que la constante d'intégration n'est vue que par le terme de
valeur, noyé dans le bruit des payoffs. Si cette explication est la bonne, alors
augmenter λ doit produire trois effets DISTINCTS et prévisibles :

  1. `biais_prix`       se dégrade      (on pèse de moins en moins sur le niveau)
  2. `rmse_prix_forme`  stable ou mieux (la forme, elle, est contrainte par ∇V)
  3. `rmse_delta`       s'améliore puis plafonne

Si les trois courbes se comportent ainsi, le diagnostic cesse d'être une
explication a posteriori pour devenir une PRÉDICTION VÉRIFIÉE. C'est un
changement de statut important pour la soutenance.

Hypothèse secondaire : `fraction_gamma_negatif` devrait s'effondrer bien avant
que `rmse_delta` ne bouge — λ achèterait alors de la cohérence financière avant
d'acheter de la précision.

DEUX CONTRÔLES OBLIGATOIRES.

- λ = 0 doit reproduire EXACTEMENT la baseline de l'expérience 1 (même jeu,
  mêmes poids, même graine). Sinon il existe une différence de code non
  documentée entre les deux chemins d'entraînement, et il faut la trouver avant
  d'aller plus loin. Le contrôle est automatique et bloquant.
- `fraction_gamma_negatif` est incluse dans le balayage.

Lancement :  python experiences/exp2_etude_lambda.py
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
from src.figures import figure_etude_lambda
from src.simulateur import preparer_jeu

CHAMPS_CSV = [
    "lambda", "graine", "n_budget", "n_entrainement", "n_validation",
    "rmse_prix", "rmse_delta", "rmse_gamma",
    "fraction_gamma_negatif", "gamma_min",
    "biais_prix_diagnostic_oracle", "rmse_prix_forme_diagnostic_oracle",
    "pas_jusqu_au_meilleur",
]
TOLERANCE_CONTROLE = 1e-12


def controler_lambda_zero(lignes, sortie: Path, taille: int) -> None:
    """Vérifie que λ = 0 reproduit à l'identique la baseline de l'expérience 1.

    Contrôle BLOQUANT : un écart signalerait deux chemins d'entraînement
    divergents, ce qui invaliderait toute comparaison entre les deux
    expériences.
    """
    chemin = sortie / "exp1_efficacite_donnees.csv"
    if not chemin.exists():
        print("  [contrôle λ=0] exp1 absent, contrôle ignoré.")
        return

    reference = {}
    with open(chemin, newline="", encoding="utf-8") as flux:
        for l in csv.DictReader(flux):
            if int(l["n_budget"]) == taille and l["modele"] == "classique":
                reference[int(l["graine"])] = l
    if not reference:
        print(f"  [contrôle λ=0] pas de baseline exp1 à n = {taille}, ignoré.")
        return

    ecart_max = 0.0
    for ligne in lignes:
        if float(ligne["lambda"]) != 0.0:
            continue
        ref = reference.get(int(ligne["graine"]))
        if ref is None:
            continue
        for colonne in ("rmse_prix", "rmse_delta", "fraction_gamma_negatif"):
            ecart_max = max(ecart_max, abs(float(ligne[colonne]) - float(ref[colonne])))

    print(f"  [contrôle λ=0] écart max vs baseline exp1 : {ecart_max:.3e}")
    if ecart_max > TOLERANCE_CONTROLE:
        raise AssertionError(
            f"λ = 0 ne reproduit PAS la baseline de l'expérience 1 "
            f"(écart {ecart_max:.3e} > {TOLERANCE_CONTROLE:.0e}). Il existe une "
            f"différence de code non documentée entre les deux chemins "
            f"d'entraînement : la trouver avant d'aller plus loin."
        )


def main() -> None:
    cfg = charger_config()
    dispositif = appareil(cfg)
    sortie = dossier_resultats(cfg)
    exp = cfg["exp2_etude_lambda"]

    lambdas = list(exp["lambdas"])
    n_graines = int(exp["n_graines"])
    taille = int(exp["taille_dataset"])

    S = grille_test(cfg)
    exact = verite_terrain(cfg, S)

    grandeurs = ("biais_prix", "rmse_prix_forme", "rmse_delta",
                 "fraction_gamma_negatif", "rmse_prix")
    matrices = {g: np.full((len(lambdas), n_graines), np.nan) for g in grandeurs}
    lignes: list[dict] = []
    depart = time.time()

    for i, lam in enumerate(lambdas):
        for j in range(n_graines):
            graine = int(cfg["graine"]) + j
            # Même jeu, même indexation que l'expérience 1 : c'est ce qui rend le
            # contrôle λ = 0 possible.
            train, val = preparer_jeu(taille, j, cfg, dispositif)
            modele, normaliseur, hist = entrainer(
                train["S0"], train["Y"], train["dYdS0"], cfg,
                lambda_differentiel=lam, graine=graine, validation=val,
                dispositif=dispositif,
            )
            err = erreurs_modele(modele, normaliseur, cfg, S, exact)

            matrices["biais_prix"][i, j] = abs(err["biais_prix"])
            for g in ("rmse_prix_forme", "rmse_delta", "fraction_gamma_negatif",
                      "rmse_prix"):
                matrices[g][i, j] = err[g]

            lignes.append({
                "lambda": lam, "graine": graine, "n_budget": taille,
                "n_entrainement": hist["n_entrainement"],
                "n_validation": hist["n_validation"],
                "rmse_prix": err["rmse_prix"], "rmse_delta": err["rmse_delta"],
                "rmse_gamma": err["rmse_gamma"],
                "fraction_gamma_negatif": err["fraction_gamma_negatif"],
                "gamma_min": err["gamma_min"],
                "biais_prix_diagnostic_oracle": err["biais_prix"],
                "rmse_prix_forme_diagnostic_oracle": err["rmse_prix_forme"],
                "pas_jusqu_au_meilleur": hist["pas_jusqu_au_meilleur"],
            })

        med = lambda g: np.nanmedian(matrices[g][i])  # noqa: E731
        print(
            f"λ = {lam:5.1f} | |biais| {med('biais_prix'):6.3f} € | forme "
            f"{med('rmse_prix_forme'):6.3f} € | delta {med('rmse_delta'):7.4f} | "
            f"Γ<0 {med('fraction_gamma_negatif'):6.1%} | prix "
            f"{med('rmse_prix'):6.3f} €   [{time.time() - depart:4.0f}s]"
        )

    chemin_csv = sortie / "exp2_etude_lambda.csv"
    with open(chemin_csv, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.DictWriter(flux, fieldnames=CHAMPS_CSV)
        redacteur.writeheader()
        redacteur.writerows(lignes)
    print(f"\nCSV  -> {chemin_csv}")

    controler_lambda_zero(lignes, sortie, taille)

    chemin_fig = figure_etude_lambda(
        lambdas, matrices, sortie / "exp2_etude_lambda.png",
        taille_dataset=taille, dpi=int(cfg["sorties"]["dpi"]),
    )
    print(f"FIG  -> {chemin_fig}")
    print(f"\nTerminé en {time.time() - depart:.0f}s.")


if __name__ == "__main__":
    main()
