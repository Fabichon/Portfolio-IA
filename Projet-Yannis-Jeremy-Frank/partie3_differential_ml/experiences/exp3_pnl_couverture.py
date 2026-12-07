"""
Expérience 3 — PnL d'une couverture en delta. Le test métier.

C'est le seul test qu'un desk reconnaîtrait : un modèle peut afficher une
excellente RMSE sur le prix et produire une couverture inutilisable.

CE QUI CHANGE PAR RAPPORT AUX PHASES 2 ET 3. Couvrir sur [0, T] réclame le delta
à chaque date de rebalancement, donc Δ(S_t, T−t) : un réseau fonction du seul
spot, à maturité figée, ne peut pas le fournir. Le modèle prend ici DEUX entrées,
(S₀, τ), et l'autodiff rend deux dérivées pathwise par trajectoire au lieu d'une.
La méthode, elle, ne change pas d'une ligne — c'est précisément ce qui la rend
transposable.

LES DEUX CONTRAINTES QUI RENDENT LA COMPARAISON INTERPRÉTABLE (cf. couverture.py)
  1. Les trois stratégies sont appliquées aux MÊMES trajectoires, elles-mêmes
     extraites d'une trajectoire fine commune aux trois fréquences.
  2. Le call est vendu au MÊME prix analytique Black-Scholes dans les trois cas.
     Sinon le PnL mélangerait erreur de pricing et erreur de couverture.

La stratégie « delta analytique » n'est pas un concurrent : c'est le PLANCHER.
Elle mesure l'erreur de couverture discrète irréductible, celle qui subsisterait
avec un modèle parfait. Un réseau ne peut pas faire mieux ; toute la question est
de savoir de combien il fait pire.

Lancement :  python experiences/exp3_pnl_couverture.py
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

from src import analytique
from src.config import appareil, charger_config, dossier_resultats, generateur
from src.couverture import (
    fournisseur_analytique,
    fournisseur_reseau,
    pnl_couverture,
    simuler_chemins,
    statistiques_pnl,
)
from src.entrainement import entrainer, predire
from src.figures import figure_pnl_couverture
from src.simulateur import preparer_jeu_maturite

CHAMPS_CSV = [
    "n_pas_rebalancement", "strategie", "graine", "n_trajectoires",
    "pnl_moyen", "pnl_ecart_type", "var_99", "quantile_bas", "pire_perte",
    "surcout_ecart_type_vs_analytique", "erreur_imputable_au_modele",
]


def erreur_imputable_au_modele(ecart_type: float, reference: float) -> float:
    """Part de l'erreur de couverture due au MODÈLE, et non à la discrétisation.

    L'erreur de discrétisation et l'erreur de delta sont pour l'essentiel
    indépendantes, si bien que leurs variances s'ajoutent :

        σ_modèle² ≈ σ_discrétisation² + σ_imputable²

    On isole donc la contribution du modèle par différence de variances. C'est
    cette quantité — et non l'écart-type brut — qui mesure la qualité du delta
    appris, puisqu'elle retire le plancher que même un modèle parfait subirait.
    """
    return float(np.sqrt(max(ecart_type**2 - reference**2, 0.0)))


def rmse_delta_2d(modele, normaliseur, cfg) -> dict[float, float]:
    """RMSE du delta prédit contre N(d₁), à plusieurs maturités résiduelles.

    Contrôle de bon sens avant la couverture : un modèle dont le delta est faux
    couvrira mal, et on veut pouvoir attribuer un mauvais PnL à sa cause.
    """
    ref = cfg["reference"]
    S = np.linspace(cfg["evaluation"]["S_test_min"], cfg["evaluation"]["S_test_max"], 200)
    resultats = {}
    for tau in (1.0, 0.5, 0.25, 1.0 / 12.0, 1.0 / 252.0):
        X = np.column_stack([S, np.full_like(S, tau)])
        _, gradient = predire(modele, normaliseur, X)
        exact = analytique.delta_call(S, ref["K"], tau, ref["r"], ref["sigma"])
        resultats[tau] = float(np.sqrt(np.mean((gradient[:, 0] - exact) ** 2)))
    return resultats


def main() -> None:
    cfg = charger_config()
    dispositif = appareil(cfg)
    sortie = dossier_resultats(cfg)
    exp = cfg["exp3_pnl_couverture"]
    ref = cfg["reference"]

    n_entrainement = int(exp["n_entrainement"])
    pas_liste = [int(p) for p in exp["pas_rebalancement"]]
    n_trajectoires = int(exp["n_trajectoires"])
    niveau_var = float(exp["niveau_var"])
    lam_twin = float(cfg["entrainement"]["lambda_differentiel"])
    depart = time.time()

    # --- 1. Entraînement des modèles à deux entrées, sur plusieurs graines ---
    # Une seule graine ne permettrait pas de dire si un écart de PnL tient à la
    # méthode ou au tirage du jeu d'entraînement.
    n_graines = int(exp["n_graines"])
    print(f"Entraînement des modèles (S, τ) sur {n_entrainement} trajectoires, "
          f"{n_graines} graines...")
    modeles_par_graine = []
    for j in range(n_graines):
        graine = int(cfg["graine"]) + j
        train, val = preparer_jeu_maturite(n_entrainement, j, cfg, dispositif)
        couple = {}
        for cle, lam in (("classique", 0.0), ("twin", lam_twin)):
            modele, normaliseur, hist = entrainer(
                train["X"], train["Y"], train["dYdX"], cfg,
                lambda_differentiel=lam, graine=graine,
                validation=val, dispositif=dispositif,
            )
            couple[cle] = (modele, normaliseur)
            erreurs = rmse_delta_2d(modele, normaliseur, cfg)
            print(
                f"  graine {graine} {cle:>9} : {hist['pas_jusqu_au_meilleur']:6d} pas "
                f"| RMSE delta : "
                + "  ".join(f"τ={t:.3f}:{e:.4f}" for t, e in erreurs.items())
            )
        modeles_par_graine.append(couple)

    # --- 2. Trajectoires communes -------------------------------------------
    print(f"\nSimulation de {n_trajectoires} trajectoires communes "
          f"(grille fine = ppcm{tuple(pas_liste)})...")
    gen = generateur(cfg["graine"], dispositif)
    chemins = simuler_chemins(n_trajectoires, pas_liste, cfg, gen, dispositif)

    # Prix de vente IDENTIQUE pour les trois stratégies.
    prix_vente = float(
        analytique.prix_call(ref["S0"], ref["K"], ref["T"], ref["r"], ref["sigma"])
    )
    print(f"Call vendu à {prix_vente:.4f} € (prix analytique) dans les trois cas.\n")

    # --- 3. Couverture -------------------------------------------------------
    # La stratégie analytique ne dépend pas d'une graine d'entraînement : elle
    # est calculée une fois et sert de plancher à toutes les comparaisons.
    delta_analytique = fournisseur_analytique(cfg)
    tous_pnl, toutes_stats, lignes = {}, {}, []

    for pas in pas_liste:
        pnl_ref = pnl_couverture(chemins[pas], delta_analytique, cfg, prix_vente)
        stats_ref = statistiques_pnl(pnl_ref, niveau_var)
        reference = stats_ref["ecart_type"]

        tous_pnl[pas] = {"analytique": pnl_ref}
        toutes_stats[pas] = {"analytique": stats_ref}
        lignes.append({
            "n_pas_rebalancement": pas, "strategie": "analytique", "graine": -1,
            "n_trajectoires": n_trajectoires,
            "pnl_moyen": stats_ref["moyenne"], "pnl_ecart_type": reference,
            "var_99": stats_ref["var"], "quantile_bas": stats_ref["quantile_bas"],
            "pire_perte": stats_ref["pire"],
            "surcout_ecart_type_vs_analytique": 1.0,
            "erreur_imputable_au_modele": 0.0,
        })

        resume = {cle: [] for cle in ("classique", "twin")}
        for j, couple in enumerate(modeles_par_graine):
            for cle in ("classique", "twin"):
                pnl = pnl_couverture(
                    chemins[pas], fournisseur_reseau(*couple[cle]), cfg, prix_vente
                )
                s = statistiques_pnl(pnl, niveau_var)
                imputable = erreur_imputable_au_modele(s["ecart_type"], reference)
                resume[cle].append((s, imputable))
                # Toutes les graines sont conservées : la figure met en commun
                # leurs PnL, de sorte qu'elle montre la dispersion réellement
                # attendue d'un modèle entraîné sur un jeu tiré au hasard, et
                # non la réalisation particulière d'une graine choisie.
                tous_pnl[pas].setdefault(cle, []).append(pnl)
                toutes_stats[pas][cle] = s
                lignes.append({
                    "n_pas_rebalancement": pas, "strategie": cle,
                    "graine": int(cfg["graine"]) + j,
                    "n_trajectoires": n_trajectoires,
                    "pnl_moyen": s["moyenne"], "pnl_ecart_type": s["ecart_type"],
                    "var_99": s["var"], "quantile_bas": s["quantile_bas"],
                    "pire_perte": s["pire"],
                    "surcout_ecart_type_vs_analytique": s["ecart_type"] / reference,
                    "erreur_imputable_au_modele": imputable,
                })

        print(f"--- {pas} rebalancements " + "-" * 52)
        print(f"  {'analytique':>10} | écart-type {reference:6.3f} € | VaR99 "
              f"{stats_ref['var']:6.3f} €   (plancher de discrétisation)")
        for cle in ("classique", "twin"):
            ecarts = np.array([s["ecart_type"] for s, _ in resume[cle]])
            vars99 = np.array([s["var"] for s, _ in resume[cle]])
            imput = np.array([i for _, i in resume[cle]])
            print(
                f"  {cle:>10} | écart-type {np.median(ecarts):6.3f} € "
                f"[{np.percentile(ecarts,25):5.3f} ; {np.percentile(ecarts,75):5.3f}] "
                f"| VaR99 {np.median(vars99):6.3f} € | ×{np.median(ecarts)/reference:.2f} "
                f"| imputable au modèle {np.median(imput):5.3f} €"
            )

    # --- 4. Sorties ----------------------------------------------------------
    chemin_csv = sortie / "exp3_pnl_couverture.csv"
    with open(chemin_csv, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.DictWriter(flux, fieldnames=CHAMPS_CSV)
        redacteur.writeheader()
        redacteur.writerows(lignes)
    print(f"\nCSV  -> {chemin_csv}")

    # PnL bruts, pour que les distributions soient reproductibles sans réentraîner.
    chemin_brut = sortie / "exp3_pnl_brut.csv"
    with open(chemin_brut, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.writer(flux)
        redacteur.writerow(
            ["n_pas_rebalancement", "strategie", "graine", "trajectoire", "pnl"])
        for pas in pas_liste:
            for cle, valeurs in tous_pnl[pas].items():
                blocs = valeurs if isinstance(valeurs, list) else [valeurs]
                for j, bloc in enumerate(blocs):
                    graine = -1 if cle == "analytique" else int(cfg["graine"]) + j
                    for i, v in enumerate(bloc):
                        redacteur.writerow([pas, cle, graine, i, f"{v:.6f}"])
    print(f"CSV  -> {chemin_brut}")

    pnl_figure = {
        pas: {cle: (np.concatenate(v) if isinstance(v, list) else v)
              for cle, v in strategies.items()}
        for pas, strategies in tous_pnl.items()
    }
    chemin_fig = figure_pnl_couverture(
        pnl_figure, toutes_stats, sortie / "exp3_pnl_couverture.png",
        dpi=int(cfg["sorties"]["dpi"]),
    )
    print(f"FIG  -> {chemin_fig}")
    print(f"\nTerminé en {time.time() - depart:.0f}s.")


if __name__ == "__main__":
    main()
