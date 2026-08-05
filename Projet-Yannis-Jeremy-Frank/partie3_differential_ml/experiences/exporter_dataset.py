"""
Export du jeu de données de la partie 3, pour partage avec le reste du groupe.

IMPORTANT — pourquoi ce script existe. Le projet ne stocke aucun dataset : tout
est régénéré à la volée depuis la graine unique du `config.yaml`, ce qui rend les
runs reproductibles au bit près et évite qu'un fichier se désynchronise du code.
Ce script matérialise ces tirages dans des fichiers plats, uniquement pour les
échanger avec les parties 1 et 2.

Il passe par `simulateur.preparer_jeu`, le même point d'entrée que les scripts
d'expérience : le fichier exporté contient donc exactement les trajectoires sur
lesquelles les modèles ont été entraînés, et non une seconde génération qui
finirait par en différer.

Deux fichiers sont produits dans `resultats/` :

1. `dataset_partie3_trajectoires.csv` — les données d'apprentissage
   n_budget, graine, sous_ensemble, S0, payoff_actualise, delta_pathwise
   Chaque ligne est UNE trajectoire Monte Carlo. `payoff_actualise` est un
   estimateur non biaisé mais très bruité du prix ; `delta_pathwise` est sa
   dérivée par rapport à S0, obtenue par autodiff à travers le simulateur.
   Ces labels ne sont PAS des prix Black-Scholes : le nuage est très dispersé,
   c'est voulu (cf. README).

2. `dataset_partie3_reference_bs.csv` — la vérité terrain analytique
   S, prix, delta, vega, gamma sur la grille d'évaluation commune.
   C'est le fichier à utiliser pour comparer les trois parties du projet.

Lancement :  python experiences/exporter_dataset.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src import analytique
from src.config import appareil, charger_config, dossier_resultats
from src.evaluation import grille_test
from src.simulateur import preparer_jeu


def exporter_trajectoires(cfg, dispositif, chemin: Path) -> int:
    """Écrit toutes les trajectoires de l'expérience 1. Retourne le nb de lignes."""
    exp = cfg["exp1_efficacite_donnees"]
    n_lignes = 0
    with open(chemin, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.writer(flux)
        redacteur.writerow(
            ["n_budget", "graine", "sous_ensemble", "S0",
             "payoff_actualise", "delta_pathwise"]
        )
        for n in exp["tailles"]:
            for j in range(int(exp["n_graines"])):
                graine = int(cfg["graine"]) + j
                train, validation = preparer_jeu(n, j, cfg, dispositif)
                for nom, jeu in (("entrainement", train), ("validation", validation)):
                    S0 = jeu["S0"].cpu().numpy().ravel()
                    Y = jeu["Y"].cpu().numpy().ravel()
                    D = jeu["dYdS0"].cpu().numpy().ravel()
                    for s, y, d in zip(S0, Y, D):
                        redacteur.writerow(
                            [n, graine, nom, f"{s:.6f}", f"{y:.6f}", f"{d:.6f}"]
                        )
                        n_lignes += 1
    return n_lignes


def exporter_reference(cfg, chemin: Path) -> int:
    """Écrit la vérité terrain Black-Scholes sur la grille d'évaluation."""
    ref = cfg["reference"]
    S = grille_test(cfg)
    args = (S, ref["K"], ref["T"], ref["r"], ref["sigma"])
    colonnes = {
        "prix": analytique.prix_call(*args),
        "delta": analytique.delta_call(*args),
        "vega": analytique.vega_call(*args),
        "gamma": analytique.gamma_call(*args),
    }
    with open(chemin, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.writer(flux)
        redacteur.writerow(["S", "prix", "delta", "vega", "gamma"])
        for i, s in enumerate(S):
            redacteur.writerow(
                [f"{s:.6f}"] + [f"{colonnes[c][i]:.8f}" for c in colonnes]
            )
    return len(S)


def main() -> None:
    cfg = charger_config()
    dispositif = appareil(cfg)
    sortie = dossier_resultats(cfg)
    ref = cfg["reference"]

    chemin_traj = sortie / "dataset_partie3_trajectoires.csv"
    n = exporter_trajectoires(cfg, dispositif, chemin_traj)
    print(f"{n:7d} trajectoires -> {chemin_traj}")

    chemin_ref = sortie / "dataset_partie3_reference_bs.csv"
    m = exporter_reference(cfg, chemin_ref)
    print(f"{m:7d} points de grille -> {chemin_ref}")

    print(
        f"\nParamètres communs : K = {ref['K']}, T = {ref['T']}, r = {ref['r']}, "
        f"sigma = {ref['sigma']}\n"
        f"Domaine d'échantillonnage : S0 ~ U[{cfg['echantillonnage']['S_min']}, "
        f"{cfg['echantillonnage']['S_max']}]\n"
        f"Grille d'évaluation : [{cfg['evaluation']['S_test_min']}, "
        f"{cfg['evaluation']['S_test_max']}], "
        f"{cfg['evaluation']['n_points_test']} points\n"
        f"Graine : {cfg['graine']}"
    )


if __name__ == "__main__":
    main()
