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

CE QUE CE SCRIPT N'EXPORTE PAS, ET POURQUOI. La vérité terrain analytique sur le
domaine à cinq paramètres est produite par le générateur commun du groupe
(`../donnees_communes/generateur_crank_nicolson.py`), qui livre le prix, les cinq
dérivées et le gamma. Deux fichiers prétendant à la même chose sur le même
domaine finiraient par diverger — c'est précisément le mode de panne que le
protocole commun existe pour empêcher. Ce script n'exporte donc que ce qui est
PROPRE à la partie 3 : des labels Monte Carlo bruités et leurs dérivées pathwise.

Trois fichiers sont produits dans `resultats/` :

1. `dataset_partie3_trajectoires.csv` — les données d'apprentissage, 1 entrée
   n_budget, graine, sous_ensemble, S0, payoff_actualise, delta_pathwise
   Chaque ligne est UNE trajectoire Monte Carlo. `payoff_actualise` est un
   estimateur non biaisé mais très bruité du prix ; `delta_pathwise` est sa
   dérivée par rapport à S0, obtenue par autodiff à travers le simulateur.
   Ces labels ne sont PAS des prix Black-Scholes : le nuage est très dispersé,
   c'est voulu (cf. README).

2. `dataset_partie3_reference_bs.csv` — la vérité terrain analytique, 1 entrée
   S, prix, delta, vega, gamma sur la grille d'évaluation commune.

3. `dataset_partie3_parametres_5d.csv` — les données différentielles, 5 entrées
   S, K, T, r, sigma, labels BRUITÉS (une trajectoire chacun) et cinq dérivées
   pathwise. C'est le régime de la phase 5 ; il n'a d'intérêt que pour
   reproduire la partie 3 elle-même.

Lancement :  python experiences/exporter_dataset.py
             python experiences/exporter_dataset.py --seulement-5d
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src import analytique
from src.config import appareil, charger_config, dossier_resultats, generateur
from src.dimension import PARAMETRES, generer_donnees_parametres
from src.evaluation import grille_test
from src.simulateur import preparer_jeu, separer_entrainement_validation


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


def exporter_parametres_5d(cfg, dispositif, chemin: Path) -> int:
    """Jeu DIFFÉRENTIEL à cinq paramètres : labels bruités, cinq dérivées.

    Un seul budget et une seule graine (cf. `config.yaml`, section `export`) :
    le jeu complet de la phase 5 pèserait une centaine de mégaoctets pour la
    même information. Le tirage reproduit celui de `exp4_dimension` — même
    générateur, même découpe — donc ce fichier contient bien des lignes sur
    lesquelles les modèles rapportés ont été entraînés.
    """
    par = cfg["export"]
    n = int(par["budget_trajectoires_5d"])
    indice = int(par["graine_trajectoires_5d"])
    graine = int(cfg["graine"]) + indice

    gen = generateur(1000 * (indice + 1) + n, dispositif)
    donnees = generer_donnees_parametres(n, cfg, generateur=gen, dispositif=dispositif)
    fraction = float(cfg["entrainement"]["fraction_validation"])
    train, validation = separer_entrainement_validation(donnees, fraction, gen)

    n_lignes = 0
    with open(chemin, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.writer(flux)
        redacteur.writerow(
            ["n_budget", "graine", "sous_ensemble", *PARAMETRES,
             "payoff_actualise", *[f"dY_d{c}" for c in PARAMETRES]]
        )
        for nom, jeu in (("entrainement", train), ("validation", validation)):
            X = jeu["X"].cpu().numpy()
            Y = jeu["Y"].cpu().numpy().ravel()
            D = jeu["dYdX"].cpu().numpy()
            for i in range(X.shape[0]):
                redacteur.writerow(
                    [n, graine, nom]
                    + [f"{v:.6f}" for v in X[i]]
                    + [f"{Y[i]:.6f}"]
                    + [f"{v:.6f}" for v in D[i]]
                )
                n_lignes += 1
    return n_lignes


def main() -> None:
    cfg = charger_config()
    dispositif = appareil(cfg)
    sortie = dossier_resultats(cfg)
    ref = cfg["reference"]
    # Les fichiers 1D sont les plus longs à écrire (490 000 lignes) ; ce drapeau
    # sert quand on ne retouche que la partie à cinq paramètres.
    seulement_5d = "--seulement-5d" in sys.argv

    if not seulement_5d:
        chemin_traj = sortie / "dataset_partie3_trajectoires.csv"
        n = exporter_trajectoires(cfg, dispositif, chemin_traj)
        print(f"{n:7d} trajectoires        -> {chemin_traj.name}")

        chemin_ref = sortie / "dataset_partie3_reference_bs.csv"
        m = exporter_reference(cfg, chemin_ref)
        print(f"{m:7d} points de grille    -> {chemin_ref.name}")

    chemin_par5 = sortie / "dataset_partie3_parametres_5d.csv"
    n5 = exporter_parametres_5d(cfg, dispositif, chemin_par5)
    print(f"{n5:7d} trajectoires 5D     -> {chemin_par5.name}")

    bornes = cfg["dimension"]["parametres"]
    # On parcourt les clés du YAML et non `PARAMETRES` : le domaine est déclaré
    # en (S, moneyness, ...) alors que le modèle prend (S, K, ...) en entrée.
    domaine = "  ".join(f"{c} ∈ [{bas}, {haut}]" for c, (bas, haut) in bornes.items())
    print(
        f"\nJeux à UNE entrée — paramètres figés : K = {ref['K']}, T = {ref['T']}, "
        f"r = {ref['r']}, sigma = {ref['sigma']}\n"
        f"  domaine       : S0 ~ U[{cfg['echantillonnage']['S_min']}, "
        f"{cfg['echantillonnage']['S_max']}]\n"
        f"  grille de test: [{cfg['evaluation']['S_test_min']}, "
        f"{cfg['evaluation']['S_test_max']}], "
        f"{cfg['evaluation']['n_points_test']} points\n"
        f"\nJeux à CINQ entrées — domaine commun :\n  {domaine}\n"
        f"\nGraine : {cfg['graine']}"
    )


if __name__ == "__main__":
    main()
