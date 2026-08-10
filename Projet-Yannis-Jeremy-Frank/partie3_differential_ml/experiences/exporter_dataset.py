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

Quatre fichiers sont produits dans `resultats/`. Les deux premiers ne font
varier que le spot (K, T, r, sigma figés au cas de référence) ; les deux
suivants font varier les CINQ paramètres, ce que réclament les parties 1 et 2
pour comparer une régression linéaire à sa version polynomiale.

1. `dataset_partie3_trajectoires.csv` — les données d'apprentissage, 1 entrée
   n_budget, graine, sous_ensemble, S0, payoff_actualise, delta_pathwise
   Chaque ligne est UNE trajectoire Monte Carlo. `payoff_actualise` est un
   estimateur non biaisé mais très bruité du prix ; `delta_pathwise` est sa
   dérivée par rapport à S0, obtenue par autodiff à travers le simulateur.
   Ces labels ne sont PAS des prix Black-Scholes : le nuage est très dispersé,
   c'est voulu (cf. README).

2. `dataset_partie3_reference_bs.csv` — la vérité terrain analytique, 1 entrée
   S, prix, delta, vega, gamma sur la grille d'évaluation commune.

3. `dataset_partie3_reference_5d.csv` — vérité terrain analytique, 5 entrées
   sous_ensemble, S, K, T, r, sigma, prix, et les cinq dérivées + gamma.
   Labels PROPRES (formule fermée). C'est LE fichier des parties 1 et 2 : on y
   apprend `prix` à partir de `(S, K, T, r, sigma)`, et la colonne
   `sous_ensemble` fait que les trois parties mesurent sur les mêmes points.

4. `dataset_partie3_parametres_5d.csv` — les données différentielles, 5 entrées
   Mêmes colonnes d'entrée, mais labels BRUITÉS (une trajectoire chacun) et
   cinq dérivées pathwise. C'est le régime de la phase 5 ; il n'a d'intérêt
   que pour reproduire la partie 3 elle-même.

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

import numpy as np
import torch

from src import analytique
from src.config import appareil, charger_config, dossier_resultats, generateur
from src.dimension import PARAMETRES, generer_donnees_parametres
from src.evaluation import grille_test
from src.simulateur import preparer_jeu, separer_entrainement_validation

# Noms de colonnes des cinq dérivées premières, dans l'ordre canonique
# PARAMETRES = (S, K, T, r, sigma). Cet ordre est celui du modèle : le
# permuter donnerait des résultats faux mais plausibles.
NOMS_DERIVEES = ("delta", "dV_dK", "dV_dT", "rho", "vega")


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


def _tirage_uniforme_5d(cfg, n: int, gen) -> np.ndarray:
    """Tire `n` points uniformes dans le pavé des cinq paramètres. Forme (n, 5).

    Mêmes bornes que la phase 5 (`config.yaml`, section `dimension.parametres`)
    et même ordre de colonnes : les fichiers partagés décrivent donc exactement
    le domaine sur lequel la partie 3 a été mesurée.
    """
    bornes = cfg["dimension"]["parametres"]
    colonnes = []
    for cle in PARAMETRES:
        bas, haut = bornes[cle]
        colonnes.append(bas + torch.rand(n, 1, generator=gen) * (haut - bas))
    return torch.cat(colonnes, dim=1).numpy()


def exporter_reference_5d(cfg, dispositif, chemin: Path) -> tuple[int, int]:
    """Table analytique à cinq paramètres, avec sa découpe entraînement / test.

    C'est le fichier destiné aux parties 1 et 2. Les labels sont ceux de la
    FORMULE FERMÉE, donc propres : on compare une régression linéaire à sa
    version polynomiale sans que le bruit Monte Carlo vienne s'en mêler.

    La découpe est écrite dans le fichier plutôt que laissée à chacun. Deux
    découpes différentes rendraient les RMSE des trois parties incomparables,
    et l'écart passerait pour un effet de méthode.

    Retour : (nb de lignes d'entraînement, nb de lignes de test).
    """
    par = cfg["export"]
    n = int(par["n_points_5d"])
    gen = generateur(int(cfg["graine"]) + 7777, torch.device("cpu"))

    X = _tirage_uniforme_5d(cfg, n, gen)
    args = [X[:, i] for i in range(len(PARAMETRES))]
    exact = analytique.toutes_derivees(*args)
    prix = analytique.prix_call(*args)
    gamma = analytique.gamma_call(*args)

    # Découpe tirée du même flux : elle se rejoue à l'identique.
    n_test = int(round(float(par["fraction_test"]) * n))
    permutation = torch.randperm(n, generator=gen).numpy()
    est_test = np.zeros(n, dtype=bool)
    est_test[permutation[:n_test]] = True

    with open(chemin, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.writer(flux)
        redacteur.writerow(
            ["sous_ensemble", *PARAMETRES, "prix", *NOMS_DERIVEES, "gamma"]
        )
        for i in range(n):
            redacteur.writerow(
                ["test" if est_test[i] else "entrainement"]
                + [f"{X[i, j]:.6f}" for j in range(len(PARAMETRES))]
                + [f"{prix[i]:.8f}"]
                + [f"{exact[c][i]:.8f}" for c in PARAMETRES]
                + [f"{gamma[i]:.8f}"]
            )
    return n - n_test, n_test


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

    chemin_ref5 = sortie / "dataset_partie3_reference_5d.csv"
    n_train, n_test = exporter_reference_5d(cfg, dispositif, chemin_ref5)
    print(f"{n_train + n_test:7d} points analytiques  -> {chemin_ref5.name}  "
          f"({n_train} entraînement / {n_test} test)")

    chemin_par5 = sortie / "dataset_partie3_parametres_5d.csv"
    n5 = exporter_parametres_5d(cfg, dispositif, chemin_par5)
    print(f"{n5:7d} trajectoires 5D     -> {chemin_par5.name}")

    bornes = cfg["dimension"]["parametres"]
    domaine = "  ".join(f"{c} ∈ [{bornes[c][0]}, {bornes[c][1]}]" for c in PARAMETRES)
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
