"""
Mesurer un résultat pour le tableau de la partie 4.

Le tableau final compare trois méthodes. Il ne veut rien dire si les trois ne
sont pas mesurées de la même façon, sur les mêmes lignes, contre la même vérité.
Ce script impose les trois, pour que personne n'ait à se fier à la parole des
autres :

  * les mêmes lignes    — les 2 000 lignes marquées `test`, ni plus ni moins ;
  * la même vérité      — `prix_bs_exact`, la formule fermée ;
  * la même métrique    — RMSE en euros, avec son intervalle de confiance.

L'intervalle de confiance n'est pas un ornement. Avec 2 000 points de test, un
RMSE n'est connu qu'à ±6 % près. Deux méthodes dont les intervalles se
chevauchent ne sont PAS départageables, et l'écrire « 1,13 contre 1,08 » sans le
dire serait une conclusion que la mesure ne porte pas.

CE QU'IL FAUT FOURNIR — un CSV avec :

    id,prix_predit
    3,12.4471
    7,0.8832
    ...

Une colonne `delta_predit` peut être ajoutée ; elle sera mesurée aussi. Les `id`
sont ceux du fichier commun : ne les réindexez pas, ne les triez pas, le script
fait la jointure lui-même.

Lancement :  python mesurer_resultat.py mes_predictions.csv --nom "Régression degré 2"
             python mesurer_resultat.py --exemple      (fabrique un CSV de démonstration)
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent
BASE = DOSSIER / "donnees_communes.db"
TABLE = "options_aleatoires"
N_BOOTSTRAP = 10000
GRAINE_BOOTSTRAP = 0


def charger_verite() -> pd.DataFrame:
    if not BASE.exists():
        raise SystemExit(
            f"Base absente : {BASE}\n"
            "La reconstruire :  python generateur_crank_nicolson.py"
        )
    with sqlite3.connect(BASE) as connexion:
        verite = pd.read_sql(
            f"SELECT id, prix_bs_exact, delta FROM {TABLE} "
            "WHERE sous_ensemble = 'test'",
            connexion,
        )
    return verite


def controler(predictions: pd.DataFrame, verite: pd.DataFrame) -> None:
    """Refuser de mesurer plutôt que de mesurer faux.

    Chacune de ces erreurs produirait un chiffre d'apparence normale : une
    prédiction sur les lignes d'entraînement donne un RMSE flatteur, une
    couverture partielle un RMSE calculé sur un sous-ensemble arbitraire.
    """
    if "id" not in predictions.columns or "prix_predit" not in predictions.columns:
        raise SystemExit(
            "Colonnes attendues : `id` et `prix_predit`.\n"
            f"Trouvé : {list(predictions.columns)}"
        )

    attendus, fournis = set(verite.id), set(predictions.id)
    if predictions.id.duplicated().any():
        n = int(predictions.id.duplicated().sum())
        raise SystemExit(f"{n} `id` en double dans vos prédictions.")

    intrus = fournis - attendus
    if intrus:
        raise SystemExit(
            f"{len(intrus)} `id` ne sont pas dans le jeu de test "
            f"(exemples : {sorted(intrus)[:5]}).\n"
            "Vous avez probablement prédit sur les lignes d'entraînement : le "
            "RMSE serait flatteur et incomparable."
        )
    manquants = attendus - fournis
    if manquants:
        raise SystemExit(
            f"{len(manquants)} lignes de test sur {len(attendus)} n'ont pas de "
            f"prédiction (exemples : {sorted(manquants)[:5]}).\n"
            "Il faut les 2 000, sinon le RMSE porte sur un sous-ensemble choisi."
        )

    if not np.isfinite(predictions.prix_predit).all():
        n = int((~np.isfinite(predictions.prix_predit)).sum())
        raise SystemExit(f"{n} prédictions valent NaN ou l'infini.")


def mesurer(erreurs: np.ndarray, rng: np.random.Generator) -> dict:
    """RMSE et son intervalle de confiance, par bootstrap sur les erreurs."""
    carres = erreurs**2
    tirages = np.sqrt(rng.choice(carres, (N_BOOTSTRAP, len(carres))).mean(axis=1))
    bas, haut = np.percentile(tirages, [2.5, 97.5])
    return {
        "rmse": float(np.sqrt(carres.mean())),
        "ic_bas": float(bas),
        "ic_haut": float(haut),
        "mae": float(np.abs(erreurs).mean()),
        "max": float(np.abs(erreurs).max()),
    }


def ecrire_exemple() -> None:
    """Un CSV de démonstration, pour que chacun vérifie le format sans deviner."""
    from itertools import combinations_with_replacement

    with sqlite3.connect(BASE) as connexion:
        tout = pd.read_sql(f"SELECT * FROM {TABLE}", connexion)
    features = ["s_0", "k", "t", "r", "sigma"]

    def design(X):
        colonnes = [np.ones(len(X))]
        for degre in (1, 2):
            for combi in combinations_with_replacement(range(X.shape[1]), degre):
                terme = np.ones(len(X))
                for j in combi:
                    terme = terme * X[:, j]
                colonnes.append(terme)
        return np.column_stack(colonnes)

    entrainement = tout[tout.sous_ensemble == "entrainement"]
    test = tout[tout.sous_ensemble == "test"]
    beta, *_ = np.linalg.lstsq(
        design(entrainement[features].to_numpy()),
        entrainement["prix_crank_nicolson"].to_numpy(),
        rcond=None,
    )
    sortie = DOSSIER / "exemple_predictions.csv"
    pd.DataFrame({
        "id": test.id.to_numpy(),
        "prix_predit": design(test[features].to_numpy()) @ beta,
    }).to_csv(sortie, index=False)
    print(f"Écrit : {sortie.name}  ({len(test)} lignes)")
    print("C'est le format attendu. Essayez :")
    print(f"    python mesurer_resultat.py {sortie.name} --nom \"Régression degré 2\"")


def main() -> None:
    analyseur = argparse.ArgumentParser(
        description="Mesurer un résultat pour le tableau de la partie 4"
    )
    analyseur.add_argument("predictions", nargs="?", help="CSV : id, prix_predit")
    analyseur.add_argument("--nom", default="ma méthode", help="nom pour le tableau")
    analyseur.add_argument("--exemple", action="store_true",
                           help="fabriquer un CSV de démonstration et sortir")
    args = analyseur.parse_args()

    if args.exemple:
        ecrire_exemple()
        return
    if not args.predictions:
        analyseur.error("donnez un CSV de prédictions, ou --exemple")

    verite = charger_verite()
    predictions = pd.read_csv(args.predictions)
    controler(predictions, verite)

    fusion = verite.merge(predictions, on="id", validate="one_to_one")
    rng = np.random.default_rng(GRAINE_BOOTSTRAP)
    prix = mesurer(fusion.prix_predit.to_numpy() - fusion.prix_bs_exact.to_numpy(), rng)

    print(f"\n{args.nom}   —   {len(fusion)} lignes de test")
    print("=" * 62)
    print(f"  RMSE prix      {prix['rmse']:8.4f} €   "
          f"IC 95 % [{prix['ic_bas']:.4f} ; {prix['ic_haut']:.4f}]")
    print(f"  erreur moyenne {prix['mae']:8.4f} €")
    print(f"  erreur maximale{prix['max']:8.4f} €")

    ligne_delta = ""
    if "delta_predit" in predictions.columns:
        delta = mesurer(fusion.delta_predit.to_numpy() - fusion.delta.to_numpy(), rng)
        print(f"  RMSE delta     {delta['rmse']:8.4f}     "
              f"IC 95 % [{delta['ic_bas']:.4f} ; {delta['ic_haut']:.4f}]")
        ligne_delta = f" {delta['rmse']:.4f} |"
    else:
        ligne_delta = " — |"

    print("\nVotre ligne du tableau, à coller telle quelle :\n")
    print(f"| {args.nom} | {prix['rmse']:.4f} | "
          f"[{prix['ic_bas']:.4f} ; {prix['ic_haut']:.4f}] |{ligne_delta}"
          f" {prix['max']:.4f} |")
    print("\nDeux méthodes dont les intervalles se chevauchent ne sont pas")
    print("départageables : il faut alors l'écrire, pas trancher.")


if __name__ == "__main__":
    main()
