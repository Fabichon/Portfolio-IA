"""
Gabarit de soumission — produire sa ligne du tableau de la partie 4.

NE MODIFIEZ NI LES DONNÉES, NI LE DOMAINE, NI LA DÉCOUPE.

C'est le point qui compte : le jeu de test est un objet FIXE, identique pour
tout le monde. Si l'un de nous change les bornes de K ou de sigma, retire des
lignes, ou refait son propre tirage, sa colonne du tableau ne mesure plus la
même chose que les autres — et l'écart entre nos méthodes devient
indiscernable d'un écart entre nos jeux de données.

Ce que vous faites, et rien d'autre :

  1. vous lisez les 2 000 lignes marquées `test`, telles quelles ;
  2. vous donnez leurs cinq colonnes à votre modèle DÉJÀ ENTRAÎNÉ ;
  3. vous écrivez `id` et `prix_predit` dans un CSV.

Un seul bloc est à remplacer, il est signalé en majuscules.

Lancement :
    python exemple_soumission.py
    python mesurer_resultat.py ma_soumission.csv --nom "Régression degré 2"
"""

from __future__ import annotations

import sqlite3
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent

# QUELLE TABLE ? Celle sur laquelle votre modèle est entraîné.
#   options_aleatoires : les cinq paramètres varient  -> FEATURES ci-dessous
#   options_fixes      : seul le spot varie           -> FEATURES = ["s_0"]
# Les deux tables ont leurs propres `id`, et 400 d'entre eux se recouvrent en
# désignant des options DIFFÉRENTES. Se tromper de table est donc une erreur
# réelle ; mesurer_resultat.py la détecte et vous dit laquelle prendre.
TABLE = "options_aleatoires"
FEATURES = ["s_0", "k", "t", "r", "sigma"]
SORTIE = DOSSIER / "ma_soumission.csv"

# --------------------------------------------------------------------------
# 1. Lecture. Les deux sous-ensembles viennent du MÊME fichier, et la colonne
#    `sous_ensemble` décide lequel est lequel. On ne la recalcule pas.
# --------------------------------------------------------------------------
with sqlite3.connect(DOSSIER / "donnees_communes.db") as connexion:
    donnees = pd.read_sql(f"SELECT * FROM {TABLE}", connexion)

entrainement = donnees[donnees.sous_ensemble == "entrainement"]   # 8 000 lignes
test = donnees[donnees.sous_ensemble == "test"]                   # 2 000 lignes

X_tr = entrainement[FEATURES].to_numpy()
y_tr = entrainement["prix_crank_nicolson"].to_numpy()   # le label, pas le prix exact
X_te = test[FEATURES].to_numpy()

# --------------------------------------------------------------------------
# 2. ▼▼▼  REMPLACEZ CE BLOC PAR VOTRE MODÈLE  ▼▼▼
#
#    Ici : une régression polynomiale de degré 2. Chez vous : votre réseau,
#    votre régression, ce que vous voulez. La seule contrainte est de produire
#    un vecteur `prix_predit` de longueur len(X_te), dans le même ordre.
#
#    Si votre modèle est déjà entraîné et sauvegardé, sautez l'ajustement et
#    faites simplement  prix_predit = mon_modele.predict(X_te).
# --------------------------------------------------------------------------
def design(X: np.ndarray, degre: int = 2) -> np.ndarray:
    colonnes = [np.ones(len(X))]
    for k in range(1, degre + 1):
        for combinaison in combinations_with_replacement(range(X.shape[1]), k):
            terme = np.ones(len(X))
            for j in combinaison:
                terme = terme * X[:, j]
            colonnes.append(terme)
    return np.column_stack(colonnes)

beta, *_ = np.linalg.lstsq(design(X_tr), y_tr, rcond=None)
prix_predit = design(X_te) @ beta

# ▲▲▲  FIN DU BLOC À REMPLACER  ▲▲▲

# --------------------------------------------------------------------------
# 3. Écriture. L'`id` vient du fichier : ne le réindexez pas, ne triez pas.
#    C'est lui qui permet à mesurer_resultat.py de faire la jointure et de
#    vérifier que vous avez bien couvert les 2 000 lignes, ni plus ni moins.
# --------------------------------------------------------------------------
pd.DataFrame({"id": test.id.to_numpy(), "prix_predit": prix_predit}).to_csv(
    SORTIE, index=False
)

print(f"Écrit : {SORTIE.name}  ({len(test)} lignes)")
print("Mesurez-la maintenant :")
option = "" if TABLE == "options_aleatoires" else f" --table {TABLE}"
print(f'    python mesurer_resultat.py {SORTIE.name}{option} --nom "votre méthode"')
