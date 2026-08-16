"""
Prise en main du jeu commun — lisez ceci avant d'écrire une ligne.

Ce script fait trois choses, et chacune répond à une question qu'on se pose en
recevant un jeu de données :

  1. il lit les données dans les DEUX formats et montre qu'ils donnent le même
     résultat — vous prenez celui qui vous arrange ;
  2. il ajuste une régression linéaire puis polynomiale de degré 2, ce qui donne
     un point de repère chiffré auquel comparer vos propres résultats ;
  3. il reproduit le piège des colonnes constantes, pour que vous voyiez ce qui
     se passe si vous mettez les métadonnées du solveur dans vos features.

Ce n'est pas la partie 1 : c'est le squelette minimal qui prouve que les données
se consomment. Copiez-en ce qui vous sert.

Lancement :  python prise_en_main.py
"""

from __future__ import annotations

import sqlite3
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent

# LES CINQ FEATURES, ET RIEN D'AUTRE. `moneyness` est redondante (k / s_0) et
# les trois colonnes de fin décrivent le solveur, pas l'option — voir le §3.
FEATURES = ["s_0", "k", "t", "r", "sigma"]


def matrice_de_design(X: np.ndarray, degre: int) -> np.ndarray:
    """Termes polynomiaux jusqu'au degré demandé, terme constant inclus.

    Degré 2 sur cinq variables = 21 colonnes : 1 + 5 carrés/simples + les
    croisements. C'est ce passage au degré 2 qui donne à la régression de quoi
    représenter une courbure — donc un gamma non nul.
    """
    n, p = X.shape
    colonnes = [np.ones(n)]
    for k in range(1, degre + 1):
        for combinaison in combinations_with_replacement(range(p), k):
            terme = np.ones(n)
            for j in combinaison:
                terme = terme * X[:, j]
            colonnes.append(terme)
    return np.column_stack(colonnes)


def evaluer(donnees: pd.DataFrame, etiquette: str, features=None) -> None:
    """Ajuste et mesure, en respectant la découpe écrite dans le fichier.

    On apprend sur `prix_crank_nicolson` — le label de la partie 1 — et on mesure
    contre `prix_bs_exact`, la vérité analytique. Apprendre directement sur
    `prix_bs_exact` reviendrait à court-circuiter le solveur qu'on évalue.
    """
    features = features or FEATURES
    entrainement = donnees[donnees.sous_ensemble == "entrainement"]
    test = donnees[donnees.sous_ensemble == "test"]

    X_tr = entrainement[features].to_numpy()
    y_tr = entrainement["prix_crank_nicolson"].to_numpy()
    X_te = test[features].to_numpy()
    y_te = test["prix_bs_exact"].to_numpy()

    print(f"  {etiquette}  ({len(entrainement)} entraînement / {len(test)} test)")
    for degre in (1, 2):
        A, B = matrice_de_design(X_tr, degre), matrice_de_design(X_te, degre)
        beta, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
        rmse = float(np.sqrt(np.mean((B @ beta - y_te) ** 2)))
        print(f"     degré {degre} : {A.shape[1]:3d} termes, RMSE test = {rmse:7.4f} €")


def main() -> None:
    base = DOSSIER / "donnees_communes.db"
    csv_aleatoire = DOSSIER / "donnees_communes_options_aleatoires.csv"
    if not base.exists():
        raise SystemExit(
            "Jeu de données absent. Le reconstruire :\n"
            "    python generateur_crank_nicolson.py"
        )

    print("=== 1. Lecture SQLite ===")
    connexion = sqlite3.connect(base)
    aleatoires = pd.read_sql("SELECT * FROM options_aleatoires", connexion)
    fixes = pd.read_sql("SELECT * FROM options_fixes", connexion)
    evaluer(aleatoires, "options_aleatoires — cinq paramètres")
    # Sur cette table, K, T, r et sigma sont CONSTANTS : les passer en features
    # ferait tomber le rang de la matrice de design à 2. Le spot est la seule
    # variable qui bouge, c'est donc la seule feature.
    evaluer(fixes, "options_fixes — spot seul", features=["s_0"])

    print("\n=== 2. Lecture CSV — les mêmes chiffres, au format texte ===")
    evaluer(pd.read_csv(csv_aleatoire), "options_aleatoires")

    print("\n=== 3. Le piège à ne pas reproduire ===")
    entrainement = aleatoires[aleatoires.sous_ensemble == "entrainement"]
    avec_metadonnees = np.column_stack([
        np.ones(len(entrainement)),
        entrainement[FEATURES + ["n_espace", "m_temps"]].to_numpy(),
    ])
    rang = np.linalg.matrix_rank(avec_metadonnees)
    print(f"  design [1, {', '.join(FEATURES)}, n_espace, m_temps]")
    print(f"     {avec_metadonnees.shape[1]} colonnes, rang {rang}, "
          f"conditionnement {np.linalg.cond(avec_metadonnees):.1e}")
    print("     -> n_espace et m_temps sont CONSTANTS, donc colinéaires avec le")
    print("        terme constant. L'équation normale y est indéterminée.")

    print("\nDétail du protocole : PROTOCOLE_DONNEES.md")


if __name__ == "__main__":
    main()
