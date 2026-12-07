"""
Expérience 5 — pourquoi le gain décroît-il avec la dimension ?

CE QUE LA PHASE 5 A LAISSÉ SANS EXPLICATION. Le rapport de précision tombe de
×2.18 en 1D à ×1.3 sur un panier de cinq actifs. Le contrôle de capacité écarte
l'explication par l'architecture, mais écarter n'est pas expliquer.

L'HYPOTHÈSE TESTÉE ICI : la colinéarité des dérivées.

L'argument de comptage qui sous-tend la méthode dit qu'un échantillon
différentiel porte 1 + d nombres au lieu de 1. Il suppose implicitement que ces
d dérivées apportent d informations DISTINCTES. Sur un panier équipondéré, la
dérivée pathwise par rapport au i-ème spot vaut

    ∂Y/∂Sᵢ(0) = e^(−rT) · 1_{A(T)>K} · Sᵢ(T) / (d · Sᵢ(0))

Les cinq composantes partagent le même indicateur et, si les actifs sont
fortement corrélés, des rapports Sᵢ(T)/Sᵢ(0) très semblables : le vecteur
gradient pointe presque toujours dans la même direction. Le contenu
informationnel effectif d'un échantillon est alors bien inférieur à 1 + d, ce
qui expliquerait que l'argument de comptage ne se matérialise pas.

PRÉDICTION POSÉE D'AVANCE : si l'hypothèse est juste, le rapport de précision
doit CROÎTRE quand ρ décroît. À ρ = 0 les cinq dérivées sont aussi indépendantes
que le permet le produit ; à ρ = 0.9 le panier se comporte presque comme un actif
unique. Si le rapport ne bouge pas, l'hypothèse est écartée et la décroissance
reste inexpliquée — ce qui est un résultat, pas un échec.

Un garde-fou : à ρ = 1 exactement, le panier DÉGÉNÈRE en call vanille (porte de
validation n°10). On s'en approche à ρ = 0.9 sans y toucher, la matrice de
corrélation restant définie positive.

Le protocole est celui de la phase 5, inchangé : mêmes budgets, mêmes graines,
même arrêt anticipé, mêmes poids initiaux entre les deux modèles. Seule ρ change.

Lancement :  python experiences/exp5_correlation_panier.py
"""

from __future__ import annotations

import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import appareil, charger_config, dossier_resultats, generateur
from src.dimension import generer_donnees_panier

sys.path.insert(0, str(RACINE / "experiences"))
from exp4_dimension import CHAMPS_CSV, executer_regime, points_test_panier  # noqa: E402


def etiquette(correlation: float) -> str:
    """Nom de régime porté par le CSV. Deux décimales, sans point décimal."""
    return f"rho{correlation:.2f}".replace(".", "")


def main() -> None:
    cfg_base = charger_config()
    dispositif = appareil(cfg_base)
    sortie = dossier_resultats(cfg_base)
    correlations = [float(c) for c in cfg_base["dimension"]["correlations"]]
    depart = time.time()
    lignes: list[dict] = []

    print(f"Balayage de corrélation du panier : ρ ∈ {correlations}")
    print(f"{cfg_base['dimension']['n_graines_correlation']} graines par point, "
          f"budgets {cfg_base['dimension']['tailles']}.")
    print("Tout le reste est celui de la phase 5, inchangé.\n")

    for rho in correlations:
        # Copie profonde : modifier la configuration partagée ferait fuiter la
        # corrélation d'une itération sur la suivante.
        cfg = copy.deepcopy(cfg_base)
        cfg["dimension"]["panier"]["correlation"] = rho
        cfg["dimension"]["n_graines"] = int(cfg["dimension"]["n_graines_correlation"])

        print(f"=== ρ = {rho:.2f} " + "=" * 50)
        # MÊME graine de tirage des points de test pour toutes les corrélations :
        # les S₀ où l'on évalue sont donc identiques d'un ρ à l'autre, et seule
        # la vérité terrain change. Comparer des rapports mesurés sur des grilles
        # différentes n'aurait pas de sens.
        gen_test = generateur(cfg["graine"] + 8888, dispositif)
        X_test, exact = points_test_panier(
            cfg, gen_test, dispositif, sortie,
            nom_cache=f"exp5_reference_panier_{etiquette(rho)}.csv",
        )
        executer_regime(etiquette(rho), generer_donnees_panier, X_test, exact,
                        cfg, dispositif, lignes)
        print()

    chemin = sortie / "exp5_correlation_panier.csv"
    with open(chemin, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.DictWriter(flux, fieldnames=CHAMPS_CSV)
        redacteur.writeheader()
        redacteur.writerows(lignes)
    print(f"CSV  -> {chemin}")

    arretes = sum(bool(l["arret_anticipe_declenche"]) for l in lignes)
    print(f"Arrêt anticipé déclenché : {arretes}/{len(lignes)} entraînements.")
    print(f"Terminé en {time.time() - depart:.0f}s. "
          f"Analyse : python experiences/analyse_exp5.py")


if __name__ == "__main__":
    main()
