"""
Contrôle de capacité — le confondant de la phase 5.

LE PROBLÈME. La phase 5 mesure un rapport de précision de ×1.31 et ×1.33 en
dimension 5 (20 graines), contre ×2.18 en 1D : le gain DÉCROÎT avec la dimension,
à l'inverse de l'hypothèse avancée en phase 2. Avant de publier ce résultat, il
faut écarter l'explication la plus simple.

Le réseau est resté à 4 × 32 neurones depuis la phase 1. C'est très largement
surdimensionné pour une fonction lisse d'une seule variable ; ça peut être
limitant pour une surface à cinq entrées. Si les deux modèles butent sur le même
plafond d'approximation, leurs erreurs se rejoignent quelle que soit la qualité
des labels, et le rapport se comprime MÉCANIQUEMENT. On mesurerait alors une
limite d'architecture en croyant mesurer une propriété de la méthode.

LE TEST. Rejouer exactement la phase 5 avec un réseau élargi, tout le reste
inchangé. Si le rapport de précision remonte, la décroissance observée était un
artefact de capacité. S'il ne bouge pas, la mesure tient.

Lancement :  python experiences/controle_capacite.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import appareil, charger_config, dossier_resultats, generateur
from src.dimension import generer_donnees_panier, generer_donnees_parametres

sys.path.insert(0, str(RACINE / "experiences"))
from exp4_dimension import (  # noqa: E402
    CHAMPS_CSV,
    executer_regime,
    points_test_panier,
    points_test_parametres,
    relire_lignes,
)

LARGEUR_CONTROLE = 128  # contre 32 dans la configuration nominale


def main() -> None:
    analyseur = argparse.ArgumentParser(description="Contrôle de capacité de la phase 5")
    analyseur.add_argument(
        "--regime", choices=("parametres", "panier", "tous"), default="tous",
        help="régime à (re)jouer ; les lignes de l'autre sont relues du CSV existant",
    )
    args = analyseur.parse_args()
    a_jouer = {"parametres", "panier"} if args.regime == "tous" else {args.regime}

    cfg = charger_config()
    dispositif = appareil(cfg)
    sortie = dossier_resultats(cfg)
    largeur_nominale = cfg["reseau"]["n_neurones"]
    cfg["reseau"]["n_neurones"] = LARGEUR_CONTROLE
    # Ce contrôle coûte environ quatre fois le run nominal : il tourne sur son
    # propre nombre de graines, plus faible et déclaré dans le config.yaml.
    cfg["dimension"]["n_graines"] = int(cfg["dimension"]["n_graines_controle"])

    print(f"Contrôle de capacité : réseau élargi de {largeur_nominale} à "
          f"{LARGEUR_CONTROLE} neurones par couche, soit ×4 en largeur et "
          f"×{(LARGEUR_CONTROLE // largeur_nominale) ** 2} en nombre de poids "
          f"par couche cachée.")
    print(f"Tout le reste est inchangé — mêmes données, même arrêt anticipé, "
          f"mêmes graines ({cfg['dimension']['n_graines']}).\n")
    depart = time.time()
    chemin = sortie / "exp4_controle_capacite.csv"
    lignes: list[dict] = relire_lignes(chemin, {"parametres", "panier"} - a_jouer)

    if "parametres" in a_jouer:
        print("=== Régime 1 : cinq paramètres ===")
        gen_test = generateur(cfg["graine"] + 9999, dispositif)
        X_test, exact = points_test_parametres(cfg, gen_test, dispositif)
        executer_regime("parametres", generer_donnees_parametres, X_test, exact,
                        cfg, dispositif, lignes)

    if "panier" in a_jouer:
        print("\n=== Régime 2 : panier de cinq actifs ===")
        gen_test = generateur(cfg["graine"] + 8888, dispositif)
        X_test_p, exact_p = points_test_panier(cfg, gen_test, dispositif, sortie)
        executer_regime("panier", generer_donnees_panier, X_test_p, exact_p,
                        cfg, dispositif, lignes)

    with open(chemin, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.DictWriter(flux, fieldnames=CHAMPS_CSV)
        redacteur.writeheader()
        redacteur.writerows(lignes)
    print(f"\nCSV  -> {chemin}")

    arretes = sum(l["arret_anticipe_declenche"] for l in lignes)
    print(f"Arrêt anticipé déclenché : {arretes}/{len(lignes)} entraînements.")
    print(f"Terminé en {time.time() - depart:.0f}s.")


if __name__ == "__main__":
    main()
