"""
Analyse du PnL de couverture. Relit les CSV, ne réentraîne rien.

CE QU'ELLE MESURE, ET POURQUOI PAS SIMPLEMENT L'ÉCART-TYPE DU PnL.

L'écart-type brut du PnL mélange deux sources indépendantes :

    σ_total² ≈ σ_discrétisation² + σ_modèle²

La première est le plancher : elle subsisterait avec un delta parfait, et elle
décroît en 1/√(nombre de rebalancements). La seconde vient de l'erreur sur le
delta appris. Comparer les écarts-types bruts revient donc à comparer les
modèles à travers un plancher qui les domine à basse fréquence — c'est ce qui
fait paraître les deux réseaux équivalents à 12 rebalancements.

On isole σ_modèle par différence de variances, en prenant la stratégie
analytique comme plancher.

POURQUOI LE BOOTSTRAP EST À DEUX NIVEAUX, ET PAS SUR LES SEULES GRAINES.

    σ_imputable = √(σ_total² − σ_plancher²)

est une soustraction MAL CONDITIONNÉE dès que les deux termes sont proches. En
différentiant, le bruit relatif est amplifié d'un facteur

    (σ_total / σ_imputable)²

qui vaut environ 6.6 à 12 rebalancements et 1.2 à 252 : le point à basse
fréquence est structurellement cinq fois plus bruité que celui à haute fréquence.

Une version antérieure de ce script ne rééchantillonnait QUE les graines
d'entraînement et traitait σ_plancher comme une constante exacte. Elle ne
propageait donc aucune de ces deux incertitudes, et produisait à 12
rebalancements un intervalle plus serré qu'à 252 — l'inverse de ce que le
conditionnement impose. C'était un artefact : les cinq graines étaient tombées
proches, rien de plus.

Le bootstrap ci-dessous rééchantillonne donc DEUX choses à chaque tirage :
  1. les trajectoires, en variables aléatoires communes — le MÊME jeu d'indices
     sert aux trois stratégies, de sorte que σ_plancher et σ_total sont recalculés
     sur les mêmes chemins et que leur différence reste appariée ;
  2. les graines d'entraînement, qui portent la variabilité du jeu appris.

Lancement :  python experiences/analyse_exp3.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import charger_config, dossier_resultats, fixer_graine
from src.figures import figure_pnl_couverture

N_BOOTSTRAP = 10000
MODELES = ("classique", "twin")


def charger_pnl_bruts(chemin: Path) -> dict:
    """PnL trajectoire par trajectoire, rangés par fréquence et par stratégie.

    Retour : {fréquence: {"analytique": (n,), "classique": (g, n), "twin": (g, n)}}
    où g est le nombre de graines d'entraînement et n le nombre de trajectoires.
    """
    brut = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(chemin, newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            brut[int(ligne["n_pas_rebalancement"])][ligne["strategie"]][
                int(ligne["graine"])].append(float(ligne["pnl"]))

    sortie = {}
    for f, strategies in brut.items():
        sortie[f] = {
            "analytique": np.array(next(iter(strategies["analytique"].values())))
        }
        for cle in MODELES:
            graines = sorted(strategies[cle])
            sortie[f][cle] = np.array([strategies[cle][g] for g in graines])
    return sortie


def bootstrap_impute(bloc: dict, n_tirages: int = N_BOOTSTRAP) -> dict:
    """Bootstrap apparié trajectoires × graines de σ_imputable et de son rapport.

    Paramètres
    ----------
    bloc : {"analytique": (n,), "classique": (g, n), "twin": (g, n)} pour UNE
           fréquence de rebalancement.

    Retour : médiane et IC 95 % de σ_imputable pour chaque modèle et du rapport
    classique/twin, plus `fraction_degeneree` — la part des tirages où le twin
    n'est pas distinguable du plancher analytique, cas où le rapport n'existe pas.
    """
    plancher = bloc["analytique"]
    n_trajectoires = plancher.size
    n_graines = bloc["classique"].shape[0]

    # Une seule matrice pour tout indexer d'un coup : ligne 0 le plancher, puis
    # les g graines du classique, puis celles du twin. Le rééchantillonnage des
    # trajectoires s'applique donc identiquement à tout le monde — c'est
    # l'appariement par variables aléatoires communes.
    empile = np.vstack([plancher[None, :], bloc["classique"], bloc["twin"]])
    tranche = {"classique": slice(1, 1 + n_graines),
               "twin": slice(1 + n_graines, 1 + 2 * n_graines)}

    tirages = {cle: [] for cle in MODELES}
    rapports, degenerees = [], 0
    for _ in range(n_tirages):
        idx = np.random.randint(0, n_trajectoires, n_trajectoires)
        jdx = np.random.randint(0, n_graines, n_graines)
        variances = empile[:, idx].var(axis=1, ddof=1)

        v_plancher = variances[0]
        imputables = {}
        for cle in MODELES:
            v = variances[tranche[cle]][jdx]
            imputables[cle] = float(np.median(np.sqrt(np.maximum(v - v_plancher, 0.0))))
            tirages[cle].append(imputables[cle])

        if imputables["twin"] <= 0.0:
            # Le twin passe SOUS le plancher sur ce rééchantillonnage : son
            # erreur imputable est nulle et le rapport diverge. On compte le cas
            # au lieu de le masquer par un epsilon, parce qu'il a un sens —
            # « indiscernable d'une couverture parfaite » — et parce qu'un
            # epsilon transformerait une non-mesure en un nombre gigantesque.
            degenerees += 1
        else:
            rapports.append(imputables["classique"] / imputables["twin"])

    q = lambda x: (float(np.median(x)), float(np.percentile(x, 2.5)),  # noqa: E731
                   float(np.percentile(x, 97.5)))
    return {
        **{cle: q(np.array(tirages[cle])) for cle in MODELES},
        "rapport": q(np.array(rapports)) if rapports else None,
        "fraction_degeneree": degenerees / n_tirages,
    }


def main() -> None:
    cfg = charger_config()
    sortie = dossier_resultats(cfg)
    fixer_graine(cfg["graine"])

    par_cle = defaultdict(list)
    with open(sortie / "exp3_pnl_couverture.csv", newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            par_cle[(int(ligne["n_pas_rebalancement"]), ligne["strategie"])].append(ligne)
    frequences = sorted({f for f, _ in par_cle})
    n_graines = len(par_cle[(frequences[0], "twin")])

    col = lambda f, s, c: np.array(  # noqa: E731
        [float(l[c]) for l in par_cle[(f, s)]])

    # --- 1. Tableau descriptif ----------------------------------------------
    # Les deux rapports sont donnés SÉPARÉMENT. Un multiplicateur unique serait
    # ambigu : celui de l'écart-type ne s'applique pas à la VaR, les deux
    # distributions n'ayant pas la même forme.
    print(f"=== PnL résiduel — médiane [Q1 ; Q3] sur {n_graines} graines "
          f"d'entraînement ===")
    print(f"{'freq':>5} | {'stratégie':>10} | {'écart-type (€)':>26} | "
          f"{'VaR 99 % (€)':>26} | {'×σ':>5} | {'×VaR':>5}")
    for f in frequences:
        plancher_e = float(col(f, "analytique", "pnl_ecart_type")[0])
        plancher_v = float(col(f, "analytique", "var_99")[0])
        for s in ("analytique", "classique", "twin"):
            e, v = col(f, s, "pnl_ecart_type"), col(f, s, "var_99")
            cellule = lambda x: (  # noqa: E731
                f"{np.median(x):8.3f} [{np.percentile(x,25):7.3f} ;"
                f"{np.percentile(x,75):7.3f}]")
            print(f"{f:5d} | {s:>10} | {cellule(e):>26} | {cellule(v):>26} | "
                  f"{np.median(e)/plancher_e:5.2f} | {np.median(v)/plancher_v:5.2f}")
        print()

    # --- 2. Erreur imputable au modèle ---------------------------------------
    print("=== Erreur de couverture IMPUTABLE AU MODÈLE  "
          "√(σ_total² − σ_plancher²) ===")

    chemin_brut = sortie / "exp3_pnl_brut.csv"
    if chemin_brut.exists():
        bruts = charger_pnl_bruts(chemin_brut)
        print("    Bootstrap à deux niveaux : trajectoires (variables aléatoires")
        print("    communes aux trois stratégies) × graines d'entraînement.")
        print("    L'incertitude sur le plancher est donc propagée elle aussi.\n")
        print(f"{'freq':>5} | {'amplification':>13} | {'classique (€)':>22} | "
              f"{'twin (€)':>22} | rapport")

        resultats = {}
        for f in frequences:
            r = bootstrap_impute(bruts[f])
            resultats[f] = r
            # (σ_total / σ_imputable)² : facteur par lequel la soustraction
            # amplifie le bruit relatif. Il rend lisible pourquoi le point à
            # basse fréquence est le moins bien déterminé.
            sigma_total = float(np.median(col(f, "classique", "pnl_ecart_type")))
            amplification = (sigma_total / max(r["classique"][0], 1e-12)) ** 2
            cellule = lambda t: f"{t[0]:6.3f} [{t[1]:6.3f} ; {t[2]:6.3f}]"  # noqa: E731
            texte = ("non estimable"
                     if r["rapport"] is None
                     else f"×{r['rapport'][0]:.2f} IC95% "
                          f"[{r['rapport'][1]:.2f} ; {r['rapport'][2]:.2f}]")
            print(f"{f:5d} | {amplification:12.1f}× | {cellule(r['classique']):>22} | "
                  f"{cellule(r['twin']):>22} | {texte}")
            if r["fraction_degeneree"] > 0:
                print(f"      | dans {100*r['fraction_degeneree']:.1f} % des tirages "
                      f"le twin passe sous le plancher : rapport indéfini, "
                      f"écarté du calcul.")

        # --- 3. La décomposition tient-elle ? --------------------------------
        # Formulation prudente : des intervalles qui se recouvrent n'établissent
        # PAS une constance, ils constatent une absence de différence détectable.
        # Conclure « quasi constante, donc la décomposition est validée » serait
        # exactement la faute que ce projet s'interdit ailleurs.
        print("\n=== La part imputable au modèle dépend-elle de la fréquence ? ===")
        for cle in MODELES:
            print(f"\n  {cle:>10} :")
            for f in frequences:
                m, bas, haut = resultats[f][cle]
                print(f"    {f:5d} rebalancements : {m:6.3f} € "
                      f"IC95% [{bas:6.3f} ; {haut:6.3f}]")
            bornes = [resultats[f][cle] for f in frequences]
            recouvrement = all(
                max(a[1], b[1]) <= min(a[2], b[2])
                for a in bornes for b in bornes
            )
            if recouvrement:
                print("    -> les intervalles se recouvrent tous : aucune "
                      "différence détectable entre\n       fréquences. C'est "
                      "COMPATIBLE AVEC — sans l'établir — une propriété du "
                      "modèle\n       indépendante du protocole de couverture. "
                      "L'absence de différence mesurable\n       n'est pas une "
                      "constance démontrée, d'autant que le point à basse "
                      "fréquence\n       est le moins bien déterminé.")
            else:
                print("    -> au moins deux intervalles sont disjoints : la part "
                      "imputable au modèle\n       DÉPEND de la fréquence, ce que "
                      "la décomposition ne prévoit pas.")
    else:
        print(f"\n{chemin_brut.name} absent : le bootstrap à deux niveaux demande")
        print("les PnL trajectoire par trajectoire. Les régénérer avec :")
        print("    python experiences/exp3_pnl_couverture.py")
        for f in frequences:
            c = np.median(col(f, "classique", "erreur_imputable_au_modele"))
            t = np.median(col(f, "twin", "erreur_imputable_au_modele"))
            print(f"  {f:5d} | classique {c:6.3f} € | twin {t:6.3f} € | "
                  f"×{c/max(t,1e-12):.2f} (médianes seules, sans intervalle)")
        return

    # --- 4. Figure, régénérée depuis les PnL bruts ---------------------------
    stats = {
        f: {
            s: {"ecart_type": float(np.std(v, ddof=1)),
                "var": -float(np.percentile(
                    v, (1 - float(cfg["exp3_pnl_couverture"]["niveau_var"])) * 100))}
            for s, v in {"analytique": bloc["analytique"],
                         **{cle: np.concatenate(bloc[cle]) for cle in MODELES}}.items()
        }
        for f, bloc in bruts.items()
    }
    pour_figure = {
        f: {"analytique": bloc["analytique"],
            **{cle: np.concatenate(bloc[cle]) for cle in MODELES}}
        for f, bloc in bruts.items()
    }
    print("\nFIG  ->", figure_pnl_couverture(
        pour_figure, stats, sortie / "exp3_pnl_couverture.png",
        dpi=int(cfg["sorties"]["dpi"])))


if __name__ == "__main__":
    main()
