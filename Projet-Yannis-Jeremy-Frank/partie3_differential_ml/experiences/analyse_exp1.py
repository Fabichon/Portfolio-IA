"""
Analyse statistique de l'expérience 1. Relit le CSV, ne réentraîne rien.

CE QU'ELLE CORRIGE PAR RAPPORT À UNE LECTURE NAÏVE DU TABLEAU.

Lire le gain horizontal en cherchant le premier budget tabulé où le classique
passe sous le twin donne un chiffre faux : sur une grille en puissances de deux,
ce « premier budget » saute d'un facteur 2 à 8 et le résultat n'est qu'un
artefact de maillage. Pire, ce chiffre est maximal là où la courbe classique fait
un plateau, c'est-à-dire là où elle est le plus bruitée — le citer serait du
cherry-picking.

On procède donc autrement :

1. Ajustement d'une LOI DE PUISSANCE  RMSE = C·n^p  sur le seul RÉGIME
   ASYMPTOTIQUE (n >= `n_min_asymptotique`). En dessous, les deux modèles
   échouent et la courbe est plate : une droite unique ajustée à travers ce
   changement de régime ne produit pas une pente interprétable.
2. Écart vertical moyen entre les deux ajustements -> rapport de précision.
3. Décalage horizontal à pente commune -> gain en nombre de trajectoires.
4. BOOTSTRAP sur les graines pour tout cela, y compris sur la DIFFÉRENCE des
   pentes. Avec 4 points et 5 graines, une différence de pente n'est pas
   revendicable si son intervalle de confiance contient zéro : la conclusion à
   écrire est alors « pentes indistinguables, gain constant » — ce qui est
   exactement la revendication de Huge & Savine et suffit.

Lancement :  python experiences/analyse_exp1.py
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
from src.figures import figure_efficacite_donnees, figure_gamma_negatif

N_BOOTSTRAP = 10000
NIVEAU = 95.0


def charger(chemin: Path) -> dict:
    """Relit le CSV en {(n, modele): [lignes]}."""
    donnees = defaultdict(list)
    with open(chemin, newline="", encoding="utf-8") as flux:
        for ligne in csv.DictReader(flux):
            donnees[(int(ligne["n_budget"]), ligne["modele"])].append(ligne)
    return donnees


def matrice(donnees, tailles, modele, colonne) -> np.ndarray:
    """(len(tailles), n_graines) des valeurs d'une colonne."""
    return np.array([
        [float(l[colonne]) for l in donnees[(n, modele)]] for n in tailles
    ])


def ajuster_loi_puissance(tailles, valeurs) -> tuple[float, float]:
    """Ajuste log(RMSE) = log(C) + p·log(n). Retourne (p, log C)."""
    p, logc = np.polyfit(np.log(tailles), np.log(valeurs), 1)
    return float(p), float(logc)


def bootstrap_comparaison(tailles, mat_a, mat_b, n_tirages=N_BOOTSTRAP):
    """Bootstrap sur les graines des grandeurs comparant deux modèles.

    À chaque tirage, on rééchantillonne les graines AVEC REMISE, de façon
    identique pour les deux modèles (les graines sont appariées : même jeu de
    données, mêmes poids initiaux), puis on réajuste les deux lois de puissance.

    Retour : dict de tableaux (n_tirages,) pour
      "pente_a", "pente_b", "diff_pente", "rapport_precision", "gain_horizontal"
    """
    n_graines = mat_a.shape[1]
    sortie = defaultdict(list)
    for _ in range(n_tirages):
        idx = np.random.randint(0, n_graines, n_graines)
        a = np.median(mat_a[:, idx], axis=1)
        b = np.median(mat_b[:, idx], axis=1)
        pa, ca = ajuster_loi_puissance(tailles, a)
        pb, cb = ajuster_loi_puissance(tailles, b)
        # Écart vertical moyen en log, sur la plage ajustée.
        ecart_log = float(np.mean(np.log(a) - np.log(b)))
        # À pente commune p, un écart vertical de `ecart_log` correspond à un
        # décalage horizontal de exp(-ecart_log / p).
        pente_commune = 0.5 * (pa + pb)
        sortie["pente_a"].append(pa)
        sortie["pente_b"].append(pb)
        sortie["diff_pente"].append(pb - pa)
        sortie["rapport_precision"].append(np.exp(ecart_log))
        sortie["gain_horizontal"].append(np.exp(-ecart_log / pente_commune))
    return {k: np.array(v) for k, v in sortie.items()}


def intervalle(echantillon, niveau=NIVEAU) -> tuple[float, float, float]:
    """(médiane, borne basse, borne haute) au niveau demandé."""
    bas = (100.0 - niveau) / 2.0
    return (
        float(np.median(echantillon)),
        float(np.percentile(echantillon, bas)),
        float(np.percentile(echantillon, 100.0 - bas)),
    )


def tableau_avec_iqr(donnees, tailles, colonne, unite="") -> None:
    """Imprime médiane et écart inter-quartile pour les deux modèles."""
    n_graines = len(donnees[(tailles[0], "classique")])
    print(f"\n=== {colonne} — médiane [Q1 ; Q3] sur {n_graines} graines {unite} ===")
    print(f"{'n':>7} | {'classique':>26} | {'twin':>26}")
    for n in tailles:
        cellules = []
        for modele in ("classique", "twin"):
            v = np.array([float(l[colonne]) for l in donnees[(n, modele)]])
            cellules.append(
                f"{np.median(v):8.4f} [{np.percentile(v,25):7.4f} ;"
                f"{np.percentile(v,75):7.4f}]"
            )
        print(f"{n:7d} | {cellules[0]:>26} | {cellules[1]:>26}")


def main() -> None:
    cfg = charger_config()
    sortie = dossier_resultats(cfg)
    fixer_graine(cfg["graine"])  # bootstrap reproductible

    donnees = charger(sortie / "exp1_efficacite_donnees.csv")
    tailles = np.array(sorted({n for n, _ in donnees}))
    n_min = int(cfg["exp1_efficacite_donnees"]["n_min_asymptotique"])
    asympt = tailles[tailles >= n_min]

    # --- Tableaux principaux, avec dispersion -------------------------------
    for colonne, unite in (
        ("rmse_prix", "(€)"),
        ("rmse_delta", "(sans dimension)"),
        ("rmse_gamma", "(sans dimension) — DÉRIVÉE SECONDE, JAMAIS SUPERVISÉE"),
        ("fraction_gamma_negatif", "(fraction de la grille)"),
        ("gamma_min", "(sans dimension)"),
    ):
        tableau_avec_iqr(donnees, tailles, colonne, unite)

    # --- Ajustements et bootstrap -------------------------------------------
    # rmse_gamma est traitée exactement comme les autres, mais elle ne dit PAS
    # la même chose. Les labels différentiels sont des dérivées PREMIÈRES : le
    # gamma n'apparaît dans aucune loss, à aucun moment, pour aucun des deux
    # modèles. Un écart mesuré sur cette colonne n'est donc pas l'effet d'une
    # supervision supplémentaire — c'est un effet de la contrainte d'ordre 1 sur
    # la classe de fonctions apprises.
    for colonne in ("rmse_delta", "rmse_gamma", "rmse_prix"):
        mat_cl = matrice(donnees, asympt, "classique", colonne)
        mat_tw = matrice(donnees, asympt, "twin", colonne)
        res = bootstrap_comparaison(asympt, mat_cl, mat_tw)

        print(f"\n=== {colonne} — régime asymptotique n >= {n_min} "
              f"({len(asympt)} points, {N_BOOTSTRAP} tirages bootstrap) ===")
        for etiquette, cle in (
            ("pente classique", "pente_a"),
            ("pente twin", "pente_b"),
            ("différence de pentes (twin − classique)", "diff_pente"),
            ("rapport de précision (classique / twin)", "rapport_precision"),
            ("gain horizontal en trajectoires", "gain_horizontal"),
        ):
            m, bas, haut = intervalle(res[cle])
            print(f"  {etiquette:<42} {m:8.3f}  IC{NIVEAU:.0f}% [{bas:7.3f} ; {haut:7.3f}]")

        _, bas, haut = intervalle(res["diff_pente"])
        if bas <= 0.0 <= haut:
            print("  -> l'IC de la différence de pentes CONTIENT ZÉRO : pentes "
                  "statistiquement indistinguables.\n     Conclusion à écrire : "
                  "gain constant d'un facteur donné, PAS une convergence plus rapide.")
        else:
            print("  -> l'IC de la différence de pentes exclut zéro : la "
                  "convergence du twin est bien plus rapide.")

    # --- Le gamma, non supervisé, gagne-t-il PLUS que le delta supervisé ? ---
    # Question qui n'a de sens que parce que le gamma n'entre dans aucune loss :
    # si son rapport dépasse celui du delta, c'est que la contrainte d'ordre 1 ne
    # se contente pas d'améliorer la dérivée qu'on lui donne.
    # Les deux grandeurs viennent des MÊMES entraînements : le bootstrap doit
    # donc être apparié — un même rééchantillonnage de graines sert aux deux —
    # sinon on gonfle l'intervalle de la différence avec une variabilité commune
    # aux deux termes.
    print("\n=== Le gamma (non supervisé) gagne-t-il plus que le delta "
          "(supervisé) ? ===")
    mats = {g: {m: matrice(donnees, asympt, m, g) for m in ("classique", "twin")}
            for g in ("rmse_delta", "rmse_gamma")}
    n_graines = mats["rmse_delta"]["classique"].shape[1]
    ecarts = []
    for _ in range(N_BOOTSTRAP):
        idx = np.random.randint(0, n_graines, n_graines)
        rapport = {}
        for g in ("rmse_delta", "rmse_gamma"):
            a = np.median(mats[g]["classique"][:, idx], axis=1)
            b = np.median(mats[g]["twin"][:, idx], axis=1)
            rapport[g] = float(np.mean(np.log(a) - np.log(b)))
        ecarts.append(np.exp(rapport["rmse_gamma"]) - np.exp(rapport["rmse_delta"]))
    m, bas, haut = intervalle(np.array(ecarts))
    print(f"  rapport(gamma) − rapport(delta), bootstrap apparié : {m:+.3f}  "
          f"IC{NIVEAU:.0f}% [{bas:+.3f} ; {haut:+.3f}]")
    if bas <= 0.0 <= haut:
        print("  -> l'IC contient zéro : les deux rapports ne sont pas "
              "distinguables. Le gain sur la\n     dérivée seconde est du même "
              "ordre que sur la première, ce qui suffit déjà à montrer\n     que "
              "la contrainte porte sur la fonction et non sur une sortie.")
    elif m > 0:
        print("  -> l'IC exclut zéro par le HAUT : le gain est PLUS grand sur la "
              "dérivée seconde,\n     jamais supervisée, que sur la première, qui "
              "l'est. La contrainte d'ordre 1 ne\n     corrige pas une sortie : "
              "elle restreint la classe de fonctions apprises.")
    else:
        print("  -> l'IC exclut zéro par le BAS : le gain est plus faible sur le "
              "gamma que sur le delta.")

    # --- Plancher statistique du biais de niveau (point 4 de la revue) -------
    print("\n=== Biais de niveau après moyennage : décroît-il en 1/√n ? ===")
    print("    (diagnostic oracle — voir en-tête du CSV)")
    print(f"{'n':>7} | {'|biais| médian twin':>19} | {'plancher σ/√n_train':>20} | rapport")
    sigma_payoff = 14.7  # écart-type du payoff actualisé, mesuré porte 2
    biais_med, planchers = [], []
    for n in tailles:
        lignes = donnees[(n, "twin")]
        b = np.median(np.abs([
            float(l["biais_prix_diagnostic_oracle"]) for l in lignes]))
        n_train = float(lignes[0]["n_entrainement"])
        plancher = sigma_payoff / np.sqrt(n_train)
        biais_med.append(b)
        planchers.append(plancher)
        print(f"{n:7d} | {b:19.4f} | {plancher:20.4f} | {b / plancher:6.2f}")
    # Bootstrap sur la pente du biais : est-elle distinguable de −0.5 ?
    lignes_par_n = [donnees[(n, "twin")] for n in tailles]
    n_graines = len(lignes_par_n[0])
    pentes = []
    for _ in range(N_BOOTSTRAP):
        idx = np.random.randint(0, n_graines, n_graines)
        b = [
            np.median(np.abs([
                float(lignes[k]["biais_prix_diagnostic_oracle"]) for k in idx]))
            for lignes in lignes_par_n
        ]
        pentes.append(ajuster_loi_puissance(tailles, np.array(b))[0])
    m, bas, haut = intervalle(np.array(pentes))
    print(f"  pente log-log du biais : {m:+.3f}  IC{NIVEAU:.0f}% [{bas:+.3f} ; {haut:+.3f}]")
    if bas <= -0.5 <= haut:
        print("  -> l'IC contient −0.5 : le biais résiduel est COMPATIBLE avec le "
              "plancher statistique σ/√n.")
        # La mise en garde sur la puissance du test doit être CALCULÉE, pas
        # écrite d'avance : à 5 graines l'intervalle était si large qu'il
        # contenait −0.1 comme −0.9, et « compatible avec −0.5 » ne voulait rien
        # dire. Ce n'est plus forcément le cas. Un avertissement récité alors
        # qu'il est devenu faux est aussi trompeur qu'une conclusion trop forte.
        alternatives = [a for a in (-0.1, -0.25, -0.75, -0.9) if bas <= a <= haut]
        if alternatives:
            print(f"     ATTENTION à la puissance du test : l'IC contient aussi "
                  f"{', '.join(f'{a:+.2f}' for a in alternatives)}.")
            print("     On ne peut donc pas EXCLURE le plancher, ce qui ne revient "
                  "pas à l'avoir ÉTABLI.")
        else:
            print(f"     L'IC [{bas:+.3f} ; {haut:+.3f}] exclut les pentes "
                  f"nettement différentes de −1/2 (−0.25 comme −0.75).")
            print("     Le test a donc de la puissance ici : le biais résiduel se "
                  "comporte comme le\n     plancher d'échantillonnage, et le "
                  "moyennage a bien épuisé la part optimisable.")
    else:
        print("  -> l'IC EXCLUT −0.5 : il reste une composante d'optimisation "
              "non traitée par le moyennage.")

    # --- Figures -------------------------------------------------------------
    matrices = {
        cle: {g: matrice(donnees, tailles, cle, g)
              for g in ("rmse_prix", "rmse_delta", "fraction_gamma_negatif")}
        for cle in ("classique", "twin", "controle")
        if (tailles[0], cle) in donnees
    }
    dpi = int(cfg["sorties"]["dpi"])
    print("\nFIG  ->", figure_efficacite_donnees(
        tailles, matrices, sortie / "exp1_efficacite_donnees.png", dpi=dpi))
    print("FIG  ->", figure_gamma_negatif(
        tailles, matrices, sortie / "exp1_gamma_negatif.png", dpi=dpi))


if __name__ == "__main__":
    main()
