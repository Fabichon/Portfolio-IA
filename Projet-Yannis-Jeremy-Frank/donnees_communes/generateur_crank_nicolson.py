"""
Générateur de données communes — pricing d'options par Crank-Nicolson.

Version corrigée du générateur de Jérémy. La structure, les noms de fonctions et
le style d'origine sont conservés pour que le diff se lise ; ce qui change est
listé ci-dessous, avec la mesure qui l'a motivé.

Contrat de données : voir PROTOCOLE_DONNEES.md, dans ce dossier.

=============================================================================
CE QUI A ÉTÉ CORRIGÉ, ET POURQUOI
=============================================================================

Le schéma Crank-Nicolson d'origine est JUSTE : à n = 1000 il rend 10.4502 € au
cas ATM de référence, contre 10.4506 attendu. Ce sont ses réglages de grille qui
cassaient, et le défaut était silencieux.

① smax = 3 ou 4 × K TRONQUAIT LE DOMAINE BEAUCOUP TROP TÔT.
   Mesuré sur 300 tirages du domaine aléatoire d'origine (n = m = 150) :
   erreur moyenne −3.81 €, écart-type 6.02 €, maximum 32.9 € — sur un prix
   moyen de 23 €. L'erreur était corrélée à sigma (−0.63) et à T (−0.40),
   c'est-à-dire exactement là où la loi de S_T s'étale au-delà de la borne.
   Exemple : S = 80, K = 100, T = 2, sigma = 0.7 donne 16.82 € avec smax = 3K
   et 19.36 € avec smax = 4K, pour une valeur exacte de 26.36 €.

② smax ÉTAIT TIRÉ À PILE OU FACE entre 3K et 4K.
   Deux échantillons de paramètres IDENTIQUES recevaient donc deux prix
   différents, jusqu'à 2.54 € d'écart. Un modèle ne peut rien apprendre d'un
   label qui dépend d'un tirage invisible dans ses features.

   CORRECTION DE ① ET ② : le schéma passe en variable x = ln(S). L'EDP de
   Black-Scholes y devient à COEFFICIENTS CONSTANTS, et le domaine à couvrir
   n'est plus un multiple de K mais une largeur en écarts-types de log-rendement,
   LARGEUR × sigma × sqrt(T), qui s'adapte donc d'elle-même à la volatilité et à
   la maturité. Ce n'est pas un raffinement : en gardant la grille en S, le
   domaine commun est INFAISABLE — à sigma = 0.80, T = 2, K = 150, il faudrait
   smax ≈ 1.3e6 €, soit cinq millions de points de grille.
   Résultat mesuré sur le domaine commun : erreur moyenne +0.00007 €,
   écart-type 0.00018 €, maximum 0.0008 €. Trois ordres de grandeur gagnés.

③ n, m ET smax ÉTAIENT PASSÉS COMME FEATURES, ET n, m ÉTAIENT CONSTANTS.
   Une colonne constante est colinéaire avec le terme constant de la régression :
   la matrice de design [1, S, K, T, r, sigma, n, m] est de rang 6 pour 8
   colonnes, conditionnement 7.8e31. L'équation normale y est numériquement
   indéterminée. Ces trois grandeurs décrivent le SOLVEUR, pas l'option : elles
   restent dans le fichier comme métadonnées de traçabilité et sont documentées
   comme NON-FEATURES.

④ AUCUNE GRAINE, et n, m tirés par `rd.randint` à chaque exécution.
   Deux exécutions ne produisaient pas le même jeu, ce qui interdit à trois
   personnes de travailler sur les mêmes données. Graine unique ci-dessous.

⑤ L'EXPORT EMPILAIT LES DOUBLONS. `CREATE TABLE IF NOT EXISTS` suivi d'`INSERT`
   ajoute les lignes à celles déjà présentes : relancer le script doublait le
   jeu. L'export est maintenant idempotent (DROP puis CREATE).

⑥ AUCUNE PORTE DE VALIDATION. Le cadrage exige que le call ATM rende 10.45 € ;
   rien ne le vérifiait. `porte_validation` est maintenant BLOQUANTE : si elle
   échoue, le script s'arrête sans écrire une seule ligne.

Une remarque utile au rapport : le nombre de pas de TEMPS n'a aucun effet
mesurable (erreur identique de m = 100 à m = 800). Crank-Nicolson est d'ordre 2
en temps et inconditionnellement stable ; toute l'erreur venait de l'espace.

=============================================================================
DÉPENDANCES
=============================================================================
numpy, scipy. Aucune dépendance à la partie 3 : ce fichier tourne seul.
La formule fermée y est réimplémentée volontairement — `verifier_accord.py`
compare les deux implémentations, ce qui n'aurait aucun sens si elles
partageaient le même code.

Lancement :
    python generateur_crank_nicolson.py                  # 10 000 points
    python generateur_crank_nicolson.py --n 2000
    python generateur_crank_nicolson.py --porte-seulement
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.stats import norm

DOSSIER = Path(__file__).resolve().parent

# =============================================================================
# CONSTANTES DU PROTOCOLE — voir PROTOCOLE_DONNEES.md
# Aucun nombre magique ne doit apparaître ailleurs dans ce fichier.
# =============================================================================

GRAINE = 42

# Domaine commun aux trois parties. Le strike est exprimé en MONEYNESS : K = m·S.
# Tirer K indépendamment de S produirait des options absurdes (S = 150 contre
# K = 50) qui n'apprennent rien et déforment les métriques.
DOMAINE = {
    "S": (50.0, 150.0),
    "moneyness": (0.7, 1.3),
    "T": (0.25, 2.0),
    "r": (0.01, 0.08),
    "sigma": (0.10, 0.80),
}

# Cas de référence du groupe, et sa vérité connue.
REFERENCE = {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "sigma": 0.20}
PRIX_REFERENCE = 10.4506
TOLERANCE_PORTE = 1.0e-3

# Réglages du solveur. Calibrés par mesure sur le domaine commun : au-delà,
# l'erreur ne descend plus (elle est dominée par la troncature, pas par le pas).
N_ESPACE = 2000  # points de grille en x = ln(S)
M_TEMPS = 200  # pas de temps
LARGEUR = 10.0  # demi-largeur du domaine, en sigma·sqrt(T)

FRACTION_TEST = 0.2


# =============================================================================
# 1. CALCUL NUMÉRIQUE DU PRIX (CIBLE Y)
# =============================================================================


def methode_crank_nicolson_black_scholes(
    s_0: float, k: float, t: float, r: float, sigma: float,
    n: int = N_ESPACE, m: int = M_TEMPS, largeur: float = LARGEUR,
) -> float:
    """Prix d'un call européen par Crank-Nicolson en variable x = ln(S).

    En posant x = ln(S), l'EDP de Black-Scholes s'écrit, en temps résiduel tau :

        dV/dtau = 0.5·sigma²·V_xx + (r − 0.5·sigma²)·V_x − r·V

    Les coefficients ne dépendent plus de x : la matrice du système est
    constante, on la factorise une fois et le schéma est bien mieux conditionné
    qu'en variable S, où le terme sigma²·i² fait varier les coefficients d'un
    facteur n² d'un bout à l'autre de la grille.

    Paramètres
    ----------
    n : points de grille en espace ; m : pas de temps.
    largeur : demi-largeur du domaine en x, exprimée en sigma·sqrt(T).
              C'est elle qui remplace `smax` : le domaine s'adapte de lui-même
              à la volatilité et à la maturité.

    Retour : le prix interpolé en s_0.
    """
    demi_largeur = largeur * sigma * np.sqrt(t)
    x = np.linspace(np.log(k) - demi_largeur, np.log(k) + demi_largeur, n + 1)
    dx = x[1] - x[0]
    dt = t / m

    v = np.maximum(np.exp(x) - k, 0.0)  # condition terminale : le payoff

    alpha = 0.5 * sigma**2
    beta = r - 0.5 * sigma**2
    # Coefficients de Crank-Nicolson (demi-pas implicite, demi-pas explicite).
    a = 0.5 * dt * (alpha / dx**2 - beta / (2 * dx))
    b = 0.5 * dt * (-2 * alpha / dx**2 - r)
    c = 0.5 * dt * (alpha / dx**2 + beta / (2 * dx))

    # Matrice BANDE plutôt que dense : `np.diag` construisait une matrice
    # (n−1)×(n−1) pleine, soit une factorisation LU en O(n³) et 32 Mo pour
    # n = 2000. `solve_banded` est en O(n). Ce n'est pas un gain de vitesse
    # absolu — la version d'origine, sur sa grille grossière, était 2,5 fois plus
    # rapide — c'est ce qui rend la grille fine ABORDABLE : 88 ms par point en
    # dense à n = 1000 contre 7,5 ms en bande à n = 2000.
    #
    # À AMÉLIORER, et l'idée vient de la version d'origine : celle-ci
    # factorisait sa matrice une seule fois hors de la boucle en temps
    # (`lu_factor` / `lu_solve`), alors que `solve_banded` refactorise à chaque
    # pas. La matrice étant constante ici, réappliquer cette optimisation
    # gagnerait un facteur proche de 2.
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = -c
    ab[1, :] = 1.0 - b
    ab[2, :-1] = -a

    for j in range(1, m + 1):
        tau = j * dt
        # Bord bas : x très en dessous de ln(K), l'option ne vaut rien.
        # Bord haut : elle vaut son intrinsèque actualisée.
        v_bord_bas = 0.0
        v_bord_haut = np.exp(x[-1]) - k * np.exp(-r * tau)

        rhs = (1.0 + b) * v[1:n]
        rhs[:-1] += c * v[2:n]
        rhs[1:] += a * v[1 : n - 1]
        rhs[0] += a * v_bord_bas
        rhs[-1] += c * v_bord_haut

        v[1:n] = solve_banded((1, 1), ab, rhs)
        v[0] = v_bord_bas
        v[n] = v_bord_haut

    return float(np.interp(np.log(s_0), x, v))


def _d1_d2(S, K, T, r, sigma):
    """Les deux quantités intermédiaires standard de Black-Scholes."""
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    vol_totale = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vol_totale
    d2 = d1 - vol_totale
    return d1, d2


def prix_black_scholes(S, K, T, r, sigma):
    """Formule fermée du call européen — VÉRITÉ TERRAIN, jamais le solveur.

    Réimplémentée ici plutôt qu'importée de la partie 3 : `verifier_accord.py`
    confronte les deux implémentations, ce qui suppose qu'elles soient
    indépendantes.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    S, K, T, r = map(np.asarray, (S, K, T, r))
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def sensibilites_black_scholes(S, K, T, r, sigma) -> dict[str, np.ndarray]:
    """Les cinq dérivées premières et le gamma, en formule fermée.

    Livrées dans le fichier commun pour qu'il soit LA référence analytique
    unique du projet. Sans elles, la partie 3 devait exporter sa propre table
    de vérité terrain sur le même domaine — deux fichiers prétendant à la même
    chose, donc deux fichiers qui finissent par diverger.

    Attention à deux conventions :
      - `dV_dT` est la dérivée par rapport à la MATURITÉ RÉSIDUELLE, donc
        l'opposé du thêta d'un desk. Pour un call elle est positive.
      - `vega` est par unité de volatilité, pas par point de vol.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    S, K, T, r, sigma = map(np.asarray, (S, K, T, r, sigma))
    actualisation = np.exp(-r * T)
    return {
        "delta": norm.cdf(d1),
        "dV_dK": -actualisation * norm.cdf(d2),
        "dV_dT": (S * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
                  + r * K * actualisation * norm.cdf(d2)),
        "rho": K * T * actualisation * norm.cdf(d2),
        "vega": S * norm.pdf(d1) * np.sqrt(T),
        "gamma": norm.pdf(d1) / (S * sigma * np.sqrt(T)),
    }


def porte_validation(verbeux: bool = True) -> bool:
    """Porte BLOQUANTE du groupe : le call ATM doit rendre 10.4506 €.

    Le cadrage l'exige, et rien ne la vérifiait. Elle tourne avant toute
    génération : un solveur faux ne doit pas pouvoir écrire de fichier.
    """
    args = (REFERENCE["S"], REFERENCE["K"], REFERENCE["T"],
            REFERENCE["r"], REFERENCE["sigma"])
    obtenu = methode_crank_nicolson_black_scholes(*args)
    exact = float(prix_black_scholes(*args))
    ecart = abs(obtenu - PRIX_REFERENCE)
    if verbeux:
        print("PORTE DE VALIDATION — call ATM S = K = 100, T = 1, r = 5 %, sigma = 20 %")
        print(f"  Crank-Nicolson : {obtenu:.6f} €")
        print(f"  formule fermée : {exact:.6f} €")
        print(f"  attendu        : {PRIX_REFERENCE} €   écart {ecart:.2e} "
              f"(tolérance {TOLERANCE_PORTE:.0e})")
        print("  " + ("PASSÉE" if ecart <= TOLERANCE_PORTE else "ÉCHOUÉE"))
    return ecart <= TOLERANCE_PORTE


# =============================================================================
# 2. GÉNÉRATION DES DONNÉES
# =============================================================================


def generer_donnees_aleatoires(n_samples: int, rng) -> dict[str, np.ndarray]:
    """Tirage du domaine commun : cinq paramètres, strike en moneyness.

    TIRAGE CONTINU, et non entier comme dans la version d'origine. Avec des
    entiers, la moneyness ne prenait que 7 valeurs et le taux 8 : le couple
    (S, K) ne vivait que sur 707 combinaisons, et rien n'aurait mesuré si un
    modèle généralise à une moneyness de 0.85 — direction jamais testée. Les
    bornes, elles, sont inchangées.
    """
    def uniforme(cle):
        bas, haut = DOMAINE[cle]
        return rng.uniform(bas, haut, size=n_samples)

    s_0 = uniforme("S")
    moneyness = uniforme("moneyness")
    return {
        "S": s_0,
        "K": moneyness * s_0,
        "T": uniforme("T"),
        "r": uniforme("r"),
        "sigma": uniforme("sigma"),
        "moneyness": moneyness,
    }


def generer_donnees_fixes(n_samples: int, rng) -> dict[str, np.ndarray]:
    """Régime à UNE variable : seul le spot bouge, le marché est figé.

    Ce sont exactement les paramètres du cas de référence, et exactement le
    domaine 1D de la partie 3 (S0 ~ U[50, 150]) : les deux jeux se comparent
    donc directement.
    """
    s_0 = rng.uniform(*DOMAINE["S"], size=n_samples)
    un = np.ones(n_samples)
    return {
        "S": s_0,
        "K": REFERENCE["K"] * un,
        "T": REFERENCE["T"] * un,
        "r": REFERENCE["r"] * un,
        "sigma": REFERENCE["sigma"] * un,
        "moneyness": REFERENCE["K"] / s_0,
    }


def calculer_cibles(X: dict[str, np.ndarray], etiquette: str = "") -> dict[str, np.ndarray]:
    """Résout l'EDP pour chaque échantillon et joint la vérité analytique.

    Le prix exact est calculé ici et livré dans le fichier : il ne coûte rien et
    rend l'erreur du solveur VISIBLE pour tout le monde, au lieu d'être une
    qualité qu'on affirme.
    """
    n = len(X["S"])
    prix_cn = np.empty(n)
    depart = time.time()
    for i in range(n):
        prix_cn[i] = methode_crank_nicolson_black_scholes(
            X["S"][i], X["K"][i], X["T"][i], X["r"][i], X["sigma"][i]
        )
        if (i + 1) % 1000 == 0:
            reste = (time.time() - depart) / (i + 1) * (n - i - 1)
            print(f"    {etiquette}{i + 1:6d} / {n}  (reste ~{reste:.0f} s)")

    args = (X["S"], X["K"], X["T"], X["r"], X["sigma"])
    prix_exact = np.asarray(prix_black_scholes(*args))
    return {"prix_crank_nicolson": prix_cn, "prix_bs_exact": prix_exact,
            "ecart_cn_bs": prix_cn - prix_exact,
            **sensibilites_black_scholes(*args)}


def decouper(n: int, rng, fraction_test: float = FRACTION_TEST) -> np.ndarray:
    """Découpe entraînement / test, ÉCRITE DANS LE FICHIER.

    Si chacun découpe de son côté, les RMSE des trois parties ne sont plus
    comparables et l'écart entre nos méthodes se confond avec un écart entre nos
    découpes. Retour : tableau de chaînes, "entrainement" ou "test".
    """
    n_test = int(round(fraction_test * n))
    etiquettes = np.array(["entrainement"] * n, dtype=object)
    etiquettes[rng.permutation(n)[:n_test]] = "test"
    return etiquettes


# =============================================================================
# 3. EXPORT — SQLite ET CSV, écrits dans la même passe
# =============================================================================

# Colonnes du fichier. Les cinq premières après `sous_ensemble` sont les
# FEATURES ; tout le reste est label ou métadonnée. Voir PROTOCOLE_DONNEES.md.
SENSIBILITES = ("delta", "dV_dK", "dV_dT", "rho", "vega", "gamma")

COLONNES = [
    ("sous_ensemble", "TEXT"),
    # LES CINQ FEATURES, et rien d'autre.
    ("s_0", "REAL"), ("k", "REAL"), ("t", "REAL"), ("r", "REAL"), ("sigma", "REAL"),
    ("moneyness", "REAL"),  # = k / s_0, redondant, commode pour filtrer et tracer
    ("prix_crank_nicolson", "REAL"),
    ("prix_bs_exact", "REAL"),
    ("ecart_cn_bs", "REAL"),
    *[(nom, "REAL") for nom in SENSIBILITES],
    # MÉTADONNÉES DU SOLVEUR — NE JAMAIS UTILISER COMME FEATURES.
    # Elles sont constantes sur tout le jeu, donc colinéaires avec le terme
    # constant d'une régression (cf. défaut ③ en tête de fichier).
    ("n_espace", "INTEGER"), ("m_temps", "INTEGER"), ("largeur_log", "REAL"),
]


def assembler(X: dict, Y: dict, sous_ensemble: np.ndarray) -> list[tuple]:
    """Met les colonnes dans l'ordre de `COLONNES`. Retour : liste de tuples.

    Les valeurs sont converties en types PYTHON natifs. `sqlite3` ne connaît pas
    les scalaires numpy : il les stocke en BLOB, silencieusement, et la colonne
    devient illisible. Le contrôle de cohérence attrape le cas, mais autant ne
    pas le produire.
    """
    n = len(X["S"])
    return [
        (
            str(sous_ensemble[i]),
            float(X["S"][i]), float(X["K"][i]), float(X["T"][i]),
            float(X["r"][i]), float(X["sigma"][i]), float(X["moneyness"][i]),
            float(Y["prix_crank_nicolson"][i]), float(Y["prix_bs_exact"][i]),
            float(Y["ecart_cn_bs"][i]),
            *[float(Y[nom][i]) for nom in SENSIBILITES],
            int(N_ESPACE), int(M_TEMPS), float(LARGEUR),
        )
        for i in range(n)
    ]


def exporter_vers_sqlite(chemin_base: Path, table: str, lignes: list[tuple]) -> None:
    """Écrit la table, en la REMPLAÇANT si elle existe.

    La version d'origine faisait `CREATE TABLE IF NOT EXISTS` puis `INSERT` :
    relancer le script empilait les lignes sur celles de la veille, en silence.
    """
    colonnes_sql = ",\n            ".join(f"{nom} {typ}" for nom, typ in COLONNES)
    noms = ", ".join(nom for nom, _ in COLONNES)
    interro = ", ".join("?" for _ in COLONNES)

    conn = sqlite3.connect(chemin_base)
    curseur = conn.cursor()
    curseur.execute(f"DROP TABLE IF EXISTS {table}")
    curseur.execute(f"""
        CREATE TABLE {table} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {colonnes_sql}
        )
    """)
    curseur.executemany(f"INSERT INTO {table} ({noms}) VALUES ({interro})", lignes)
    conn.commit()
    conn.close()


def exporter_vers_csv(chemin_csv: Path, lignes: list[tuple]) -> None:
    """Même contenu, format texte — pour ceux qui n'ont pas de client SQLite."""
    with open(chemin_csv, "w", newline="", encoding="utf-8") as flux:
        redacteur = csv.writer(flux)
        redacteur.writerow([nom for nom, _ in COLONNES])
        for ligne in lignes:
            redacteur.writerow(
                [ligne[0]] + [f"{float(v):.10g}" for v in ligne[1:]]
            )


def verifier_coherence(chemin_base: Path, chemin_csv: Path, table: str) -> None:
    """Relit les deux fichiers et vérifie qu'ils portent bien la même chose.

    Deux formats écrits par la même passe peuvent quand même diverger (ordre des
    colonnes, arrondi, encodage). On le vérifie plutôt que de l'affirmer.
    """
    conn = sqlite3.connect(chemin_base)
    noms = ", ".join(nom for nom, _ in COLONNES)
    depuis_db = conn.execute(f"SELECT {noms} FROM {table} ORDER BY id").fetchall()
    conn.close()

    with open(chemin_csv, "r", encoding="utf-8") as flux:
        lecteur = csv.reader(flux)
        next(lecteur)
        depuis_csv = list(lecteur)

    if len(depuis_db) != len(depuis_csv):
        raise RuntimeError(
            f"{table} : {len(depuis_db)} lignes en base contre {len(depuis_csv)} en CSV"
        )
    for i in (0, len(depuis_db) // 2, len(depuis_db) - 1):
        for j, (nom, _) in enumerate(COLONNES):
            a, b = depuis_db[i][j], depuis_csv[i][j]
            egal = a == b if nom == "sous_ensemble" else abs(float(a) - float(b)) < 1e-6
            if not egal:
                raise RuntimeError(f"{table}, ligne {i}, colonne {nom} : {a!r} vs {b!r}")


# =============================================================================
# 4. EXÉCUTION
# =============================================================================


def resumer(nom: str, X: dict, Y: dict) -> None:
    """Imprime la qualité du jeu produit. C'est le contrôle qui manquait."""
    ecart = np.abs(Y["ecart_cn_bs"])
    print(f"\n  {nom}")
    print(f"    prix moyen           : {Y['prix_bs_exact'].mean():8.4f} €"
          f"   (min {Y['prix_bs_exact'].min():.4f}, max {Y['prix_bs_exact'].max():.4f})")
    print(f"    erreur Crank-Nicolson: moyenne {Y['ecart_cn_bs'].mean():+.6f} €"
          f"   écart-type {Y['ecart_cn_bs'].std():.6f} €")
    print(f"                           médiane |e| {np.median(ecart):.6f} €"
          f"   max |e| {ecart.max():.6f} €")


def main() -> None:
    analyseur = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    analyseur.add_argument("--n", type=int, default=10000,
                           help="nombre d'échantillons par table (défaut 10000)")
    analyseur.add_argument("--db", type=Path, default=DOSSIER / "donnees_communes.db")
    analyseur.add_argument("--csv-prefixe", type=Path, default=DOSSIER / "donnees_communes")
    analyseur.add_argument("--graine", type=int, default=GRAINE)
    analyseur.add_argument("--porte-seulement", action="store_true",
                           help="ne lance que la porte de validation")
    args = analyseur.parse_args()

    if not porte_validation():
        raise SystemExit(
            "\nPorte de validation ÉCHOUÉE : aucun fichier écrit.\n"
            "Le solveur ne retrouve pas le prix analytique de référence ; "
            "corriger le schéma avant de générer quoi que ce soit."
        )
    if args.porte_seulement:
        return

    rng = np.random.default_rng(args.graine)
    print(f"\nGénération de {args.n} échantillons par table, graine {args.graine}.")

    for table, generer, etiquette in (
        ("options_aleatoires", generer_donnees_aleatoires, "aléatoire  "),
        ("options_fixes", generer_donnees_fixes, "spot seul  "),
    ):
        print(f"\n  {table} :")
        X = generer(args.n, rng)
        Y = calculer_cibles(X, etiquette)
        lignes = assembler(X, Y, decouper(args.n, rng))

        chemin_csv = args.csv_prefixe.with_name(f"{args.csv_prefixe.name}_{table}.csv")
        exporter_vers_sqlite(args.db, table, lignes)
        exporter_vers_csv(chemin_csv, lignes)
        verifier_coherence(args.db, chemin_csv, table)
        resumer(table, X, Y)
        print(f"    -> {args.db.name} (table {table}) et {chemin_csv.name}")

    print(f"\nTerminé. Domaine et schéma : voir PROTOCOLE_DONNEES.md")


if __name__ == "__main__":
    main()
