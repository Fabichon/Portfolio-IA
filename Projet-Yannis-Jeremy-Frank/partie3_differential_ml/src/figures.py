"""
Génération des figures.

Conventions graphiques, appliquées partout pour que les figures se lisent comme
un seul jeu :

- Deux séries seulement, toujours les mêmes couleurs : orange = réseau
  classique, bleu = twin network. Le couple a été vérifié pour les daltonismes
  (ΔE = 24.7 en protanopie), et il est DOUBLÉ d'un encodage par style de trait
  (tirets / plein) pour rester lisible sur un tirage noir et blanc.
- La vérité terrain analytique est en gris anthracite : c'est une référence, pas
  une catégorie de plus.
- Jamais deux échelles verticales sur un même cadre : deux grandeurs d'unités
  différentes (euros, sans dimension) donnent deux panneaux, pas deux axes.
- Grille et axes discrets, texte en encre neutre et non en couleur de série.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # rendu hors écran : les scripts tournent sans affichage
import matplotlib.pyplot as plt
import numpy as np

COULEURS = {
    "exact": "#0b0b0b",
    "classique": "#eb6834",
    "twin": "#2a78d6",
    "controle": "#eb6834",
    "labels": "#9a9a95",
    "encre": "#52514e",
}
STYLES = {"classique": "--", "twin": "-", "controle": ":"}
ETIQUETTES = {
    "classique": "réseau classique (λ = 0)",
    "twin": "twin network",
    "controle": "classique, budget maximal",
}


def _habiller(ax, titre: str, x: str, y: str) -> None:
    """Applique les conventions communes à un axe : grille discrète, encre neutre."""
    ax.set_title(titre, fontsize=11, color=COULEURS["exact"])
    ax.set_xlabel(x, fontsize=9, color=COULEURS["encre"])
    ax.set_ylabel(y, fontsize=9, color=COULEURS["encre"])
    ax.grid(True, which="both", alpha=0.18, linewidth=0.6)
    ax.tick_params(labelsize=8, colors=COULEURS["encre"])
    for bord in ("top", "right"):
        ax.spines[bord].set_visible(False)
    for bord in ("left", "bottom"):
        ax.spines[bord].set_color("#d5d4cf")


def _bande_mediane(ax, x, matrice, cle: str, etiquette: str | None = None) -> None:
    """Trace la médiane sur les graines et l'écart inter-quartile en bande.

    Paramètres
    ----------
    x : (k,) abscisses
    matrice : (k, n_graines) valeurs répétées
    """
    matrice = np.asarray(matrice, dtype=float)
    mediane = np.nanmedian(matrice, axis=1)
    q1 = np.nanpercentile(matrice, 25, axis=1)
    q3 = np.nanpercentile(matrice, 75, axis=1)
    ax.fill_between(x, q1, q3, color=COULEURS[cle], alpha=0.15, linewidth=0)
    ax.plot(
        x,
        mediane,
        STYLES[cle],
        color=COULEURS[cle],
        linewidth=1.8,
        marker="o",
        markersize=4.5,
        label=etiquette if etiquette is not None else ETIQUETTES[cle],
    )


def figure_efficacite_donnees(tailles, resultats: dict, chemin, dpi: int = 140):
    """LE graphe central de la partie 3 : erreur vs nombre de trajectoires.

    Paramètres
    ----------
    tailles : (k,) budgets de trajectoires
    resultats : dict {cle_modele: {"rmse_prix": (k, g), "rmse_delta": (k, g)}}
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    for grandeur, ax, titre, unite in (
        ("rmse_prix", axes[0], "Erreur sur le prix", "RMSE (€)"),
        ("rmse_delta", axes[1], "Erreur sur le delta", "RMSE (sans dimension)"),
    ):
        for cle in ("classique", "twin", "controle"):
            if cle in resultats:
                _bande_mediane(ax, tailles, resultats[cle][grandeur], cle)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _habiller(ax, titre, "budget de trajectoires simulées", unite)

    axes[0].legend(frameon=False, fontsize=8, labelcolor=COULEURS["encre"])
    fig.suptitle(
        "Efficacité de données — médiane et écart inter-quartile sur 5 graines",
        fontsize=12,
        color=COULEURS["exact"],
    )
    fig.tight_layout()
    fig.savefig(chemin, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return chemin


def figure_gamma_negatif(tailles, resultats: dict, chemin, dpi: int = 140):
    """Fraction de la grille où le gamma prédit est négatif, en fonction de n.

    Un gamma négatif sur un call est une impossibilité financière : le prix d'un
    call est convexe en S. Un desk rejette le modèle sur ce seul constat, quelle
    que soit sa RMSE. Cette courbe est donc un critère d'utilisabilité, pas un
    commentaire de figure.

    Échelle verticale linéaire, et non logarithmique : la valeur zéro — celle
    qu'on veut justement pouvoir lire — n'existe pas en échelle log.
    """
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for cle in ("classique", "twin"):
        if cle in resultats:
            _bande_mediane(ax, tailles, resultats[cle]["fraction_gamma_negatif"], cle)
    ax.set_xscale("log")
    ax.axhline(0.0, color=COULEURS["exact"], linewidth=1, linestyle="-", alpha=0.4)
    ax.set_ylim(bottom=-0.02)
    _habiller(
        ax,
        "Gamma négatif — une impossibilité financière",
        "budget de trajectoires simulées",
        "fraction de la grille où Γ < 0",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=COULEURS["encre"])
    fig.tight_layout()
    fig.savefig(chemin, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return chemin


def figure_etude_lambda(lambdas, resultats: dict, chemin, taille_dataset: int,
                        dpi: int = 140):
    """Balayage de λ : quatre panneaux, une grandeur chacun.

    Les deux premiers panneaux portent des métriques DIAGNOSTIQUES (elles
    retirent un biais estimé sur la grille de test, donc à partir de la vérité
    terrain) : c'est indiqué dans leur titre. Les deux derniers sont des
    métriques de performance.

    L'axe des λ est tracé à pas régulier avec des étiquettes explicites, et non
    en échelle logarithmique : λ = 0 — le point le plus important, celui qui
    redonne la baseline — n'existe pas en échelle log.

    Paramètres
    ----------
    lambdas : (k,) valeurs balayées
    resultats : dict {grandeur: (k, n_graines)}
    """
    panneaux = [
        ("biais_prix", "Biais de niveau du prix  |  diagnostic",
         "|biais| médian (€)", True),
        ("rmse_prix_forme", "Erreur de forme du prix  |  diagnostic",
         "RMSE après retrait du biais (€)", True),
        ("rmse_delta", "Erreur sur le delta  |  performance",
         "RMSE (sans dimension)", True),
        ("fraction_gamma_negatif", "Gamma négatif  |  performance",
         "fraction de la grille où Γ < 0", False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    x = np.arange(len(lambdas))

    for (grandeur, titre, ylabel, log_y), ax in zip(panneaux, axes):
        mat = np.asarray(resultats[grandeur], dtype=float)
        mediane = np.nanmedian(mat, axis=1)
        q1 = np.nanpercentile(mat, 25, axis=1)
        q3 = np.nanpercentile(mat, 75, axis=1)
        ax.fill_between(x, q1, q3, color=COULEURS["twin"], alpha=0.15, linewidth=0)
        ax.plot(x, mediane, "-", color=COULEURS["twin"], linewidth=1.8,
                marker="o", markersize=4.5)
        # λ = 0 est la baseline : on le signale, c'est le point de référence.
        ax.plot(x[0], mediane[0], marker="o", markersize=8, color=COULEURS["classique"],
                zorder=5)
        ax.annotate("λ = 0\n(baseline)", (x[0], mediane[0]),
                    textcoords="offset points", xytext=(6, 10), fontsize=7.5,
                    color=COULEURS["encre"])
        if log_y:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=-0.02)
            ax.axhline(0.0, color=COULEURS["exact"], linewidth=1, alpha=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in lambdas])
        _habiller(ax, titre, "λ (poids du terme différentiel)", ylabel)

    n_graines = np.asarray(resultats["rmse_delta"]).shape[1]
    fig.suptitle(
        f"Effet de λ — budget fixé à {taille_dataset} trajectoires, "
        f"médiane et écart inter-quartile sur {n_graines} graines",
        fontsize=12, color=COULEURS["exact"],
    )
    fig.tight_layout()
    fig.savefig(chemin, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return chemin


def figure_dimension(tailles, matrices: dict, chemin, dpi: int = 140):
    """Efficacité de données dans les deux régimes de la phase 5.

    Deux panneaux — cinq paramètres et panier de cinq actifs — à la MÊME échelle
    verticale, pour que l'écartement des courbes soit comparable d'un régime à
    l'autre. C'est cet écartement, et non le niveau des courbes, qui porte le
    résultat de la phase.

    Paramètres
    ----------
    matrices : {regime: {modele: {"rmse_delta": (k, g), ...}}}
    """
    titres = {
        "parametres": "Cinq paramètres (S, K, T, r, σ)",
        "panier": "Panier de cinq sous-jacents corrélés",
    }
    regimes = [r for r in ("parametres", "panier") if r in matrices]
    fig, axes = plt.subplots(1, len(regimes), figsize=(5.8 * len(regimes), 4.4),
                             sharey=True)
    axes = np.atleast_1d(axes)

    for ax, regime in zip(axes, regimes):
        for cle in ("classique", "twin"):
            if cle in matrices[regime]:
                _bande_mediane(ax, tailles, matrices[regime][cle]["rmse_delta"], cle)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _habiller(ax, titres.get(regime, regime),
                  "budget de trajectoires simulées",
                  "RMSE du delta (sans dimension)")

    axes[0].legend(frameon=False, fontsize=8, labelcolor=COULEURS["encre"])
    fig.suptitle(
        "Montée en dimension — médiane et écart inter-quartile sur les graines",
        fontsize=12, color=COULEURS["exact"],
    )
    fig.tight_layout()
    fig.savefig(chemin, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return chemin


def figure_pnl_couverture(pnl: dict, statistiques: dict, chemin, dpi: int = 140):
    """Distribution du PnL résiduel, un panneau par fréquence de rebalancement.

    Histogrammes en TRAIT et non en aplat : trois distributions largement
    superposées deviennent illisibles remplies, et c'est justement la
    comparaison de leurs largeurs et de leurs queues qui nous intéresse.

    Une même échelle horizontale sur les trois panneaux — sans quoi on
    comparerait des largeurs à des zooms différents, ce qui est exactement
    l'erreur à éviter ici.

    Paramètres
    ----------
    pnl : {n_pas: {strategie: (M,)}}
    statistiques : {n_pas: {strategie: dict de statistiques_pnl}}
    """
    frequences = sorted(pnl)
    etiquettes = {
        "analytique": "delta Black-Scholes (référence)",
        "classique": "delta du réseau classique",
        "twin": "delta du twin network",
    }
    couleurs = {
        "analytique": COULEURS["exact"],
        "classique": COULEURS["classique"],
        "twin": COULEURS["twin"],
    }
    styles = {"analytique": "-", "classique": "--", "twin": "-"}

    courts = {"analytique": "Black-Scholes", "classique": "classique", "twin": "twin"}

    # Même échelle horizontale sur les trois panneaux : c'est le rétrécissement
    # d'un panneau à l'autre qui porte le résultat. Bornes au centile 99.9 et
    # SANS écrêtage — écrêter empilerait les queues sur le dernier intervalle et
    # y créerait un pic qui n'existe pas.
    toutes = np.concatenate([v for f in frequences for v in pnl[f].values()])
    borne = float(np.percentile(np.abs(toutes), 99.9))
    bords = np.linspace(-borne, borne, 121)

    fig, axes = plt.subplots(1, len(frequences), figsize=(5.6 * len(frequences), 4.4),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, f in zip(axes, frequences):
        for cle in ("analytique", "classique", "twin"):
            if cle not in pnl[f]:
                continue
            # `density=True` : les stratégies de réseau mettent en commun 5
            # graines et comptent donc 5 fois plus de trajectoires que la
            # référence analytique. Sans normalisation, on comparerait des
            # effectifs au lieu de comparer des distributions.
            ax.hist(pnl[f][cle], bins=bords, histtype="step", linewidth=1.8,
                    density=True, color=couleurs[cle], linestyle=styles[cle],
                    label=etiquettes[cle])
        ax.axvline(0.0, color=COULEURS["encre"], linewidth=0.8, alpha=0.5)
        resume = "\n".join(
            f"{courts[c]:>13} : σ {statistiques[f][c]['ecart_type']:5.2f} €"
            f"   VaR99 {statistiques[f][c]['var']:5.2f} €"
            for c in ("analytique", "classique", "twin") if c in statistiques[f]
        )
        ax.text(0.98, 0.97, resume, transform=ax.transAxes, fontsize=7.5,
                va="top", ha="right", family="monospace", color=COULEURS["encre"])
        _habiller(ax, f"{f} rebalancements", "PnL résiduel (€)", "densité")

    axes[0].legend(frameon=False, fontsize=8, labelcolor=COULEURS["encre"],
                   loc="upper left")
    fig.suptitle(
        "PnL résiduel d'une couverture en delta — mêmes trajectoires et même "
        "prix de vente pour les trois stratégies",
        fontsize=12, color=COULEURS["exact"],
    )
    fig.tight_layout()
    fig.savefig(chemin, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return chemin


def figure_trois_panneaux(
    S, exact: dict, donnees_brutes, predictions: dict, tailles, resultats, chemin,
    n_demo: int, dpi: int = 140,
):
    """Figure à trois panneaux du prototype.

    1. nuage des labels bruités + prix exact + les deux prédictions
    2. delta prédit vs N(d1) — c'est ici que l'écart est flagrant
    3. la courbe d'efficacité de données (sur le delta)

    Paramètres
    ----------
    S : (m,) grille de spots
    exact : dict de la vérité terrain ("prix", "delta"), formes (m,)
    donnees_brutes : (S0, Y) du jeu de démonstration, formes (n_demo, 1)
    predictions : {"classique": (prix, delta), "twin": (prix, delta)}
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # --- 1. Le prix, et le nuage de labels dans lequel il est appris ---------
    S0_brut, Y_brut = donnees_brutes
    axes[0].scatter(
        S0_brut, Y_brut, s=4, alpha=0.25, color=COULEURS["labels"], linewidths=0,
        label="labels bruités (1 trajectoire)",
    )
    axes[0].plot(S, exact["prix"], color=COULEURS["exact"], linewidth=2,
                 label="Black-Scholes exact")
    for cle in ("classique", "twin"):
        axes[0].plot(S, predictions[cle][0], STYLES[cle], color=COULEURS[cle],
                     linewidth=1.8, label=ETIQUETTES[cle])
    _habiller(axes[0], f"Prix (budget = {n_demo} trajectoires)", "S₀", "prix du call (€)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=COULEURS["encre"])

    # --- 2. Le delta : le panneau qui décide ---------------------------------
    axes[1].plot(S, exact["delta"], color=COULEURS["exact"], linewidth=2,
                 label="delta exact N(d₁)")
    for cle in ("classique", "twin"):
        axes[1].plot(S, predictions[cle][1], STYLES[cle], color=COULEURS[cle],
                     linewidth=1.8, label=ETIQUETTES[cle])
    _habiller(axes[1], "Delta — l'écart y est flagrant", "S₀", "∂V/∂S")
    axes[1].legend(frameon=False, fontsize=8, labelcolor=COULEURS["encre"])

    # --- 3. L'efficacité de données sur le delta -----------------------------
    for cle in ("classique", "twin"):
        _bande_mediane(axes[2], tailles, resultats[cle]["rmse_delta"], cle)
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    _habiller(axes[2], "Efficacité de données (delta)",
              "budget de trajectoires simulées", "RMSE (sans dimension)")
    axes[2].legend(frameon=False, fontsize=8, labelcolor=COULEURS["encre"])

    fig.tight_layout()
    fig.savefig(chemin, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return chemin
