"""
Normalisation conjointe des entrées, des valeurs et des gradients.

POURQUOI C'EST LE POINT CRITIQUE DE LA MÉTHODE.

Les deux termes de la loss composite  L = MSE(V) + λ·MSE(∇V)  portent sur des
grandeurs d'échelles très différentes : sur notre domaine, V ~ 10 € et
∂V/∂S ~ 0.5. Deux ordres de grandeur. Sommés bruts, le terme de prix écrase le
terme différentiel et λ ne pilote plus rien : l'étude de pondération de la
phase 3 n'aurait aucun sens.

On travaille donc en variables centrées-réduites :

    x̃ = (x − μ_x)/σ_x        ỹ = (y − μ_y)/σ_y

La dérivée se transforme alors par simple règle de chaîne :

    ∂ỹ/∂x̃ = (∂ỹ/∂y)·(∂y/∂x)·(∂x/∂x̃) = (1/σ_y)·(∂y/∂x)·σ_x = (σ_x/σ_y)·∂y/∂x

Après cette mise à l'échelle, les deux termes de la loss sont sans dimension et
d'ordre 1 : λ = 1 signifie réellement « autant de poids au gradient qu'au prix ».

Les statistiques sont calculées SUR LE JEU D'ENTRAÎNEMENT UNIQUEMENT, à partir
des labels bruités. Aucune information de la vérité terrain analytique n'entre
ici — sinon il y aurait fuite de données et les résultats seraient trop beaux.
"""

from __future__ import annotations

import torch


class Normaliseur:
    """Centre-réduit (x, y) et met les gradients à l'échelle correspondante.

    Attributs
    ---------
    x_moy, x_ect : (d,) moyenne et écart-type des entrées
    y_moy, y_ect : (1,) moyenne et écart-type des labels de prix
    facteur      : (d,) = σ_x/σ_y, facteur d'échelle des dérivées
    """

    def __init__(self, X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-12):
        """Estime les statistiques sur le jeu d'entraînement.

        Paramètres
        ----------
        X : (n, d) entrées brutes
        Y : (n, 1) labels de prix bruts (payoffs d'une trajectoire)
        eps : garde-fou contre un écart-type nul (dataset dégénéré).
        """
        self.x_moy = X.mean(dim=0)
        self.x_ect = X.std(dim=0).clamp_min(eps)
        self.y_moy = Y.mean(dim=0)
        self.y_ect = Y.std(dim=0).clamp_min(eps)
        # σ_x/σ_y : c'est ce facteur, et lui seul, qui rend λ interprétable.
        self.facteur = self.x_ect / self.y_ect

    def normaliser(self, X=None, Y=None, dYdX=None):
        """Passe en variables normalisées.

        Formes : X (n, d), Y (n, 1), dYdX (n, d) -> mêmes formes.
        Les arguments omis (None) ressortent à None.
        """
        Xn = (X - self.x_moy) / self.x_ect if X is not None else None
        Yn = (Y - self.y_moy) / self.y_ect if Y is not None else None
        Dn = dYdX * self.facteur if dYdX is not None else None
        return Xn, Yn, Dn

    def denormaliser(self, Yn=None, Dn=None):
        """Repasse des variables normalisées aux unités d'origine (€, delta).

        Formes : Yn (n, 1), Dn (n, d) -> mêmes formes.
        """
        Y = Yn * self.y_ect + self.y_moy if Yn is not None else None
        D = Dn / self.facteur if Dn is not None else None
        return Y, D
