"""
Le twin network.

CE QU'EST LE « JUMEAU ». Il n'y a qu'un seul réseau, avec un seul jeu de poids.
Le jumeau est son propre graphe de rétropropagation : le forward produit la
valeur V, le passage arrière symbolique produit ∇V, et les deux vivent dans le
MÊME graphe de calcul. C'est ce qui permet d'écrire une loss sur ∇V et de la
rétropropager jusqu'aux poids.

DEUX CONTRAINTES ARCHITECTURALES, ET LEUR RAISON.

1. ACTIVATION LISSE OBLIGATOIRE (Softplus, tanh ou SiLU).
   Avec un ReLU, le réseau est affine par morceaux : sa dérivée première est
   constante par morceaux (le delta prédit serait en escalier) et sa dérivée
   seconde est nulle presque partout (gamma identiquement nul). Comme on
   entraîne précisément SUR des dérivées, la loss différentielle n'aurait plus
   de gradient exploitable par rapport à la position des ruptures. `construire`
   refuse donc explicitement `relu`.

2. create_graph=True DANS LE FORWARD.
   `autograd.grad` construit par défaut un résultat détaché : ∇V serait une
   simple constante numérique. La loss différentielle aurait alors une dérivée
   nulle par rapport aux poids, et l'on entraînerait silencieusement un réseau
   classique tout en croyant faire du differential ML. `create_graph=True`
   demande à autograd de garder le graphe de la dérivée elle-même, donc de
   rendre ∇V différentiable en fonction des poids. C'est la ligne sans laquelle
   toute la partie 3 se réduit à sa baseline.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# Seules des activations C^∞ (ou au moins C^1 avec dérivée continue) sont
# admises : on va dériver le réseau, puis dériver cette dérivée.
ACTIVATIONS_LISSES = {
    "softplus": nn.Softplus,
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
}


class ReseauJumeau(nn.Module):
    """Perceptron multicouche dont le forward renvoie (V, ∇V).

    La même classe sert au twin network ET à la baseline classique : la
    différence entre les deux modèles se joue uniquement dans la loss
    (cf. `entrainement.entrainer`). Toute autre différence invaliderait la
    comparaison.
    """

    def __init__(
        self,
        n_entrees: int = 1,
        n_neurones: int = 32,
        n_couches: int = 4,
        activation: str = "softplus",
    ):
        """Construit un MLP `n_entrees -> [n_neurones] × n_couches -> 1`.

        Paramètres
        ----------
        n_couches : nombre de couches CACHÉES.
        activation : clé de `ACTIVATIONS_LISSES`. "relu" lève une erreur.
        """
        super().__init__()
        cle = activation.lower()
        if cle not in ACTIVATIONS_LISSES:
            raise ValueError(
                f"Activation '{activation}' refusée. La méthode entraîne le "
                f"réseau sur ses propres dérivées : une activation non lisse "
                f"(ReLU en particulier) donne un delta en escalier et un gamma "
                f"nul presque partout. Choisir parmi "
                f"{sorted(ACTIVATIONS_LISSES)}."
            )
        fabrique = ACTIVATIONS_LISSES[cle]

        couches: list[nn.Module] = [nn.Linear(n_entrees, n_neurones), fabrique()]
        for _ in range(n_couches - 1):
            couches += [nn.Linear(n_neurones, n_neurones), fabrique()]
        couches += [nn.Linear(n_neurones, 1)]
        self.net = nn.Sequential(*couches)

    def forward(self, x: torch.Tensor):
        """Passe avant + passe arrière symbolique.

        Paramètres
        ----------
        x : (n, d) entrées NORMALISÉES.

        Retour
        ------
        y    : (n, 1) valeur prédite, normalisée
        dydx : (n, d) gradient de y par rapport à x, dans les mêmes variables
               normalisées.

        `torch.enable_grad()` force la construction du graphe même sous un
        `torch.no_grad()` englobant : sans lui, toute évaluation en mode
        inférence renverrait un gradient vide.
        """
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            y = self.net(x)
            (dydx,) = torch.autograd.grad(
                y,
                x,
                grad_outputs=torch.ones_like(y),
                create_graph=True,  # ESSENTIEL : rend ∇V différentiable en les poids
            )
        return y, dydx


def construire(
    cfg: dict,
    n_entrees: int = 1,
    dispositif: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> ReseauJumeau:
    """Instancie le réseau décrit par la configuration.

    L'initialisation des poids consomme le flux aléatoire de torch : pour que
    la baseline et le twin network partent des MÊMES poids, appeler
    `config.fixer_graine` juste avant chaque construction.
    """
    par = cfg["reseau"]
    modele = ReseauJumeau(
        n_entrees=n_entrees,
        n_neurones=par["n_neurones"],
        n_couches=par["n_couches"],
        activation=par["activation"],
    )
    return modele.to(device=dispositif or torch.device("cpu"), dtype=dtype)
