"""
Differential Machine Learning appliqué au pricing d'un call européen.
Référence : Huge & Savine (Danske Bank, 2020), "Differential Machine Learning".

Principe : chaque échantillon d'entraînement porte un prix ET son gradient,
obtenus par autodiff à travers le simulateur Monte Carlo. La loss est composite.
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# 1. VÉRITÉ TERRAIN ANALYTIQUE (validation uniquement, jamais pour entraîner)
# =============================================================================

def bs_price(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_delta(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return norm.cdf(d1)


# =============================================================================
# 2. SIMULATEUR MONTE CARLO DIFFÉRENTIABLE
# =============================================================================
# Une seule trajectoire par échantillon. Le payoff actualisé est un estimateur
# NON BIAISÉ mais TRÈS BRUITÉ du prix. L'autodiff à travers le simulateur donne
# la dérivée pathwise, elle aussi non biaisée et bruitée.
#
# Analytiquement, pour un call :
#     dY/dS0 = e^(-rT) * 1_{S_T > K} * S_T / S0
# On ne code pas cette formule : on laisse autograd la retrouver. C'est ce qui
# rend la méthode générique (produit exotique, panier, modèle non-BS...).

def generer_donnees(n_samples, K=100.0, T=1.0, r=0.05, sigma=0.2,
                    S_min=50.0, S_max=150.0):
    """Retourne X (spots), Y (payoffs bruités), dYdX (deltas pathwise bruités)."""
    S0 = torch.rand(n_samples, 1, device=DEVICE) * (S_max - S_min) + S_min
    S0.requires_grad_(True)

    Z = torch.randn(n_samples, 1, device=DEVICE)
    S_T = S0 * torch.exp((r - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * Z)
    payoff = torch.exp(torch.tensor(-r * T)) * torch.clamp(S_T - K, min=0.0)

    # Dérivée pathwise par autodiff à travers le simulateur
    dYdX = torch.autograd.grad(payoff, S0,
                               grad_outputs=torch.ones_like(payoff))[0]

    return S0.detach(), payoff.detach(), dYdX.detach()


# =============================================================================
# 3. NORMALISATION
# =============================================================================
# Point critique. V ~ 10 et dV/dS ~ 0.5 : deux ordres de grandeur d'écart.
# Sans normalisation, lambda n'a aucun sens interprétable.
# En variables centrées-réduites :  d(y_tilde)/d(x_tilde) = (sigma_x/sigma_y) * dy/dx

class Normaliseur:
    def __init__(self, X, Y, dYdX):
        self.x_mean, self.x_std = X.mean(0), X.std(0)
        self.y_mean, self.y_std = Y.mean(0), Y.std(0)
        self.lam = self.x_std / self.y_std          # facteur de changement d'échelle

    def normaliser(self, X, Y=None, dYdX=None):
        Xn = (X - self.x_mean) / self.x_std
        Yn = (Y - self.y_mean) / self.y_std if Y is not None else None
        Dn = dYdX * self.lam if dYdX is not None else None
        return Xn, Yn, Dn

    def denormaliser(self, Yn, Dn=None):
        Y = Yn * self.y_std + self.y_mean
        D = Dn / self.lam if Dn is not None else None
        return Y, D


# =============================================================================
# 4. TWIN NETWORK
# =============================================================================
# Un seul réseau. Le "jumeau" est son graphe de backpropagation : le forward
# produit V, le backward symbolique produit grad(V), et les deux vivent dans le
# MÊME graphe de calcul. D'où create_graph=True — sans quoi la loss sur le
# gradient n'aurait aucun chemin de retour vers les poids.

class TwinNet(nn.Module):
    def __init__(self, n_in=1, n_hidden=32, n_layers=4):
        super().__init__()
        couches = [nn.Linear(n_in, n_hidden), nn.Softplus()]
        for _ in range(n_layers - 1):
            couches += [nn.Linear(n_hidden, n_hidden), nn.Softplus()]
        couches += [nn.Linear(n_hidden, 1)]
        self.net = nn.Sequential(*couches)
        # Softplus et NON ReLU : la dérivée d'un ReLU est une marche d'escalier,
        # le delta prédit serait constant par morceaux et le gamma nul partout.

    def forward(self, x):
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            y = self.net(x)
            dydx = torch.autograd.grad(
                y, x,
                grad_outputs=torch.ones_like(y),
                create_graph=True,      # ESSENTIEL pour l'entraînement différentiel
            )[0]
        return y, dydx


# =============================================================================
# 5. ENTRAÎNEMENT
# =============================================================================

def entrainer(X, Y, dYdX, lam=1.0, differentiel=True, epochs=300, lr=1e-3):
    """lam = 0 ou differentiel=False  ->  réseau classique (baseline)."""
    norm_ = Normaliseur(X, Y, dYdX)
    Xn, Yn, Dn = norm_.normaliser(X, Y, dYdX)

    modele = TwinNet(n_in=X.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(modele.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mse = nn.MSELoss()

    n = Xn.shape[0]
    taille_batch = min(256, n)

    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, taille_batch):
            idx = perm[i:i + taille_batch]
            y_pred, d_pred = modele(Xn[idx])

            perte = mse(y_pred, Yn[idx])
            if differentiel:
                perte = perte + lam * mse(d_pred, Dn[idx])

            opt.zero_grad()
            perte.backward()
            opt.step()
        sched.step()

    return modele, norm_


def predire(modele, norm_, S_grille):
    X = torch.tensor(S_grille, dtype=torch.float32,
                     device=DEVICE).reshape(-1, 1)
    Xn, _, _ = norm_.normaliser(X)
    y_n, d_n = modele(Xn)
    y, d = norm_.denormaliser(y_n.detach(), d_n.detach())
    return y.cpu().numpy().ravel(), d.cpu().numpy().ravel()


# =============================================================================
# 6. PROTOCOLE EXPÉRIMENTAL
# =============================================================================

K, T, r, sigma = 100.0, 1.0, 0.05, 0.2
S_test = np.linspace(60, 140, 200)
prix_exact = bs_price(S_test, K, T, r, sigma)
delta_exact = bs_delta(S_test, K, T, r, sigma)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def experience_taille_dataset(tailles=(64, 128, 256, 512, 1024, 4096, 16384)):
    """LE graphe de la partie 3 : erreur vs nombre de trajectoires."""
    res = {"classique": [], "differentiel": [],
           "classique_delta": [], "differentiel_delta": []}

    for n in tailles:
        X, Y, D = generer_donnees(n, K, T, r, sigma)

        m_std, nrm_std = entrainer(X, Y, D, differentiel=False)
        p_std, d_std = predire(m_std, nrm_std, S_test)

        m_dif, nrm_dif = entrainer(X, Y, D, differentiel=True, lam=1.0)
        p_dif, d_dif = predire(m_dif, nrm_dif, S_test)

        res["classique"].append(rmse(p_std, prix_exact))
        res["differentiel"].append(rmse(p_dif, prix_exact))
        res["classique_delta"].append(rmse(d_std, delta_exact))
        res["differentiel_delta"].append(rmse(d_dif, delta_exact))

        print(f"n={n:6d} | prix : std {res['classique'][-1]:6.3f} € "
              f"vs diff {res['differentiel'][-1]:6.3f} €   ||  "
              f"delta : std {res['classique_delta'][-1]:6.4f} "
              f"vs diff {res['differentiel_delta'][-1]:6.4f}")

    return tailles, res


def tracer(tailles, res, n_demo=1024):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    X, Y, D = generer_donnees(n_demo, K, T, r, sigma)
    m_std, n_std = entrainer(X, Y, D, differentiel=False)
    m_dif, n_dif = entrainer(X, Y, D, differentiel=True)
    p_std, d_std = predire(m_std, n_std, S_test)
    p_dif, d_dif = predire(m_dif, n_dif, S_test)

    ax[0].scatter(X.cpu().numpy(), Y.cpu().numpy(), s=3, alpha=.15,
                  color="grey", label="labels bruités (1 trajectoire)")
    ax[0].plot(S_test, prix_exact, "k", lw=2, label="Black-Scholes exact")
    ax[0].plot(S_test, p_std, "r--", label="réseau classique")
    ax[0].plot(S_test, p_dif, "b", label="twin network")
    ax[0].set_title(f"Prix (n = {n_demo} trajectoires)")
    ax[0].set_xlabel("S"); ax[0].set_ylabel("prix du call"); ax[0].legend()

    ax[1].plot(S_test, delta_exact, "k", lw=2, label="Delta exact")
    ax[1].plot(S_test, d_std, "r--", label="réseau classique")
    ax[1].plot(S_test, d_dif, "b", label="twin network")
    ax[1].set_title("Delta — c'est ici que l'écart est flagrant")
    ax[1].set_xlabel("S"); ax[1].legend()

    ax[2].loglog(tailles, res["classique"], "ro-", label="classique")
    ax[2].loglog(tailles, res["differentiel"], "bo-", label="differential ML")
    ax[2].set_title("RMSE prix vs taille du dataset")
    ax[2].set_xlabel("nombre de trajectoires"); ax[2].set_ylabel("RMSE (€)")
    ax[2].grid(True, which="both", alpha=.3); ax[2].legend()

    plt.tight_layout()
    plt.savefig("differential_ml_resultats.png", dpi=140)
    plt.show()


# =============================================================================
# 7. VALIDATION PRÉALABLE (à faire tourner AVANT toute expérience)
# =============================================================================

def valider_simulateur(n=2_000_000):
    """Le simulateur doit converger vers la formule fermée. Sinon, tout est faux."""
    X, Y, D = generer_donnees(n, K, T, r, sigma, S_min=99.999, S_max=100.001)
    print(f"Prix   MC : {Y.mean():.4f} €   | BS analytique : "
          f"{bs_price(100., K, T, r, sigma):.4f} €")
    print(f"Delta  MC : {D.mean():.4f}     | BS analytique : "
          f"{bs_delta(100., K, T, r, sigma):.4f}")


if __name__ == "__main__":
    print("--- Validation du simulateur ---")
    valider_simulateur()
    print("\n--- Efficacité de données ---")
    tailles, res = experience_taille_dataset()
    tracer(tailles, res)
