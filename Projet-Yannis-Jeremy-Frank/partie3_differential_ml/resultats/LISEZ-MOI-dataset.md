# Les données de la partie 3 — d'où elles viennent, comment les récupérer

Franck. Pour Jérémy et Yannis, parties 1 et 2.

> **Vous cherchez le jeu à cinq paramètres (S, K, T, r, σ) avec des prix propres ?**
> Ce n'est pas ici, c'est dans `../../donnees_communes/`. Voir
> `donnees_communes/PROTOCOLE_DONNEES.md` — domaine, schéma, découpe, et un point
> de repère chiffré pour la régression linéaire contre la polynomiale.
>
> Le présent document décrit ce qui est **propre à la partie 3** : des labels Monte
> Carlo volontairement bruités, et leurs dérivées.

---

## 1. Le principe : rien n'est stocké, tout se régénère

Le dépôt ne contient **aucun jeu de données**. Tout est reconstruit à la volée depuis
la graine unique du `config.yaml` (`graine: 42`). Deux raisons :

- un fichier versionné finit toujours par se désynchroniser du code qui l'a produit,
  et personne ne s'en aperçoit ;
- le protocole est déterministe, donc les fichiers se reconstruisent **à l'identique**.

```bash
cd partie3_differential_ml
python experiences/exporter_dataset.py                  # les trois fichiers (~2 s)
python experiences/exporter_dataset.py --seulement-5d   # le fichier 5D seul
```

Pour envoyer le tout :

```bash
zip -j donnees_partie3.zip resultats/dataset_partie3_*.csv resultats/LISEZ-MOI-dataset.md
```

---

## 2. Trois fichiers

|  | fichier | entrées | labels |
|---|---|---|---|
| ① | `dataset_partie3_reference_bs.csv` | S seul | **exacts** — grille de comparaison |
| ② | `dataset_partie3_trajectoires.csv` | S₀ seul | **bruités** + dérivée |
| ③ | `dataset_partie3_parametres_5d.csv` | S, K, T, r, σ | **bruités** + 5 dérivées |

**La distinction qui compte : labels exacts ou bruités.** Le fichier ① porte le prix
Black-Scholes en formule fermée — c'est ce qui sert à *mesurer* l'erreur. Les fichiers
② et ③ portent le payoff d'**une seule trajectoire Monte Carlo**. Ce n'est pas un
prix : c'est un tirage dont la *moyenne* est le prix.

---

## 3. Le fichier de comparaison finale — ①

200 points sur `S ∈ [60, 140]`, tous les autres paramètres figés au cas de référence
du groupe :

```
K = 100    T = 1 an    r = 0.05    σ = 0.20
Prix exact au spot 100 : 10.4506 €    delta : 0.63683    vega : 37.5240
```

Colonnes : `S, prix, delta, vega, gamma`.

C'est la **grille commune** : si nos trois parties tracent leur prix prédit et leur
delta prédit sur ces 200 points, les courbes se superposent directement et le tableau
de synthèse s'écrit tout seul.

---

## 4. Les fichiers d'entraînement — ② et ③, et pourquoi ils sont « moches »

Une ligne = **une trajectoire Monte Carlo**.

| colonne | contenu |
|---|---|
| `n_budget` | budget total de trajectoires du run (64 → 16 384) |
| `graine` | 42 à 61, les 20 répétitions indépendantes |
| `sous_ensemble` | `entrainement` (80 %) ou `validation` (20 %) |
| `S0` (ou `S, K, T, r, sigma`) | les entrées |
| `payoff_actualise` | `e^(−rT)·max(S_T − K, 0)` pour **cette seule** trajectoire |
| `delta_pathwise` (ou `dY_dS`, `dY_dK`, …) | ses dérivées par rapport aux entrées |

### ⚠️ À lire avant de tracer quoi que ce soit

**`payoff_actualise` n'est pas un prix.** Si vous tracez la colonne en fonction de
`S0`, vous obtenez un nuage très dispersé dont **plus de la moitié exactement à zéro**
(mesuré : 52,9 % sur le fichier ③) — les trajectoires qui finissent hors de la monnaie.

C'est **voulu**, et c'est tout le sujet de la partie 3. Chaque point est un estimateur
**non biaisé mais très bruité** du prix : sa moyenne conditionnelle est le vrai prix,
mais un tirage isolé en est loin. Le réseau retrouve la courbe en ajustant beaucoup de
points bruités. Moyenner plusieurs trajectoires par point coûterait autant de calcul
pour moins de points — l'inverse du but.

Contrôle de santé, si vous voulez vérifier que le fichier est sain :

```python
import pandas as pd
p = pd.read_csv("dataset_partie3_parametres_5d.csv")
p.payoff_actualise.mean()      # 22.54, erreur-type 0.32
# prix Black-Scholes aux mêmes points : 21.82
```

Soit un écart de **2,26 erreurs-types** : compatible avec l'absence de biais. Sur le
fichier ②, la même vérification se fait en groupant par tranches de `S0` — vous devez
retomber sur la courbe du fichier ①.

⚠️ **Piège pandas** : `p.T` n'est pas la colonne `T`, c'est la **transposée** du
DataFrame. Écrivez toujours `p["T"]`.

**Les colonnes de dérivées** valent `∂Y/∂S₀ = e^(−rT)·1_{S_T>K}·S_T/S₀` et ses
analogues. Elles ne sont **pas codées à la main** : elles sortent de la
différentiation automatique à travers le simulateur. C'est cette colonne
supplémentaire qui distingue la partie 3 — chaque trajectoire porte 1 + d informations
au lieu de 1.

### Filtrer un sous-ensemble

Le fichier ② contient **tous** les budgets et **toutes** les graines, ce qui sert à
tracer la courbe erreur / taille de jeu. Pour un entraînement unique :

```python
d = pd.read_csv("dataset_partie3_trajectoires.csv")
jeu   = d[(d.n_budget == 16384) & (d.graine == 42)]
train = jeu[jeu.sous_ensemble == "entrainement"]
val   = jeu[jeu.sous_ensemble == "validation"]
```

---

## 5. Domaines

Le fichier ③ est tiré du **domaine commun** défini dans
`donnees_communes/PROTOCOLE_DONNEES.md` — strike en moneyness, `K = m·S` avec
`m ∈ [0.7, 1.3]`. Le tirage passe par `src/dimension.py::tirer_parametres`, point
d'entrée unique : données d'entraînement, points de test et fichier exporté sortent
tous de là.

Les fichiers ① et ② vivent sur le régime à une variable, `S₀ ~ U[50, 150]`, marché
figé au cas de référence.

---

## 6. Deux règles de protocole

1. **La formule fermée ne sert jamais de label d'entraînement en partie 3.** Elle
   n'apparaît qu'au moment de mesurer. Sinon on ne saurait plus si le modèle a appris
   ou recopié — et la méthode ne serait pas transposable à un produit sans formule
   fermée, ce qui est tout son intérêt.
2. **La RMSE est en euros**, pas en pourcentage. Rapportez-la à côté du prix moyen
   (≈ 22 € sur le domaine à cinq paramètres, 10,45 € au cas de référence), sinon le
   chiffre ne veut rien dire.

---

## 7. En cas de doute

Ces fichiers sortent d'un seul script, `experiences/exporter_dataset.py`, qui passe
par les **mêmes points d'entrée** que les scripts d'expérience. Ce que vous recevez
est donc exactement ce sur quoi mes modèles ont été entraînés, et non une seconde
génération qui finirait par en différer.

Si un chiffre vous paraît faux, relancez l'export : il est déterministe.
