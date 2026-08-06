# Données de la partie 3 — Differential Machine Learning

Franck. Pour Yannis et Jérémy, parties 1 et 2.

## Paramètres communs aux trois parties

```
K = 100      T = 1 an      r = 0.05      sigma = 0.20
Call européen, Black-Scholes
Prix exact au spot 100 : 10.4506 €   delta : 0.63683   vega : 37.5240
Graine : 42
```

---

## Fichier 1 — `dataset_partie3_reference_bs.csv`  (11 Ko)

**C'est le fichier à utiliser pour comparer nos trois parties.** Vérité terrain
analytique sur la grille d'évaluation commune.

| colonne | contenu |
|---|---|
| `S` | spot, 200 points régulièrement espacés sur [60, 140] |
| `prix` | prix Black-Scholes du call |
| `delta` | ∂prix/∂S = N(d₁) |
| `vega` | ∂prix/∂σ |
| `gamma` | ∂²prix/∂S² |

Si vous évaluez vos modèles sur cette grille, nos chiffres seront directement
comparables aux vôtres.

---

## Fichier 2 — `dataset_partie3_trajectoires.csv`  (24 Mo, 490 240 lignes)

Les données d'**entraînement**. Une ligne = **une trajectoire Monte Carlo**.

| colonne | contenu |
|---|---|
| `n_budget` | budget total de trajectoires du run (64 → 16384) |
| `graine` | 42 à 61, les 20 répétitions indépendantes |
| `sous_ensemble` | `entrainement` (80 %) ou `validation` (20 %) |
| `S0` | spot initial, tiré uniformément sur [50, 150] |
| `payoff_actualise` | e^(−rT) · max(S_T − K, 0) pour **cette seule** trajectoire |
| `delta_pathwise` | sa dérivée par rapport à S₀ |

### ⚠️ À lire avant de tracer quoi que ce soit

**`payoff_actualise` n'est PAS un prix Black-Scholes.** Si vous tracez la colonne
en fonction de `S0`, vous obtiendrez un nuage très dispersé, pas une jolie
courbe — dont une grande partie exactement à zéro (les trajectoires qui finissent
hors de la monnaie).

C'est **voulu**, et c'est tout le sujet de la partie 3. Chaque point est un
estimateur **non biaisé mais très bruité** du prix : sa moyenne conditionnelle à
S₀ est le vrai prix, mais une trajectoire isolée en est loin. Le réseau retrouve
la courbe en ajustant beaucoup de points bruités. Moyenner plusieurs
trajectoires par point coûterait autant de calcul pour moins de points.

Si vous voulez vérifier que les données sont saines : groupez par tranches de
`S0` et prenez la moyenne de `payoff_actualise` par tranche — vous devez
retomber sur la courbe Black-Scholes du fichier 1.

**`delta_pathwise`** vaut `e^(−rT) · 1_{S_T > K} · S_T / S₀`. Il n'est pas codé à
la main : il sort de la différentiation automatique à travers le simulateur.
C'est cette colonne supplémentaire qui distingue la partie 3 des parties 1 et 2 —
chaque trajectoire porte deux informations au lieu d'une.

---

## Comment choisir un sous-ensemble

Le fichier contient **tous** les budgets et **toutes** les graines, ce qui sert à
la courbe d'efficacité de données. Pour un entraînement unique, filtrez :

```python
import pandas as pd
d = pd.read_csv("dataset_partie3_trajectoires.csv")

# un jeu de 16384 trajectoires, première graine
jeu = d[(d.n_budget == 16384) & (d.graine == 42)]
train = jeu[jeu.sous_ensemble == "entrainement"]
val   = jeu[jeu.sous_ensemble == "validation"]
```

---

## Régénération

Rien de tout ceci n'a besoin d'être stocké : tout se reconstruit à l'identique
depuis la graine du `config.yaml`.

```bash
python experiences/exporter_dataset.py
```
