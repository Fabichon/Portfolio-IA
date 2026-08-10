# Les données du projet — d'où elles viennent, comment les récupérer

Franck (partie 3). Pour Jérémy et Yannis, parties 1 et 2.

---

## 1. Le principe : rien n'est stocké, tout se régénère

Le dépôt ne contient **aucun jeu de données**. Tout est reconstruit à la volée
depuis la graine unique du `config.yaml` (`graine: 42`). Deux raisons :

- un fichier versionné finit toujours par se désynchroniser du code qui l'a
  produit, et personne ne s'en aperçoit ;
- le protocole est déterministe, donc les fichiers se reconstruisent **à
  l'identique** — même machine ou non.

Une seule commande matérialise les fichiers, uniquement pour les échanger :

```bash
cd partie3_differential_ml
python experiences/exporter_dataset.py                  # les quatre fichiers (~2 s)
python experiences/exporter_dataset.py --seulement-5d   # les deux fichiers 5D seuls
```

Pour envoyer le tout :

```bash
zip -j donnees_partie3.zip resultats/dataset_partie3_*.csv resultats/LISEZ-MOI-dataset.md
```

---

## 2. Ce qu'il y a dedans : quatre fichiers, deux familles

|  | fichier | entrées | labels | pour qui |
|---|---|---|---|---|
| ① | `dataset_partie3_reference_5d.csv` | **S, K, T, r, σ** | **exacts** | **parties 1 et 2** |
| ② | `dataset_partie3_reference_bs.csv` | S seul | exacts | comparaison des trois parties |
| ③ | `dataset_partie3_trajectoires.csv` | S₀ seul | bruités + dérivée | partie 3 (1D) |
| ④ | `dataset_partie3_parametres_5d.csv` | S, K, T, r, σ | bruités + 5 dérivées | partie 3 (dimension 5) |

**La distinction qui compte : labels exacts ou bruités.**

- Les fichiers ① et ② portent le prix **Black-Scholes en formule fermée**. C'est
  une vérité terrain propre, c'est ce qu'on utilise pour *mesurer* l'erreur, et
  c'est ce qu'il faut pour ajuster une régression.
- Les fichiers ③ et ④ portent le payoff d'**une seule trajectoire Monte Carlo**.
  Ce n'est pas un prix : c'est un tirage dont la *moyenne* est le prix. C'est le
  sujet même de la partie 3 (voir §5), et ce n'est pas ce que vous cherchez.

---

## 3. Le fichier pour Jérémy et Yannis — ①

> *« Si je veux remplacer Black-Scholes avec mon ML il me faut les données de
> S₀, K, T, r et σ, surtout si je veux comparer la version polynomiale avec la
> version linéaire. »*

C'est exactement ce fichier. **10 000 points**, tirés uniformément dans le pavé
des cinq paramètres, avec le prix exact et toutes les sensibilités.

| colonne | contenu |
|---|---|
| `sous_ensemble` | `entrainement` (8 000) ou `test` (2 000) |
| `S`, `K`, `T`, `r`, `sigma` | les cinq entrées — **c'est votre X** |
| `prix` | prix Black-Scholes exact — **c'est votre y** |
| `delta` | ∂V/∂S |
| `dV_dK` | ∂V/∂K (négative : un strike plus haut vaut moins cher) |
| `dV_dT` | ∂V/∂T — attention, **maturité résiduelle**, donc l'opposé du thêta d'un desk |
| `rho` | ∂V/∂r |
| `vega` | ∂V/∂σ, **par unité de vol** (les desks divisent souvent par 100) |
| `gamma` | ∂²V/∂S² — la courbure, le sujet du projet |

**Domaine d'échantillonnage** (à valider ensemble, c'est de la partie 0) :

```
S ∈ [50, 150]    K ∈ [50, 150]    T ∈ [0.25, 2]    r ∈ [0, 0.10]    σ ∈ [0.05, 0.60]
```

Le strike varie indépendamment du spot : le jeu couvre donc des options très
dans et très hors de la monnaie, pas seulement le voisinage de la monnaie.

### Pourquoi la colonne `sous_ensemble` est déjà écrite dans le fichier

Si chacun découpe son train/test de son côté, nos trois RMSE ne sont plus
comparables et l'écart entre nos méthodes passera pour un effet de méthode alors
que c'est un effet de découpe. La découpe est donc **dans le fichier**. Mesurez
sur `test`, apprenez sur `entrainement`.

### Prise en main

```python
import pandas as pd
d = pd.read_csv("dataset_partie3_reference_5d.csv")
tr = d[d.sous_ensemble == "entrainement"]
te = d[d.sous_ensemble == "test"]

X_tr = tr[["S", "K", "T", "r", "sigma"]].to_numpy()
y_tr = tr["prix"].to_numpy()
```

⚠️ **Piège pandas** : `d.T` n'est pas la colonne `T`, c'est la **transposée** du
DataFrame. Écrivez toujours `d["T"]`. Je m'y suis fait prendre en écrivant ce
document.

### Ce que ça donne, pour que vous ayez un point de repère

Moindres carrés ordinaires, RMSE sur les 2 000 points de test :

| modèle | nb de termes | RMSE test |
|---|---|---|
| linéaire | 6 | **8.82 €** |
| polynomial degré 2 | 21 | **2.65 €** |
| polynomial degré 3 | 56 | 1.62 € |

Le passage au degré 2 divise l'erreur par 3,3. C'est le résultat que la partie 1
doit montrer : **la performance ne vient pas de l'algorithme mais de
l'information qu'on lui donne**. Si vous trouvez des ordres de grandeur très
différents, il y a un problème de normalisation ou de domaine, pas de méthode.

À noter tout de même : le même degré 2 ajusté **sur le seul spot**, paramètres
figés (fichier ②), tombe à **0,46 €**. En dimension 5 il plafonne à 2,65 €, six
fois pire, alors qu'on lui a donné cinq fois plus de variables. La raison est
qu'à cinq entrées il faudrait deviner *quels* termes croisés ajouter. C'est
précisément la limite qui justifie les parties 2 et 3, et elle se lit dans ces
deux chiffres.

---

## 4. Le fichier de comparaison finale — ②

`dataset_partie3_reference_bs.csv`, 200 points sur `S ∈ [60, 140]`, tous les
autres paramètres figés au cas de référence :

```
K = 100    T = 1 an    r = 0.05    σ = 0.20
Prix exact au spot 100 : 10.4506 €    delta : 0.63683    vega : 37.5240
```

Colonnes : `S, prix, delta, vega, gamma`.

C'est la **grille commune** : si nos trois parties tracent leur prix prédit et
leur delta prédit sur ces 200 points, les courbes se superposent directement et
le tableau de synthèse s'écrit tout seul.

---

## 5. Les fichiers de la partie 3 — ③ et ④, et pourquoi ils sont « moches »

`dataset_partie3_trajectoires.csv` (490 240 lignes, 24 Mo) et
`dataset_partie3_parametres_5d.csv` (32 768 lignes, 4 Mo).

Une ligne = **une trajectoire Monte Carlo**.

| colonne | contenu |
|---|---|
| `n_budget` | budget total de trajectoires du run (64 → 16 384) |
| `graine` | 42 à 61, les 20 répétitions indépendantes |
| `sous_ensemble` | `entrainement` (80 %) ou `validation` (20 %) |
| `S0` (ou `S, K, T, r, sigma`) | les entrées |
| `payoff_actualise` | `e^(−rT)·max(S_T − K, 0)` pour **cette seule** trajectoire |
| `delta_pathwise` (ou `dY_dS`…) | sa dérivée par rapport à l'entrée |

### ⚠️ À lire avant de tracer quoi que ce soit

**`payoff_actualise` n'est pas un prix.** Si vous tracez la colonne en fonction
de `S0`, vous obtenez un nuage très dispersé dont **la moitié exactement à
zéro** (mesuré : 50,1 % sur le fichier ④) — les trajectoires qui finissent hors
de la monnaie.

C'est **voulu**, et c'est tout le sujet de la partie 3. Chaque point est un
estimateur **non biaisé mais très bruité** du prix : sa moyenne conditionnelle
est le vrai prix, mais un tirage isolé en est loin. Le réseau retrouve la courbe
en ajustant beaucoup de points bruités. Moyenner plusieurs trajectoires par
point coûterait autant de calcul pour moins de points — l'inverse du but.

Contrôle de santé, si vous voulez vérifier que le fichier est sain :

```python
# la moyenne des payoffs doit retomber sur la moyenne des prix exacts
p = pd.read_csv("dataset_partie3_parametres_5d.csv")
p.payoff_actualise.mean()      # 24.70, erreur-type 0.24
# prix Black-Scholes aux mêmes points :  24.37
```

Soit un écart de **1,35 erreur-type** : compatible avec l'absence de biais. Sur
le fichier 1D, la même vérification se fait en groupant par tranches de `S0` —
vous devez retomber sur la courbe du fichier ②.

**Les colonnes de dérivées** valent `∂Y/∂S₀ = e^(−rT)·1_{S_T>K}·S_T/S₀` et ses
analogues. Elles ne sont **pas codées à la main** : elles sortent de la
différentiation automatique à travers le simulateur. C'est cette colonne
supplémentaire qui distingue la partie 3 — chaque trajectoire porte 1 + d
informations au lieu de 1.

### Filtrer un sous-ensemble

Le fichier ③ contient **tous** les budgets et **toutes** les graines, ce qui sert
à tracer la courbe erreur / taille de jeu. Pour un entraînement unique :

```python
d = pd.read_csv("dataset_partie3_trajectoires.csv")
jeu   = d[(d.n_budget == 16384) & (d.graine == 42)]
train = jeu[jeu.sous_ensemble == "entrainement"]
val   = jeu[jeu.sous_ensemble == "validation"]
```

---

## 6. Trois règles de protocole, pour que la synthèse tienne

1. **La formule fermée ne sert jamais de label d'entraînement en partie 3.** Elle
   n'apparaît qu'au moment de mesurer. Sinon on ne saurait plus si le modèle a
   appris ou recopié — et la méthode ne serait pas transposable à un produit sans
   formule fermée, ce qui est tout son intérêt.
2. **Même domaine, même grille de test, même découpe** pour les trois parties.
   C'est ce que la partie 0 devait verrouiller ; les colonnes `sous_ensemble`
   sont là pour ça.
3. **La RMSE est en euros**, pas en pourcentage. `sqrt(mean_squared_error)` d'un
   prix donne des euros. Rapportez-la à côté du prix moyen (23,7 € sur le
   domaine 5D, 10,45 € au cas de référence) sinon le chiffre ne veut rien dire.

---

## 7. En cas de doute

Tous ces fichiers sortent d'un seul script, `experiences/exporter_dataset.py`,
qui passe par les **mêmes points d'entrée** que les scripts d'expérience. Ce que
vous recevez est donc exactement ce sur quoi mes modèles ont été entraînés, et
non une seconde génération qui finirait par en différer.

Si un chiffre vous paraît faux, relancez l'export : il est déterministe, vous
devez retrouver les mêmes octets.
