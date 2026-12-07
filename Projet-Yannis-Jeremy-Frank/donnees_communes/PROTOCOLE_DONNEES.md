# Protocole de données — partie 0

Jérémie Andry, Yannis, Franck Danielou.
Franck est responsable de la génération et de la gestion des données.

Ce document est le **contrat**. Tant que les trois parties ne s'y conforment pas, un
écart mesuré entre nos trois méthodes est indiscernable d'un écart entre nos trois
jeux de données — et le tableau de synthèse de la partie 4 ne veut rien dire.

Le cadrage prévoyait de figer ce protocole *avant* tout code. Ça n'a pas été fait ;
ce document le fait après coup, et c'est ce qui a imposé le travail de reprise décrit
en §6. Autant l'écrire dans le rapport de groupe plutôt que le masquer.

---

## 1. Le domaine commun

```
S        ~ U[50, 150]
moneyness ~ U[0.7, 1.3]        et  K = moneyness × S
T        ~ U[0.25, 2]           années
r        ~ U[0.01, 0.08]
sigma    ~ U[0.10, 0.80]
```

**Le strike se tire en moneyness, pas indépendamment du spot.** Tirer `S` et `K`
séparément dans [50, 150] produit des options que personne ne cote — un spot de 150
contre un strike de 50 vaut son intrinsèque, delta 1, aucune courbure — qui
n'apprennent rien au modèle et pèsent lourd dans une RMSE exprimée en euros.

**Le tirage est continu.** Un tirage entier, comme dans la première version du
générateur, ne donnait que **7 valeurs de moneyness** et **8 de taux** : le couple
`(S, K)` ne vivait que sur 707 combinaisons, et rien n'aurait mesuré si un modèle
généralise à une moneyness de 0,85 — direction jamais testée. Les bornes, elles, sont
inchangées.

### Régime à une variable

Second jeu, pour le banc d'essai contrôlé : seul le spot bouge, marché figé au **cas
de référence du groupe**.

```
S ~ U[50, 150]     K = 100     T = 1     r = 0.05     sigma = 0.20
```

C'est exactement le domaine 1D de la partie 3, donc les deux se comparent directement.

---

## 2. Le cas de référence et la porte de validation

```
S = K = 100     T = 1     r = 5 %     sigma = 20 %
prix 10.4506 €     delta 0.63683     vega 37.5240
```

> **Tout générateur doit rendre 10.4506 € à 10⁻³ près sur ce cas, et refuser
> d'écrire quoi que ce soit si ce n'est pas le cas.**

```bash
python generateur_crank_nicolson.py --porte-seulement
```

Cette porte n'est pas une formalité : le générateur d'origine la passait
(10.4502 € à n = 1000) tout en produisant des labels faux de plusieurs euros ailleurs
dans le domaine. Elle est nécessaire mais **pas suffisante** — d'où le test de
conformité du §5, qui vérifie tout le domaine et pas un seul point.

---

## 3. Reproductibilité, découpe, format

| | règle |
|---|---|
| Graine | **42**, unique, en tête du générateur |
| Découpe | **80 / 20**, `entrainement` / `test`, **écrite dans le fichier** |
| Format | **SQLite et CSV**, écrits par la même passe du même script |
| Idempotence | relancer le générateur **remplace** les tables, ne les empile pas |

**La découpe est dans le fichier, ce n'est pas un détail.** Si chacun découpe de son
côté, nos trois RMSE ne sont plus comparables : l'écart entre nos méthodes se confond
avec l'écart entre nos découpes. On apprend sur `entrainement`, on mesure sur `test`.

---

## 4. Schéma des fichiers

Tables `options_aleatoires` (domaine commun) et `options_fixes` (régime à une
variable), même schéma.

| colonne | rôle |
|---|---|
| `sous_ensemble` | `entrainement` ou `test` |
| `s_0`, `k`, `t`, `r`, `sigma` | **les cinq features, et rien d'autre** |
| `moneyness` | `k / s_0`, redondant, pour filtrer et tracer |
| `prix_crank_nicolson` | label de la partie 1, résolution de l'EDP |
| `prix_bs_exact` | vérité analytique |
| `ecart_cn_bs` | la différence des deux, pour que l'erreur du solveur soit visible |
| `n_espace`, `m_temps`, `largeur_log` | **métadonnées du solveur — JAMAIS des features** |

> ⚠️ **`n_espace`, `m_temps`, `largeur_log` décrivent le solveur, pas l'option.**
> Elles sont constantes sur tout le jeu, donc colinéaires avec le terme constant
> d'une régression, et les inclure rend la matrice de design **singulière**. Mesures
> sur les vrais fichiers au §7. Elles sont là pour la traçabilité, pas pour
> l'apprentissage.

Les deux colonnes de prix sont livrées ensemble **à dessein** : chacun choisit son
label, et l'erreur du solveur devient une quantité que tout le monde peut lire au
lieu d'une qualité qu'on affirme. Si vous évaluez Crank-Nicolson, n'apprenez
évidemment pas sur `prix_bs_exact`.

---

## 5. Le test de conformité

```bash
python verifier_accord.py
```

Il tire des points du domaine commun et les fait traverser les **trois** chaînes du
projet, puis vérifie trois critères bloquants :

| | critère | seuil |
|---|---|---|
| A | les deux implémentations de la formule fermée coïncident | 10⁻¹⁰ |
| B | Crank-Nicolson contre la formule fermée | 10⁻² € |
| C | moyenne Monte Carlo contre la formule fermée, **prix et delta** | 3 erreurs-types |

Le critère C se juge en erreurs-types et non en euros : une moyenne Monte Carlo porte
sa propre incertitude, et une tolérance fixe déclarerait un désaccord dès qu'on
augmente le nombre de points.

**État au dernier passage** (40 points, 200 000 trajectoires par point) — A : écart
**0,0e+00** sur le prix et sur les six Grecques. B : moyenne +0,000061 €, maximum
**0,000558 €**. C : prix 2,54 erreurs-types au pire, delta 2,42. Les trois chaînes
parlent bien des mêmes options.

---

## 6. Ce qui a été corrigé dans le générateur, et pourquoi

Le schéma Crank-Nicolson d'origine est **juste**. Ce sont ses réglages de grille qui
cassaient, en silence.

| # | défaut | mesure |
|---|---|---|
| ① | `smax = 3–4·K` tronquait le domaine | erreur **moyenne −3,81 €, écart-type 6,02 €, max 32,9 €** sur un prix moyen de 23 €, corrélée à σ (−0,63) et T (−0,40) |
| ② | `smax` tiré à pile ou face entre 3K et 4K | la **même option** recevait deux labels, jusqu'à **2,54 €** d'écart |
| ③ | `n`, `m`, `smax` passés comme features | matrice de design de rang 6 pour 8 colonnes |
| ④ | aucune graine, `n` et `m` tirés au hasard | deux exécutions ne donnaient pas le même jeu |
| ⑤ | `CREATE TABLE IF NOT EXISTS` + `INSERT` | relancer le script **empilait les doublons** |
| ⑥ | aucune porte de validation | rien ne vérifiait les 10,45 € du cadrage |

**Le correctif de ① et ② : le schéma passe en variable `x = ln S`.** Ce n'est pas un
raffinement. En gardant la grille en `S`, le domaine commun est **infaisable** : à
σ = 0,80, T = 2, K = 150, il faudrait `smax ≈ 1,3 × 10⁶ €`, soit cinq millions de
points de grille. En log, l'EDP devient à coefficients constants et le domaine à
couvrir n'est plus un multiple de `K` mais une largeur en écarts-types de
log-rendement, `10·σ·√T`, qui s'adapte d'elle-même à la volatilité et à la maturité.

Résultat mesuré sur le domaine commun, 10 000 points, prix moyen 21,79 € :

| | avant | après |
|---|---|---|
| erreur moyenne | −3,81 € | **+0,000072 €** |
| écart-type | 6,02 € | **0,000185 €** |
| médiane \|erreur\| | 0,50 € | **0,000079 €** |
| maximum \|erreur\| | 32,9 € | **0,0027 €** |

Trois ordres de grandeur sur l'erreur. **Le coût en temps, lui, monte** — et il
faut le dire dans ce sens :

| version | temps par point (cas ATM) |
|---|---|
| origine, `n = 150`, matrices denses | **3,0 ms** |
| origine, `n = 1000`, matrices denses | 88,2 ms |
| corrigée, `n = 2000`, matrice bande | **7,5 ms** |

La version corrigée est **2,5 fois plus lente** que l'originale. L'originale était
rapide parce que sa grille était grossière, et cette grossièreté *était* le défaut.

Ce que le passage en matrice bande apporte n'est donc pas de la vitesse absolue,
c'est de rendre la grille fine **abordable** : à résolution comparable, on passe de
88 ms à 7,5 ms par point. Sans ça, une grille de 2000 points coûterait une LU dense
en O(n³) et 32 Mo de mémoire, et le jeu de 10 000 points prendrait des heures.
Au réglage retenu il prend **1,2 min**.

*Crédit où il est dû :* la version d'origine factorisait sa matrice **une seule
fois** hors de la boucle en temps (`lu_factor` puis `lu_solve`), ce qui est la
bonne optimisation. `solve_banded` refactorise à chaque pas ; réappliquer l'idée
d'origine à la version bande gagnerait encore un facteur proche de 2. Ce n'est pas
fait.

Remarque utile au rapport : le nombre de pas de **temps** n'a aucun effet mesurable
(erreur identique de m = 100 à m = 800). Crank-Nicolson est d'ordre 2 en temps et
inconditionnellement stable ; toute l'erreur venait de l'espace.

---

## 7. Un point de repère chiffré, pour la partie 1

Moindres carrés ordinaires sur les fichiers produits par ce générateur. On apprend
sur `prix_crank_nicolson` (le label de la partie 1) et on mesure contre
`prix_bs_exact` sur le sous-ensemble `test`. Aucune régularisation, aucune
normalisation.

| | linéaire (6 termes) | degré 2 (21 termes) | degré 3 (56 termes) |
|---|---|---|---|
| `options_aleatoires`, prix moyen 21,79 € | 3,684 € | **1,134 €** | 0,382 € |
| `options_fixes`, prix moyen 17,17 € | 5,335 € | **0,697 €** | 0,467 € |

Ce que ce tableau dit, et c'est la thèse de la partie 1 : **le passage au degré 2
n'est pas une amélioration informatique, c'est une nécessité mathématique.** Sur le
régime à une variable, l'erreur est divisée par 7,7 — une droite ne peut représenter
qu'un delta constant, elle est structurellement incapable de porter la moindre
courbure.

Et ce qu'il dit ensuite, et qui justifie les parties 2 et 3 : sur le domaine à cinq
paramètres, le degré 2 **plafonne à 1,13 €** là où il descendait à 0,70 € sur une
seule variable. Il a pourtant cinq fois plus de variables. La raison est qu'à cinq
entrées il faudrait deviner *quels* termes croisés ajouter, et personne ne sait le
faire en dimension 10.

Si vous trouvez des ordres de grandeur très différents, cherchez du côté du domaine
ou de la découpe avant de conclure quoi que ce soit sur la méthode.

### Le piège des colonnes constantes, mesuré sur le vrai fichier

En ajoutant `n_espace` et `m_temps` aux cinq features :

| table | colonnes | rang | conditionnement |
|---|---|---|---|
| `options_aleatoires` | 8 | **6** | 1,6 × 10³³ |
| `options_fixes` | 8 | **2** | 6,8 × 10⁴⁹ |

Sur `options_fixes`, le rang tombe à 2 : `k`, `t`, `r` et `sigma` y sont constants
eux aussi. **Sur cette table, la seule feature est `s_0`.**

---

## 8. Ce que chacun doit faire

**Jérémie (partie 1).** Reprendre `generateur_crank_nicolson.py`. La structure, les
noms de fonctions et le style de ta version sont conservés : le diff se lit. Apprends
sur `prix_crank_nicolson`, mesure sur le sous-ensemble `test`, et **n'utilise que les
cinq features**.

**Yannis (partie 2).** Le PINN n'a besoin d'aucun label, mais il a besoin du **même
domaine** et de la **même grille de test** — sinon ta colonne du tableau final n'est
pas comparable aux nôtres. Les points de collocation se tirent dans le domaine du §1.

**Franck (partie 3).** La partie 3 tire déjà son régime à cinq paramètres de ce
domaine (`partie3_differential_ml/src/dimension.py`, fonction `tirer_parametres`,
point d'entrée unique). Ses labels restent des payoffs Monte Carlo d'**une seule
trajectoire**, bruités volontairement — c'est le sujet de la partie, pas un défaut :
voir `partie3_differential_ml/resultats/LISEZ-MOI-dataset.md`.

---

## 9. Reproduire

```bash
cd donnees_communes
python prise_en_main.py                                 # commencez par là
python generateur_crank_nicolson.py --porte-seulement   # la porte, seule
python generateur_crank_nicolson.py                     # 10 000 points par table
python verifier_accord.py                               # les trois chaînes
```

`prise_en_main.py` lit le jeu dans les deux formats, ajuste une régression
linéaire puis polynomiale, et reproduit le piège des colonnes constantes. C'est
le squelette minimal qui prouve que les données se consomment — copiez-en ce qui
vous sert.

Rien n'est versionné : tout se reconstruit à l'identique depuis la graine 42.
