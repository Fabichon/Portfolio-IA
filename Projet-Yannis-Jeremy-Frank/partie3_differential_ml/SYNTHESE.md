# Partie 3 — Differential Machine Learning, en deux pages

Franck Danielou — Master MACIA, CY Cergy Paris Université

*Document d'entrée. Le `README.md` détaille l'usage, le `RAPPORT.md` le travail
de vérification. Ici : la question, la méthode, cinq chiffres, les limites.*

---

## La question

Un réseau de neurones qui apprend à pricer une option apprend un **prix**. Mais
ce qu'un desk utilise, ce sont les **Grecques** — les dérivées du prix. Rien ne
garantit qu'un réseau bon sur le prix soit bon sur ses dérivées.

Huge & Savine (Danske Bank, 2020) proposent de les apprendre directement.

## La méthode, en trois idées

**1. Le simulateur Monte Carlo est différentiable.** On peut donc lui demander,
pour chaque trajectoire, non seulement le payoff mais aussi sa dérivée par
rapport au spot initial — par autodiff, sans écrire aucune formule. Chaque
trajectoire simulée porte alors *deux* informations au lieu d'une.

**2. Le réseau apprend les deux.** Il rend sa valeur et son gradient, et la loss
additionne les deux erreurs :

```
L = MSE(prix) + λ · MSE(gradient)
```

C'est toute la méthode. Le code correspondant tient en une trentaine de lignes
(`src/reseau.py`, `forward` ; `src/entrainement.py`, `_perte_composite`).

**3. La comparaison est honnête.** La baseline, c'est **le même code avec
λ = 0** : mêmes données, mêmes poids initiaux, même ordre de batches, même
critère d'arrêt. Seul le λ diffère. Un contrôle bloquant le vérifie à 1e-12.

## Un détail qui surprend et qu'il faut comprendre

Chaque point d'entraînement est obtenu avec **une seule trajectoire Monte
Carlo**. Le label est donc un estimateur très bruité du vrai prix — visuellement,
un nuage de points qui ne ressemble pas du tout à la courbe cherchée.

C'est volontaire, et c'est le cœur du sujet. Le label est **non biaisé** : sa
moyenne est la bonne valeur. Le réseau, en ajustant beaucoup de points bruités,
retrouve la courbe. Moyenner plusieurs trajectoires par point coûterait autant de
calcul pour moins de points, ce qui serait exactement l'inverse du but.

---

## Cinq chiffres

**1. Le twin network est deux fois plus précis sur le delta.**
Rapport de précision **×2.16, IC [1.93 ; 2.42]** — soit environ **cinq fois moins
de trajectoires** pour la même qualité (×5.4 [4.0 ; 7.8]).

**2. Il ne converge pas plus vite, il est décalé.**
Les pentes des deux courbes d'erreur sont indistinguables (différence −0.058,
IC [−0.166 ; +0.043]). Le gain est **constant**, pas croissant avec les données.

**3. Ses Grecques sont utilisables, celles de la baseline non.**
Un gamma négatif sur un call est une impossibilité financière : le prix est
convexe. Au plus gros budget, le twin est à **0 % de gamma négatif** (écart
inter-quartile [0 ; 0]) contre **3.3 %** pour la baseline, dont le quartile
supérieur monte à 12 %.

**4. Ça se traduit en argent.**
Couverture en delta d'un call vendu, 10 000 trajectoires, 252 rebalancements. La
perte extrême à 99 % :

| stratégie | VaR 99 % |
|---|---|
| delta analytique (le mieux possible) | 1.12 € |
| **twin network** | **1.37 €** |
| réseau classique | 2.42 € |

Le twin est proche de l'optimum ; la baseline double la perte extrême. C'est le
seul test qu'un professionnel reconnaîtrait.

**5. λ n'a pas besoin d'être réglé.**
Balayage sur trois ordres de grandeur : au-delà de λ ≈ 0.5, plus rien ne bouge.
Ce qui compte est de *mettre* un terme différentiel, pas de le doser.

---

## Ce que nous ne retrouvons pas

L'article annonce un gain d'un facteur **100 à 1000** en nombre de trajectoires.
Nous mesurons **×5**.

L'explication naturelle est que notre problème est trop simple : en une
dimension, un réseau ordinaire interpole déjà bien. En dimension d, chaque
trajectoire différentielle porte 1 + d nombres au lieu de 1, donc l'avantage
devrait croître avec la dimension.

**Nous avons testé cette explication et elle est fausse.** En dimension 5 (cinq
paramètres, puis un panier de cinq actifs corrélés), le gain ne monte pas : il
**descend**, à ×1.31 et ×1.33. Ce n'est pas un défaut d'architecture — un réseau
quatre fois plus large donne le même résultat.

Une explication partielle a été trouvée : sur un panier corrélé, les cinq
dérivées sont presque colinéaires, donc un échantillon porte bien moins que
1 + d informations réelles. Décorréler les actifs fait remonter le gain. Mais
cela n'explique que **23 %** de l'écart ; le reste reste ouvert.

## Les limites, honnêtement

- La dimension ne monte qu'à **5**. Les chiffres de l'article portent sur des
  produits bien plus gros. Rien ici ne dit ce qui se passe à d = 20.
- En dessous de **256 trajectoires**, les deux modèles échouent et le twin n'a
  aucun avantage démontrable — il est même parfois pire.
- **Près de l'échéance**, le modèle décroche : le delta y tend vers une marche
  d'escalier qu'un réseau lisse ne peut pas reproduire. C'est là que se loge
  l'essentiel de l'erreur de couverture résiduelle.
- Le twin **ne rend pas la couverture parfaite**, il en réduit la dégradation.

---

## En une phrase

> Fournir les dérivées comme labels ne fait pas gagner les ordres de grandeur
> annoncés, et le gain ne croît pas avec la dimension. Mais cela rend les
> **Grecques exploitables** là où un réseau ordinaire produit des convexités
> négatives — et en couverture, cela divise par deux la perte extrême.

---

## Pour aller plus loin

| Document | Contenu |
|---|---|
| `README.md` | usage, structure du code, résultats détaillés des cinq phases |
| `RAPPORT.md` | décisions de protocole, 16 portes de validation, erreurs commises et corrigées |
| `resultats/` | CSV bruts et figures |

Tout est reproductible depuis la graine unique du `config.yaml`.
