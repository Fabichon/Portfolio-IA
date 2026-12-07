# Approximation du pricing d'options par apprentissage automatique

**Document de cadrage** — Jérémie Andry, Yanis, Franck Danielou

---

## 1. Le projet en une phrase

Remplacer les méthodes numériques classiques de pricing d'options par un modèle de machine learning entraîné une fois hors ligne, capable de restituer le même prix en microsecondes au lieu de secondes.

## 2. Pourquoi ce sujet a un sens

Le prix `V` d'une option dépend de cinq paramètres : le prix du sous-jacent `S`, le strike `K`, la maturité `T`, le taux sans risque `r` et la volatilité `σ`. Mathématiquement, `V` est solution d'une équation aux dérivées partielles — l'EDP de Black-Scholes — que l'on résout par formule fermée (cas vanille uniquement), par schéma numérique (Crank-Nicolson) ou par simulation Monte Carlo.

Le problème n'est pas de pricer *une* option, mais des millions. Un desk recalcule chaque jour l'intégralité de son portefeuille, ses scénarios de risque (VaR, stress tests, XVA) et ses sensibilités de couverture. À cette échelle :

- **Crank-Nicolson** coûte `O(N^d)` : infaisable au-delà de 3 ou 4 sous-jacents. C'est la malédiction de la dimension.
- **Monte Carlo** tient la dimension mais converge en `1/√n` : il faut des millions de trajectoires pour une précision acceptable, et tout relancer à chaque changement de paramètre.

D'où l'idée du **modèle de substitution (surrogate)** : on paie le coût du calcul exact une seule fois, hors ligne, pour constituer un jeu de données. Le réseau interpole ensuite. Entraînement lent, inférence instantanée.

## 3. Problématique

> **Comment un modèle d'apprentissage peut-il capturer la non-linéarité du prix d'une option, et quel est le coût en données de chaque méthode ?**

Le mot clé est **non-linéarité**. Le prix d'un call n'est pas une droite : c'est une courbe convexe — nulle loin sous le strike, de pente tendant vers 1 loin au-dessus. Cette courbure porte un nom en finance, le **Gamma** (`Γ = ∂²V/∂S²`), et c'est précisément ce qu'un modèle naïf ignore. Un modèle aveugle au Gamma sait pricer localement mais s'effondre dès que le marché bouge, et devient inutilisable pour la couverture.

Le projet se ramène donc à une question unique : **il existe trois façons de faire percevoir cette courbure à un modèle. Lesquelles, et à quel prix ?**

## 4. But du projet

1. Démontrer que la performance d'un modèle de ML dépend moins de la puissance de l'algorithme que de la **qualité de l'information différentielle** qu'on lui fournit.
2. Comparer rigoureusement trois stratégies d'injection de cette information, sur un protocole commun.
3. Valider en deux temps : Black-Scholes 1D comme banc d'essai contrôlé (formule fermée = vérité terrain connue, y compris pour les Grecques), puis montée en dimension sur un panier multi-sous-jacents, là où les méthodes classiques ne tournent plus.

---

## Partie 0 — Cadre commun *(à faire ensemble, avant tout code)*

**Pourquoi c'est bloquant.** Si chacun génère ses données dans son coin, les trois modèles ne seront pas comparables et la synthèse finale s'effondre.

**À verrouiller collectivement :**

| Élément | À décider |
|---|---|
| Domaine d'échantillonnage | Bornes de `S`, `K`, `T`, `r`, `σ` — identiques pour tous |
| Taille des jeux | Train / validation / test |
| Vérité terrain | Formule fermée BS analytique en 1D, Monte Carlo en dimension > 1 |
| Discrétisation | Pas d'espace `N`, pas de temps `M` |
| Reproductibilité | Seed fixée, format de fichier commun |
| Métriques | RMSE sur le prix, RMSE sur chaque Grecque, temps d'inférence par batch, erreur hors domaine |

**Rédaction commune :** cadre théorique Black-Scholes, dérivation de l'EDP, définition des Grecques.

---

## Partie 1 — Jérémie : encoder la courbure à la main

**Question à laquelle tu réponds :** peut-on capturer la non-linéarité en la spécifiant explicitement dans les features ?

**Démarche.** Générer le jeu de données avec le solveur Crank-Nicolson, puis ajuster une régression par l'équation normale. La régression linéaire pure échoue : elle ne peut apprendre qu'une pente, ce qui correspond financièrement au seul **Delta**. En ajoutant manuellement les termes `S²` et `σ²`, on lui donne mécaniquement de quoi représenter une courbure — et l'erreur s'effondre.

**Livrables.**
- Solveur Crank-Nicolson validé contre la formule fermée BS
- Baseline linéaire + version polynomiale de degré 2
- Graphe comparatif prix prédit vs prix exact en fonction de `S`
- Courbe erreur vs taille du dataset

**Ce que ça démontre.** La performance ne vient pas de l'algorithme mais de l'information fournie. Le passage au degré 2 n'est pas une amélioration informatique, c'est une nécessité mathématique.

**Limite à énoncer explicitement.** Il faut connaître à l'avance la forme de la non-linéarité et la coder soi-même. En dimension 10, on ne sait plus quels termes croisés ajouter — c'est cette limite qui justifie les parties 2 et 3.

**Points de vigilance.**
- Valider impérativement le solveur : call ATM (`S = K = 100`, `T = 1`, `r = 5 %`, `σ = 20 %`) doit donner **10,45 €**. Vérifier les conditions aux limites (`τ = t - j·dt` dans la boucle, borne haute `Smax - K·e^(-rτ)`).
- `sqrt(mean_squared_error)` produit une RMSE **en euros**, pas un pourcentage.
- Ne pas passer de features constantes sur tout le dataset : elles sont colinéaires avec le biais.

---

## Partie 2 — Yanis : imposer l'EDP dans la fonction de perte

**Question à laquelle tu réponds :** peut-on apprendre la courbure sans aucune donnée étiquetée, en imposant la physique du problème ?

**Démarche en deux temps.**
1. **MLP supervisé** — un réseau dense apprend la même tâche que Jérémie, sur les mêmes données. Il découvre la non-linéarité seul, sans qu'on ait besoin de spécifier `S²`.
2. **PINN** *(Physics-Informed Neural Network)* — on change de paradigme : au lieu de comparer les sorties à des labels, on demande au réseau de **satisfaire l'EDP de Black-Scholes**. Les dérivées `∂V/∂t`, `∂V/∂S`, `∂²V/∂S²` sont obtenues par autodiff sur le réseau lui-même, et la loss devient le résidu de l'équation, augmenté des conditions terminale et aux limites.

**Livrables.**
- MLP supervisé + PINN, mêmes hyperparamètres autant que possible
- Comparatif à trois : régression polynomiale / MLP / PINN
- Analyse de la stabilité d'entraînement du PINN

**Ce que ça démontre.** Le modèle apprend la courbure parce que l'équation la lui impose. Aucun label nécessaire, donc aucun solveur numérique à faire tourner.

**Limite à énoncer.** Entraînement instable, pondération des termes de loss délicate, convergence lente.

**Points de vigilance.**
- Normaliser les entrées : `S ~ 100`, `r ~ 0.05` — trois ordres de grandeur d'écart, le réseau ne converge pas sans.
- Activation `tanh` ou `SiLU`, pas `ReLU` : la dérivée seconde d'un ReLU est nulle presque partout, le résidu de l'EDP n'a aucun sens.
- La pondération entre résidu et conditions aux limites est le principal point de rupture. Documenter la recherche.

---

## Partie 3 — Franck : fournir les dérivées comme labels

**Question à laquelle tu réponds :** si l'information différentielle est ce qui compte, que se passe-t-il quand on la fournit directement au modèle ?

**Démarche.** *Differential Machine Learning* (Huge & Savine, Danske Bank, 2020). Le simulateur Monte Carlo étant différentiable, l'autodiff donne pour chaque trajectoire non seulement un prix mais aussi ses **dérivées pathwise** (Delta, Vega). Chaque échantillon porte donc bien plus d'information : un scalaire *et* un gradient. Architecture *twin network* — un forward pass produit `V`, un backward pass symbolique produit `∇V`, les deux dans le même graphe de calcul. Loss composite :

```
L = MSE(V) + λ · MSE(∇V)
```

**Livrables.**
- Calcul des Grecques par autodiff, validé contre les formules fermées BS
- Twin network et étude de la pondération `λ`
- Courbe erreur vs nombre de trajectoires, comparée aux parties 1 et 2
- **Test métier :** PnL résiduel d'une couverture en delta pilotée par le modèle

**Ce que ça démontre.** Gain d'un facteur 100 à 1000 sur le nombre de trajectoires nécessaires à précision égale, et surtout des Grecques exploitables. Un réseau classique peut afficher une excellente RMSE sur le prix tout en produisant une dérivée seconde oscillante, donc inutilisable en couverture.

**Limite à énoncer.** Nécessite un simulateur différentiable, ce qui n'est pas toujours réalisable.

**Points de vigilance.**
- `V` et `∇V` diffèrent de plusieurs ordres de grandeur : normaliser les labels différentiels avant de sommer les deux termes de loss, sinon `λ` n'a aucun sens.
- Le PnL de couverture est le résultat qui distinguera cette partie : c'est le seul test que reconnaîtrait un desk.

---

## Partie 4 — Synthèse *(ensemble)*

**Le tableau qui conclut le rapport :**

| Stratégie | Coût en données | Passage en dimension | Qualité des Grecques |
|---|---|---|---|
| Features polynomiales | élevé | mauvais | moyenne |
| PINN | nul (zéro label) | bon | bonne |
| Differential ML | modéré (×5 mesuré, pas un ordre de grandeur) | bon | excellente |

**Trois sections :**
1. Comparatif argumenté sur les trois axes ci-dessus
2. Montée en dimension : panier multi-sous-jacents, là où Crank-Nicolson ne tourne plus
3. Stress test et comportement **hors du domaine d'entraînement** — c'est là que tous ces modèles s'effondrent, et c'est pour cette raison qu'un desk hésite à les déployer

---

## Ordre de démarrage

1. **Partie 0 en réunion** — protocole de données figé, rien ne commence avant.
2. Jérémie valide son solveur contre la formule fermée : il fournit la vérité terrain de tout le monde.
3. Yanis et Franck démarrent en parallèle sur le jeu de données commun.
4. Synthèse une fois les trois courbes erreur/dataset disponibles.
