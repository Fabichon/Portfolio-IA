# Apprendre les dérivées plutôt que les déduire

## Une évaluation du *Differential Machine Learning* de Huge & Savine

**Franck Danielou** — Master MACIA, CY Cergy Paris Université
Partie 3 du projet « Réseaux de neurones et pricing d'options »

---

### Résumé

Un réseau de neurones entraîné à reproduire un prix d'option apprend un prix ;
rien ne garantit qu'il apprenne ses dérivées, qui sont pourtant la seule chose
qu'un desk utilise. Huge & Savine (Danske Bank, 2020) proposent de les fournir
comme labels, en exploitant le fait qu'un simulateur Monte Carlo est
différentiable : chaque trajectoire livre alors un payoff *et* son gradient, sans
surcoût de simulation.

Nous reproduisons la méthode sur un call européen et l'évaluons sous un protocole
où la baseline est le **même code avec λ = 0**. Trois résultats. D'abord, le gain
annoncé par les auteurs — un facteur 100 à 1000 en nombre de trajectoires — **n'est
pas reproduit** : nous mesurons ×5.4 [4.0 ; 7.8]. Ensuite, l'explication naturelle
de cet écart — la dimension — **est réfutée par la mesure** : le gain ne croît pas
avec la dimension, il décroît (écart au régime 1D : +0.82 [+0.59 ; +1.09]). Enfin,
et c'est le résultat que nous jugeons le plus important, la méthode améliore d'un
facteur ×2.43 [2.09 ; 2.82] la précision d'une dérivée seconde **qui n'entre dans
aucune fonction de coût** : le terme différentiel ne corrige pas une sortie, il
restreint la classe de fonctions apprises. Traduit en couverture, cela fait passer
la perte extrême à 99 % de 2.42 € à 1.37 €, pour un optimum théorique à 1.12 €.

Tous les écarts sont rapportés avec un intervalle de confiance par bootstrap sur
graines appariées ; les conclusions dont l'intervalle contient la valeur neutre
sont déclarées non concluantes.

---

## 1. Introduction

### 1.1 Le problème

Le prix d'une option n'est pas la grandeur qu'on utilise. Un desk qui a vendu un
call ne consulte pas son prix : il consulte son **delta** `∂V/∂S`, la quantité de
sous-jacent à détenir pour neutraliser son risque, et son **gamma** `∂²V/∂S²`, la
vitesse à laquelle ce delta se déplace. Le prix sert à facturer une fois ; les
dérivées servent à chaque rebalancement.

Or approcher une fonction et approcher ses dérivées sont deux problèmes
différents. Deux fonctions peuvent être uniformément proches et avoir des pentes
arbitrairement éloignées — il suffit d'ajouter à l'une une petite oscillation de
haute fréquence. Un réseau de neurones entraîné par régression sur des prix
n'optimise que la première distance. Rien, dans sa fonction de coût, ne mentionne
la seconde.

Ce n'est pas une inquiétude théorique. Sur nos mesures, un réseau classique
entraîné sur 16 384 trajectoires produit un gamma **négatif** sur 3.3 % de la
grille d'évaluation, avec un quartile supérieur à 12.3 %. Un gamma négatif sur un
call est une impossibilité financière : le prix d'un call est convexe en S. Un
modèle qui l'affiche prescrit de vendre du sous-jacent quand le marché monte. Un
desk le rejette sur ce seul constat, quelle que soit sa RMSE.

### 1.2 La proposition évaluée

Huge & Savine partent d'une observation simple. Le simulateur qui produit les
labels est un programme différentiable :

```
S_T = S₀ · exp((r − σ²/2)·T + σ·√T·Z),    Y = e^(−rT)·max(S_T − K, 0)
```

est une composition de fonctions dérivables de `S₀` (hors l'ensemble de mesure
nulle `S_T = K`). La différentiation automatique en rend donc `∂Y/∂S₀` — la
**dérivée pathwise** — pour chaque trajectoire, au coût d'une passe arrière et
sans qu'aucune formule ne soit écrite à la main.

Chaque trajectoire simulée porte alors **deux informations au lieu d'une**. Il
devient possible d'entraîner sur les deux :

```
L = MSE(V) + λ · MSE(∇V)
```

L'argument des auteurs est un argument d'information : en dimension *d*, un
échantillon classique porte un scalaire, un échantillon différentiel en porte
`1 + d`. Ils en tirent un gain de **deux à trois ordres de grandeur** en nombre de
trajectoires nécessaires.

### 1.3 Question de recherche et contributions

> **Si l'information différentielle est ce qui permet à un modèle de capturer la
> non-linéarité du prix, que se passe-t-il quand on la fournit directement comme
> label ?**

Nous ne cherchons pas à confirmer la méthode mais à la **mesurer sous un
protocole capable de la contredire**. Quatre contributions :

1. Une **quantification du gain** sous baseline honnête (λ = 0 exactement), avec
   intervalles de confiance : le facteur annoncé n'est pas reproduit.
2. La **réfutation expérimentale de l'explication dimensionnelle** de cet écart —
   explication que nous avions nous-même avancée avant de la tester.
3. Une **explication partielle et testée** de la décroissance observée
   (colinéarité des dérivées pathwise), dont nous mesurons qu'elle ne couvre que
   23 % de l'écart.
4. La mise en évidence d'un **effet de régularisation à un ordre non supervisé** :
   la dérivée seconde s'améliore alors qu'elle n'apparaît dans aucune loss.

---

## 2. Cadre

### 2.1 Le produit et sa vérité terrain

Call européen sous Black-Scholes, cas de référence `S₀ = K = 100`, `T = 1`,
`r = 0.05`, `σ = 0.20`, dont les valeurs exactes sont `V = 10.4506 €`,
`Δ = 0.63683`, `ν = 37.5240`. Le choix d'un produit à formule fermée est
délibéré : **il permet de vérifier tout ce que le modèle produit**, y compris ses
dérivées, ce qu'un produit exotique interdirait.

La formule fermée n'intervient nulle part dans l'entraînement — ni dans les
labels, ni dans la normalisation, ni dans le critère d'arrêt. Elle n'apparaît que
dans `src/evaluation.py`, au moment de mesurer. Sans cette séparation, la moindre
fuite rendrait les résultats trop beaux et invérifiables.

### 2.2 Ce qu'est une dérivée pathwise, et pourquoi elle est gratuite

L'estimateur pathwise du delta consiste à dériver le payoff **avant** de prendre
l'espérance :

```
Δ = ∂/∂S₀ E[Y]  =  E[∂Y/∂S₀]  =  E[ e^(−rT) · 1_{S_T>K} · S_T/S₀ ]
```

L'interversion est licite ici car le payoff est lipschitzien. Le point important
est ailleurs : **on n'a pas besoin de connaître cette formule**. `autograd` la
retrouve en parcourant le graphe de calcul de la simulation. C'est ce qui rend la
méthode transposable — passer d'un sous-jacent à cinq ne demande aucune formule
nouvelle, seulement un tenseur d'entrée de largeur 5.

Nous vérifions néanmoins l'égalité, **trajectoire par trajectoire** et non en
moyenne, à `4.4 × 10⁻¹⁶` (porte 4). Une égalité en moyenne pourrait résulter de
compensations ; une égalité point à point, non.

### 2.3 L'argument de comptage, énoncé pour pouvoir être testé

L'argument central des auteurs est falsifiable, et c'est ce qui le rend
intéressant :

> *En dimension d, un échantillon différentiel porte `1 + d` nombres au lieu de 1.
> Le rapport d'information croît donc avec la dimension.*

Il produit une prédiction claire : **l'avantage du twin network doit croître avec
d**. La section 6 la teste.

---

## 3. Méthode

### 3.1 Le twin network n'est pas deux réseaux

Le nom induit en erreur. Il n'y a **qu'un seul réseau, un seul jeu de poids**. Le
« jumeau » est son propre graphe de rétropropagation : la passe avant produit `V`,
la passe arrière symbolique produit `∇V`, et les deux vivent dans le même graphe.
C'est cette cohabitation qui permet d'écrire une loss sur `∇V` et de la
rétropropager jusqu'aux poids.

```python
with torch.enable_grad():
    x = x.clone().requires_grad_(True)
    y = self.net(x)
    dydx, = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                create_graph=True)
return y, dydx
```

### 3.2 Trois contraintes d'implémentation, et ce qui casse si on les ignore

**`create_graph=True`.** Par défaut, `autograd.grad` renvoie un résultat détaché :
`∇V` serait une constante numérique, `MSE(∇V)` aurait une dérivée identiquement
nulle par rapport aux poids, et l'on entraînerait un réseau classique en croyant
faire du differential ML. Le défaut est silencieux — le code tourne, converge, et
donne des résultats plausibles. C'est la ligne sans laquelle toute cette partie se
réduit à sa baseline.

Ce point mérite une remarque de méthode. Le test naturel — comparer le gradient du
réseau à un quotient différentiel — **ne détecte pas le défaut** : la *valeur* du
gradient est la même avec ou sans le drapeau, seul son rattachement au graphe
change. Notre porte 5 bis rétropropage donc une loss purement différentielle et
vérifie que les poids reçoivent un gradient non nul, avec la contre-épreuve
`create_graph=False` qui doit lever une `RuntimeError`.

**Activation lisse obligatoire.** Un réseau ReLU est affine par morceaux : son
delta est constant par morceaux, et son gamma vaut identiquement zéro presque
partout. Comme on entraîne *sur* des dérivées, la question « le modèle produit-il
un gamma exploitable ? » n'aurait pas même de sens à poser. La contrainte est
architecturale, pas stylistique : `ReseauJumeau` refuse explicitement `relu`.

**Normalisation avant la loss.** Sur notre domaine `V ≈ 10 €` et `∂V/∂S ≈ 0.5` —
deux ordres de grandeur. Sommés bruts, le terme de prix écrase le terme
différentiel et **λ ne pilote plus rien**, ce qui viderait de son sens l'étude de
pondération. On travaille en variables centrées-réduites, les gradients étant mis
à l'échelle par `σ_x/σ_y`. Après quoi `λ = 1` signifie réellement « autant de poids
au gradient qu'au prix ». Les statistiques sont estimées sur le seul jeu
d'entraînement, à partir des labels bruités.

### 3.3 Un seul tirage Monte Carlo par point

Chaque point d'entraînement utilise **une seule trajectoire**. Le label de prix est
donc un estimateur extrêmement bruité : le nuage `(S₀, Y)` ne ressemble pas à la
courbe cherchée, et 49 % des payoffs valent exactement zéro (figure 1, panneau
gauche).

C'est correct parce que le label est **non biaisé** — sa moyenne conditionnelle est
le prix — et c'est le cœur de la méthode : moyenner cent trajectoires par point
coûterait cent fois plus cher pour cent fois moins de points. Le pari est que
**beaucoup de points très bruités battent peu de points propres**, et le terme
différentiel est ce qui rend ce pari gagnant : les labels de gradient, eux, sont
nettement moins bruités que ceux de prix.

### 3.4 Le moyennage des poids, imposé par un diagnostic

Sans moyennage, nous observons époque par époque `RMSE prix ≈ |biais prix|`, la
courbe entière flottant entre −1.5 € et +2.5 € pendant que la RMSE du delta reste
à 0.013. **L'erreur de prix du twin est un décalage vertical, pas une erreur de
forme.**

L'interprétation est directe : le terme différentiel contraint la pente `∂V/∂S` ;
la constante d'intégration n'est vue que par le terme de valeur, noyé dans le bruit
des payoffs, et exécute une marche aléatoire. Cette marche étant non biaisée, on
l'estime en moyennant les poids (Polyak-Ruppert, moyenne mobile exponentielle de
fenêtre effective ≈ 1000 pas). C'est le modèle moyenné qui est surveillé,
sélectionné et retourné.

Il faut distinguer ce qui est établi de ce qui ne l'est pas. Le **diagnostic** est
une mesure directe et indépendante de tout balayage. L'**explication mécanique**
proposée prédisait en outre que le décalage s'aggrave quand λ augmente ; cette
conséquence n'est pas ressortie (§5.3, P1). Le moyennage resterait justifié même si
l'explication était fausse.

---

## 4. Protocole : ce qui rend la mesure opposable

Cette section est celle qui mérite le plus d'attention en relecture, parce qu'elle
conditionne l'interprétation de tous les chiffres.

### 4.1 λ = 0 *est* la baseline

Mêmes données, **mêmes poids initiaux**, même ordre de batches, même critère de
sélection, même plafond de calcul. Seule la valeur de λ change ; les deux modèles
sortent de la même fonction `entrainer`.

Ce n'est pas une précaution rhétorique. Le prototype dont nous partions instanciait
le réseau deux fois de suite : les deux modèles ne partaient donc ni des mêmes
poids ni du même ordre de batches, et une part de l'écart mesuré était du bruit
d'initialisation. La correction est vérifiée par un test unitaire sur l'identité
des poids initiaux, et par un **contrôle bloquant** qui relit le CSV de la phase
d'efficacité et lève une `AssertionError` si λ = 0 ne reproduit pas la baseline à
`1e-12` près. Écart mesuré sur 20 graines appariées : **0.000e+00**.

### 4.2 Le budget se compte en pas de gradient

Fixer un nombre d'époques confondrait efficacité de données et budget de calcul.
Pire : à budget d'époques constant, un jeu de 64 trajectoires reçoit **1 pas de
gradient par époque** contre 52 pour un jeu de 16 384 — cinquante fois moins de
calcul, exactement le confondant qu'on cherche à écarter.

Le budget est donc plafonné en pas (30 000) et décidé par arrêt anticipé sur un
jeu de validation tenu à part et **lui aussi bruité** (labels Monte Carlo, jamais
la formule fermée). Le nombre de pas réellement consommés est journalisé, ce qui
permet de répondre à l'objection « le twin ne gagne-t-il pas simplement parce qu'il
s'entraîne plus longtemps ? ». Un run de contrôle rejoue la baseline sans arrêt
anticipé, au plafond, pour vérifier qu'elle ne perd pas par arrêt prématuré.

### 4.3 Le critère de sélection favorise la baseline, et il faut le dire

Les deux modèles sont surveillés sur la loss composite, non sur leur propre loss.
Le motif est mesuré : à n = 1024, la baseline surveillée sur `MSE(V)` seule s'est
vu attribuer son **pire** point de contrôle, l'écart de qualité réel étant noyé
sous l'erreur d'échantillonnage du plancher de bruit des payoffs.

**La baseline bénéficie donc des labels différentiels pour la sélection de modèle,
jamais pour l'entraînement.** Ce choix lui est favorable et rend la comparaison
conservatrice. Énoncé, c'est un point fort du protocole ; passé sous silence, ce
serait une faille.

### 4.4 Aucun écart sans intervalle de confiance

Bootstrap à 10 000 tirages sur **graines appariées** : à graine fixée, les deux
modèles voient exactement le même jeu de données, la différence se mesure donc à
tirage constant. Une prédiction dont l'intervalle contient la valeur neutre est
déclarée *non concluante*, jamais *vérifiée* — et une prédiction de *stabilité*
est la seule que puisse confirmer un intervalle contenant le neutre.

Deux raffinements imposés par la structure des grandeurs. Les proportions (fraction
de gamma négatif) se comparent en **différence** et non en rapport, une médiane
nulle au dénominateur produisant un intervalle absurde. Et la part de l'erreur de
couverture imputable au modèle, `σ_imp = √(σ_tot² − σ_pl²)`, est une soustraction
**mal conditionnée** qui amplifie le bruit relatif d'un facteur `(σ_tot/σ_imp)²` :
son bootstrap est à deux niveaux, rééchantillonnant les trajectoires en variables
aléatoires communes *et* les graines d'entraînement.

### 4.5 Seize portes de validation

Aucune expérience n'est lancée si l'une échoue (32 s). Elles couvrent les formules
fermées (`1e-4`), la convergence Monte Carlo du prix et du delta (moins de 0.3
erreur-type sur 2 000 000 de trajectoires), l'égalité autodiff/formule pathwise
point à point (`4.4e-16`), le gradient et le gamma du réseau contre différences
finies (`4.6e-10` et `2.6e-10`), les cinq Grecques en dimension 5, et le moteur de
couverture (PnL moyen nul, écart-type en `1/√n`).

Deux méritent un mot. **La porte 5 bis** est décrite en §3.2 : elle existe parce que
le test naturel avait un angle mort. **La porte 10** exploite le seul cas où un
panier arithmétique admet une réponse exacte : à ρ = 1, volatilités et spots égaux,
les cinq sous-jacents n'en font qu'un et le panier se réduit exactement à un call
vanille.

---

## 5. Résultats

Sauf mention contraire, 20 graines, bootstrap apparié à 10 000 tirages, IC 95 %.

### 5.1 Le gain existe, il vaut cinq, pas mille

Loi de puissance ajustée sur le régime asymptotique (n ≥ 512) :

| grandeur | mesure |
|---|---|
| pente RMSE delta, classique | −0.429 [−0.495 ; −0.345] |
| pente RMSE delta, twin | −0.487 [−0.559 ; −0.404] |
| **différence de pentes** | **−0.058 [−0.166 ; +0.043]** |
| **rapport de précision, delta** | **×2.16 [1.93 ; 2.42]** |
| rapport de précision, gamma | ×2.43 [2.09 ; 2.82] |
| rapport de précision, prix | ×1.47 [1.30 ; 1.67] |
| **gain horizontal en trajectoires** | **×5.4 [4.0 ; 7.8]** |

Deux lectures, et la seconde est plus informative que la première.

**Le twin est deux fois plus précis sur le delta**, ce qui équivaut à environ cinq
fois moins de trajectoires pour une qualité donnée. Le facteur 100 à 1000 annoncé
par les auteurs n'est pas reproduit, et l'écart n'est pas imputable à notre
imprécision : l'intervalle sur le gain horizontal est [4.0 ; 7.8].

**Le twin ne converge pas plus vite, il est décalé.** L'intervalle sur la
différence de pentes contient zéro : les deux courbes d'erreur descendent à la même
vitesse. Le gain est **constant**, pas croissant avec les données.

Ce second point demande une précaution que nous avons appris à prendre. Un
intervalle contenant zéro parce que l'effet est nul et un intervalle contenant zéro
parce que la mesure est floue se ressemblent beaucoup sur le papier. Ici les pentes
sont déterminées à ±0.08 — contre ±0.22 dans une version antérieure à cinq graines
— donc la conclusion est une absence d'effet, non un manque de puissance.

![Figure 1](resultats/exp1_trois_panneaux.png)

*Figure 1 — À gauche : les labels d'entraînement (points gris), un tirage par
point. Le nuage ne ressemble pas à la courbe cherchée, et les deux modèles la
retrouvent néanmoins. Au centre : le delta, où l'écart devient flagrant — la courbe
du réseau classique **redescend** au-delà de S ≈ 120, ce que `N(d₁)` ne fait jamais.
À droite : RMSE du delta contre budget, médiane et écart inter-quartile sur 20
graines.*

### 5.2 Le résultat principal : une dérivée non supervisée s'améliore

C'est le point que nous jugeons le plus important, et il demande d'être précis sur
ce qui est supervisé.

Les labels différentiels sont des dérivées **premières** : `dYdX` est le vecteur
pathwise `∂Y/∂S₀`, rien d'autre. Le gamma du réseau est une dérivée **seconde du
réseau lui-même**, obtenue par double autodiff au moment de l'évaluation. **Il
n'entre dans aucune fonction de coût, à aucun moment, pour aucun des deux
modèles** — vérifiable en une ligne, `_perte_composite` ne reçoit que `y` et
`dydx`.

Et pourtant sa RMSE s'améliore d'un facteur **×2.43 [2.09 ; 2.82]**, intervalle qui
exclut largement la valeur neutre.

> **Contraindre l'ordre 1 régularise la fonction entière, y compris à des ordres
> jamais supervisés. Le terme différentiel ne corrige pas une sortie : il restreint
> la classe de fonctions apprises.**

C'est ce qui distingue la méthode d'un apprentissage multi-tâches ordinaire, où
chaque tête n'améliore que sa propre cible. Et c'est ce qui éclaire rétroactivement
la contrainte d'activation lisse (§3.2) : sur un réseau ReLU, il n'y aurait rien à
régulariser à l'ordre 2.

**Une tentation refusée.** Le rapport du gamma (×2.43) dépasse celui du delta
(×2.16) ; il serait séduisant d'écrire que la méthode aide *davantage* la dérivée
non supervisée que la supervisée. Les deux grandeurs venant des mêmes
entraînements, on peut les comparer en apparié : l'écart vaut **+0.272 [−0.113 ;
+0.631]**. L'intervalle contient zéro, **les deux rapports ne sont pas
distinguables**. Ce qui est établi — et qui suffit — est que le gain sur la dérivée
seconde est *du même ordre* que sur la première.

**Le critère d'utilisabilité.** À n = 16 384, le twin affiche **0 % de gamma
négatif, IQR [0 ; 0], γ_min = +0.0018** ; le classique **3.3 %, IQR [0.4 % ;
12.3 %], γ_min = −0.0010**. Le twin est à 0 % de médiane dès n = 2048, et le
classique reste positif à tous les budgets.

![Figure 2](resultats/exp1_gamma_negatif.png)

*Figure 2 — Fraction de la grille d'évaluation où le gamma prédit est négatif.*

Réserve à énoncer soi-même : aucune des deux courbes n'est monotone, et le twin est
*pire* que le classique à n = 128 et 256 (22.8 % et 19.3 % contre 11.3 % et 10.8 %).
À ces tailles le réseau classique est si sous-ajusté qu'il est quasi affine — son
gamma est proche de zéro **par défaut d'apprentissage**, non par correction. La
métrique n'est interprétable qu'en régime convergé.

### 5.3 λ n'est pas un hyperparamètre à régler

Balayage sur trois ordres de grandeur, quatre prédictions posées d'avance.

| # | prédiction | mesure | verdict |
|---|---|---|---|
| P1 | `biais_prix` se dégrade quand λ croît | ×0.82 [0.54 ; 1.43] puis ×1.35 [0.89 ; 2.66] | **non concluante** |
| P2 | `rmse_prix_forme` stable ou meilleure | ×0.70 [0.53 ; 1.14] | stabilité compatible |
| P3 | `rmse_delta` s'améliore puis plafonne | ×0.55 [0.43 ; 0.78] puis ×1.03 [0.80 ; 1.12] | **vérifiée** |
| P4 | `fraction_gamma_negatif` s'effondre | −0.195 [−0.265 ; −0.083], 22 % → 0 % | **vérifiée** |

P1 n'est pas corroborée : les médianes dessinent bien une courbe en U — minimum à
λ = 1, remontée à λ = 1000 — mais aucune comparaison n'atteint la significativité.
Le diagnostic de §3.4 conserve donc le statut d'explication plausible ; il ne
devient pas une prédiction vérifiée.

L'hypothèse secondaire selon laquelle « λ achèterait de la cohérence financière
après avoir cessé d'acheter de la précision » est également écartée : au-delà de
λ = 1, ni le gamma (−0.0225 [−0.0575 ; +0.0325]) ni le delta (+0.0011 [−0.0103 ;
+0.0057]) ne bougent significativement. **Les deux saturent ensemble.**

Résultat pratique, et c'est un argument en faveur de la méthode : elle est
**insensible à λ sur trois ordres de grandeur** dès lors que λ ≳ 0.5. Ce qui compte
est de *mettre* un terme différentiel, pas de le doser.

### 5.4 En couverture : le seul test qu'un desk reconnaîtrait

Une RMSE ne dit pas si un modèle est utilisable. Nous vendons un call et le
couvrons en delta sur [0, T], sur 10 000 trajectoires, à trois fréquences de
rebalancement. Le modèle prend ici deux entrées `(S₀, τ)` — couvrir réclame le
delta à chaque date — et l'autodiff rend deux dérivées par trajectoire au lieu
d'une : **la méthode ne change pas d'une ligne**, ce qui est en soi un résultat.

Deux contraintes rendent la comparaison interprétable. Les trois stratégies sont
appliquées aux **mêmes trajectoires**, elles-mêmes extraites d'une trajectoire fine
de pas ppcm(12, 52, 252) = 3276, si bien que changer de fréquence ne change *que*
la fréquence. Et le call est vendu au **même prix analytique** (10.4506 €) dans les
trois cas — sinon le PnL mélangerait erreur de pricing et erreur de couverture.

La stratégie « delta analytique » n'est pas un concurrent : c'est le **plancher**,
l'erreur de discrétisation irréductible qu'un modèle parfait subirait aussi.

| fréquence | plancher analytique | classique : ×σ / ×VaR99 | twin : ×σ / ×VaR99 |
|---|---|---|---|
| 12 | σ 1.922 € · VaR99 5.400 € | ×1.09 / ×1.07 | ×1.01 / ×1.01 |
| 52 | σ 0.959 € · VaR99 2.661 € | ×1.37 / ×1.29 | ×1.04 / ×1.02 |
| 252 | σ 0.437 € · VaR99 1.118 € | **×2.37 / ×2.17** | **×1.25 / ×1.23** |

En valeurs absolues à 252 rebalancements, la perte extrême à 99 % vaut **2.423 €**
pour le classique contre **1.369 €** pour le twin, plancher à 1.118 €. Les deux
rapports sont donnés séparément parce qu'un multiplicateur unique serait ambigu :
celui de l'écart-type ne s'applique pas à la VaR, les distributions n'ayant pas la
même forme.

![Figure 3](resultats/exp3_pnl_couverture.png)

*Figure 3 — Distribution du PnL résiduel. À 252 rebalancements, la distribution du
twin se superpose presque à la référence analytique ; celle du réseau classique
reste nettement plus étalée.*

**Rebalancer plus souvent ne sauve pas un mauvais delta**, et c'est le résultat le
plus contre-intuitif de cette section. À basse fréquence l'erreur de discrétisation
écrase tout et les trois stratégies se valent ; quand elle s'effondre, la qualité
du delta devient le facteur limitant. L'erreur imputable au modèle, isolée par
décomposition de variance, est divisée par trois environ à toutes les fréquences
(×3.24, ×3.13, ×2.87), mais les intervalles se recouvrent : il n'y a **aucune
différence détectable** d'une fréquence à l'autre, ce qui est compatible avec —
sans l'établir — une propriété du modèle indépendante du protocole de couverture.

### 5.5 Ce qui reste hors de portée

Trois réserves qui limitent la portée de ces chiffres, avant d'aborder la
discussion. Sous n = 256, les deux modèles échouent, les IQR se recouvrent, et sur
le gamma négatif le twin est plus mauvais : ce régime n'a rien à dire sur la
méthode. Près de l'échéance, le modèle `(S, τ)` décroche — RMSE du delta entre
0.065 et 0.13 à τ = 1/252 contre 0.006 à 0.02 aux maturités longues — parce que
`√τ` a une dérivée infinie en 0 et que le delta y tend vers une marche d'escalier
qu'un réseau lisse ne peut que lisser. Enfin les deux réseaux restent au-dessus du
plancher analytique : **le twin ne rend pas la couverture parfaite, il en réduit la
dégradation.**

---

## 6. Discussion : pourquoi le facteur annoncé n'apparaît-il pas ?

### 6.1 L'hypothèse dimensionnelle, et sa réfutation

L'explication naturelle de l'écart avec l'article est que notre problème est trop
simple : en une dimension, un réseau ordinaire interpole déjà bien, et le terme
différentiel n'a pas grand-chose à corriger. L'argument de comptage (§2.3) prédit
alors que **le gain doit croître avec la dimension**.

Nous avons testé cette prédiction dans deux régimes. D'abord cinq paramètres
`(S, K, T, r, σ)`, où la formule fermée reste disponible comme vérité terrain.
Puis un **panier de cinq sous-jacents corrélés**, `max(Σwᵢ·Sᵢ(T) − K, 0)`, pour
lequel il n'existe pas de formule fermée : la vérité terrain devient un Monte Carlo
de référence à 400 000 trajectoires par point de test (erreur-type médiane 0.018 €,
très en dessous des RMSE mesurées de 0.26 à 3.4 €). C'est le régime qui justifie la
méthode — une grille de différences finies y coûte `O(N^d)` et une régression
polynomiale exigerait de deviner quels termes croisés ajouter.

| régime | rapport de précision | IC 95 % |
|---|---|---|
| 1 dimension | ×2.16 | [1.93 ; 2.42] |
| cinq paramètres | **×1.31** | [1.21 ; 1.40] |
| panier de cinq actifs (ρ = 0.5) | **×1.33** | [1.29 ; 1.39] |

**Le gain ne croît pas : il décroît.** Le test compare les deux *distributions*
bootstrap, et non l'intervalle d'un régime à l'estimation ponctuelle de l'autre —
la valeur 1D porte sa propre incertitude, et la traiter comme exacte surestimerait
la significativité.

| régime | écart au 1D | IC 95 % |
|---|---|---|
| cinq paramètres | +0.85 | [+0.60 ; +1.13] |
| panier | +0.82 | [+0.59 ; +1.09] |

Les deux intervalles excluent zéro par le haut, et largement. **L'hypothèse que
nous avions nous-même avancée est réfutée par la mesure.**

![Figure 4](resultats/exp4_dimension.png)

*Figure 4 — Les deux régimes de dimension 5. Les courbes restent parallèles, mais
l'écart entre elles est nettement plus faible qu'en dimension 1.*

### 6.2 Deux explications concurrentes, l'une écartée, l'autre partiellement retenue

**La capacité du réseau — écartée.** Le réseau était resté à 4 × 32 neurones :
très surdimensionné pour une fonction lisse d'une variable, possiblement limitant
pour une surface à cinq entrées. Si les deux modèles butaient sur le même plafond
d'approximation, leurs erreurs se rejoindraient quelle que soit la qualité des
labels et le rapport se comprimerait **mécaniquement** — on mesurerait une limite
d'architecture en croyant mesurer une propriété de la méthode.

La phase entière a été rejouée à 128 neurones par couche (×4 en largeur, **×16 en
nombre de poids par couche cachée**), tout le reste identique : ×1.34 [1.28 ; 1.43]
et ×1.38 [1.28 ; 1.51]. Les rapports montent légèrement et restent très loin du
×2.16 de la 1D. **La décroissance n'est pas un artefact de capacité.**

**La colinéarité des dérivées — corroborée.** Le comptage `1 + d` suppose que les
*d* dérivées apportent *d* informations **distinctes**. Sur un panier équipondéré,

```
∂Y/∂Sᵢ(0) = e^(−rT) · 1_{A(T)>K} · Sᵢ(T) / (d · Sᵢ(0))
```

les cinq composantes partagent le **même indicateur** et, si les actifs sont
corrélés, des rapports `Sᵢ(T)/Sᵢ(0)` très semblables : le vecteur gradient pointe
presque toujours dans la même direction. Le contenu informationnel effectif est
alors bien inférieur à `1 + d`.

Prédiction posée **avant** de regarder les données : le rapport de précision doit
croître quand ρ décroît. Balayage à 3 corrélations × 4 budgets × 20 graines, les
graines étant **appariées entre corrélations** — à graine fixée, spots et normales
tirés sont identiques d'un ρ à l'autre, seule la matrice de Cholesky change.

| ρ | rapport de précision |
|---|---|
| 0.00 | ×1.41 [1.34 ; 1.49] |
| 0.50 | ×1.33 [1.29 ; 1.39] |
| 0.90 | ×1.25 [1.17 ; 1.33] |

Différence appariée `rapport(ρ=0) − rapport(ρ=0.9)` : **+0.164 [+0.053 ; +0.275]**,
intervalle excluant zéro, médianes monotones. **L'hypothèse est corroborée.**

**Mais elle ne suffit pas, et c'est le point important.** Même décorrélé, le rapport
plafonne à ×1.41, très loin du ×2.16 de la 1D. Mesurée en log — l'échelle où un
rapport de précision est un décalage vertical — la corrélation rend compte de
**23 % de l'écart 1D → panier, IC [8 % ; 37 %]**. Les quatre cinquièmes restants
n'ont pas d'explication établie.

*Réserve.* ρ change aussi la difficulté du problème : à ρ élevé la volatilité
effective du panier est plus grande et les RMSE des *deux* modèles montent. Le
rapport compare deux modèles sur le même problème, ce qui neutralise l'essentiel de
cet effet — mais pas par construction.

### 6.3 Une piste que nos données soutiennent sans la trancher

Avec le réseau élargi, le rapport **croît nettement avec le budget** sur le panier :
×1.22, ×1.34, ×1.41, **×1.68** de n = 512 à n = 32 768, là où le réseau nominal
reste entre ×1.28 et ×1.40. C'est un argument concret — et non plus une précaution
rhétorique — en faveur de l'idée que **nos budgets en dimension 5 sont peut-être
pré-asymptotiques**. Le régime où le gain s'exprimerait pourrait commencer au-delà
de ce que nous avons testé, auquel cas la décroissance mesurée serait vraie *sur
cette plage de budgets* et non en général. Le vérifier demanderait des budgets hors
de portée du calcul dont nous disposons.

---

## 7. Limites

- **Le facteur 100 à 1000 n'est reproduit nulle part**, et la montée en dimension
  ne le fait pas apparaître. Notre dimension ne monte qu'à 5, alors que les
  chiffres de Huge & Savine portent sur des produits bien plus grands et
  path-dependent : rien ici ne dit ce qui se passe à d = 20.
- **Les quatre cinquièmes de la décroissance en dimension restent inexpliqués.**
- **Les budgets en dimension 5 sont peut-être pré-asymptotiques** (§6.3).
- **Comparer un rapport de précision entre régimes** suppose cette grandeur
  comparable d'un problème à l'autre. Les trois problèmes n'ont pas la même
  difficulté intrinsèque ; c'est une hypothèse de lecture, pas un fait. La même
  réserve vaut à l'intérieur du balayage en ρ.
- **Sous n = 256, l'avantage du twin n'est pas établi**, et il est parfois pire.
- **L'expérience de couverture repose sur 5 graines d'entraînement.** Le bootstrap
  à deux niveaux fait porter l'essentiel de l'incertitude sur les 10 000
  trajectoires, mais la dispersion entre jeux appris reste estimée sur cinq points.
  C'est le maillon faible actuel, et nous le déclarons plutôt que de le corriger :
  l'écart mesuré (2.42 € contre 1.37 €) n'est pas à la limite de la
  significativité.
- **Près de l'échéance, le modèle décroche** (§5.5), et c'est là que se loge
  l'essentiel de l'erreur de couverture résiduelle.

---

## 8. Conclusion

| Question | Réponse mesurée |
|---|---|
| Le twin bat-il la baseline sur les Grecques ? | Oui — ×2.16 [1.93 ; 2.42] en 1D |
| Converge-t-il plus vite ? | Non — pentes indistinguables, gain constant de ×5.4 [4.0 ; 7.8] |
| Le facteur 100 à 1000 est-il reproduit ? | Non, ni en 1D ni en dimension 5 |
| Le gain croît-il avec la dimension ? | Non — il décroît : +0.82 [+0.59 ; +1.09] d'écart au 1D |
| Pourquoi ? | Colinéarité des dérivées, corroborée (+0.164 [+0.053 ; +0.275]) mais ne couvrant que 23 % [8 % ; 37 %] |
| λ demande-t-il un réglage fin ? | Non — insensible sur trois ordres de grandeur dès λ ≳ 0.5 |
| Les Grecques sont-elles exploitables ? | Oui : 0 % de gamma négatif, IQR [0 ; 0], contre 3.3 % [0.4 % ; 12.3 %] |
| **Le gamma s'améliore-t-il sans être supervisé ?** | **Oui — ×2.43 [2.09 ; 2.82], et il n'entre dans aucune loss** |
| Cela change-t-il quelque chose en couverture ? | Oui : VaR 99 % de 1.369 € contre 2.423 €, plancher 1.118 € |

**Le résultat le plus solide de ce travail n'est pas l'efficacité de données : c'est
la qualité des Grecques et sa traduction en couverture.** C'est aussi le seul test
qu'un professionnel reconnaîtrait, et il départage nettement les deux modèles là où
la RMSE ne montrait qu'un facteur deux.

**Le plus intéressant à défendre est ailleurs :** cette qualité s'étend à une
dérivée que l'on n'entraîne jamais. Le terme différentiel ne corrige pas une sortie,
il restreint la classe de fonctions apprises — ce qui suggère que la bonne façon de
lire la méthode n'est pas « apprentissage multi-tâches sur les Grecques » mais
« régularisation par contrainte de régularité, dont les labels différentiels sont le
véhicule ».

Enfin, un mot sur ce que ce travail dit de la reproduction elle-même. Nous
n'avons pas retrouvé le résultat central de l'article. Deux attitudes étaient
possibles : chercher la configuration qui le ferait apparaître, ou construire le
protocole le plus capable de nous contredire et rapporter ce qu'il donne. Nous avons
choisi la seconde, et c'est ce qui a permis de réfuter notre propre hypothèse
explicative — puis d'en tester une autre, qui n'explique qu'un cinquième du
phénomène. **Ce cinquième mesuré vaut mieux qu'une explication complète non
testée.**

---

## Annexe A — Recommandation au groupe

Le tableau de synthèse du cadrage annonce « Differential ML : coût en données très
faible ». Sur nos mesures, la formulation exacte est « **coût en données modérément
plus faible (×5), Grecques nettement meilleures (×2.2 en RMSE, gamma négatif
éliminé), et gain net en couverture (VaR divisée par ~1.8)** ». Il vaut mieux
corriger le tableau que défendre un chiffre que nos propres données contredisent.

## Annexe B — Écarts assumés par rapport au prototype

Quatre corrections au prototype `differential_ml.py`, toutes justifiées :
initialisation partagée entre les deux modèles (§4.1) ; portabilité GPU d'un
scalaire créé sur CPU ; validation du simulateur au spot exact avec critère des
2 erreurs-types explicite ; double précision pour les portes 4 et 5, un quotient
différentiel en float32 plafonnant vers `1e-3` d'erreur d'arrondi.

Par rapport au cadrage, le vega tabulé à `37.52` est l'arrondi de `37.5240` ;
exiger `1e-4` contre la valeur arrondie était mathématiquement impossible. La
configuration retient la valeur exacte.

## Annexe C — Reproductibilité

Tout est déterministe depuis la graine unique du `config.yaml`, propagée à
`random`, `numpy` et `torch`, avec des flux aléatoires séparés pour les données et
pour l'initialisation des poids. Aucun nombre magique n'existe hors du YAML.

```bash
pip install -r requirements.txt
python -m pytest tests/ -v -s                      #   32 s — 16 portes
python experiences/exp1_efficacite_donnees.py      # 4467 s — 20 graines
python experiences/exp2_etude_lambda.py            # 1675 s — 20 graines
python experiences/exp3_pnl_couverture.py          #  179 s
python experiences/exp4_dimension.py               # 2815 s — 20 graines
python experiences/controle_capacite.py            # 27424 s — 10 graines, réseau élargi
python experiences/exp5_correlation_panier.py      # 4108 s — balayage en ρ
# les analyse_exp*.py relisent les CSV sans rien réentraîner
```

Un contrôle croisé gratuit valide ce déterminisme de bout en bout : le bras ρ = 0.5
du balayage de corrélation rejoue exactement le régime « panier », par un autre
script et avec une référence Monte Carlo recalculée de zéro. Les deux références
(plus de 200 millions de trajectoires chacune) donnent des deltas **identiques au
bit près** et des prix à `3.5 × 10⁻¹⁶` ; sur les 160 entraînements communs,
`rmse_delta` est **bit-identique sur les 160 lignes**.

## Annexe D — Le journal de vérification

`RAPPORT.md` conserve le déroulement chronologique du travail et, en §6, la liste
des treize erreurs commises et corrigées — dont quatre trouvées par relecture
externe. Un motif s'en dégage, qui a servi de fil directeur au présent rapport :
**presque toutes consistaient à conclure plus que la mesure n'autorisait.**

---

### Référence

Huge, B. & Savine, A. (2020). *Differential Machine Learning*. Danske Bank.
arXiv:2005.02347.
