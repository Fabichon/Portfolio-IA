# Rapport de réalisation — Partie 3, Differential Machine Learning

Franck Danielou — Master MACIA, CY Cergy Paris Université
Document destiné à la relecture. Il rend compte du **travail effectué** : les
décisions de protocole et leurs raisons, les résultats avec leurs intervalles de
confiance, les erreurs commises en cours de route, et ce qui reste fragile. La
documentation d'usage est dans `README.md` ; on ne la répète pas ici.

**Nature du document.** C'est un journal d'ingénierie, organisé
chronologiquement — ce qui a été décidé, ce qui a été mesuré, ce qui a été raté.
Le rapport final devra être argumentatif (la question, la méthode, le résultat)
et §6 y deviendra une sous-section resserrée plutôt qu'un chapitre de même rang
que les résultats. Les deux documents n'ont pas le même office : celui-ci sert à
être attaqué.

---

## 1. Point de départ et périmètre

Le point de départ est `differential_ml.py`, un prototype fonctionnel mais
monolithique de la méthode de Huge & Savine (Danske Bank, 2020) : un twin
network entraîné sur des labels (payoff, dérivées pathwise) produits par un
simulateur Monte Carlo différentiable, avec la loss composite

```
L = MSE(V) + λ · MSE(∇V)
```

Le prototype a été traité comme la **référence méthodologique** : aucun de ses
choix n'a été modifié sans raison explicite, et les quatre écarts assumés sont
listés en §8.

Livré : un projet structuré (11 modules, 5 scripts d'expérience, 4 scripts
d'analyse), 16 portes de validation, et cinq phases d'expériences dont les
résultats bruts sont versionnés en CSV.

---

## 2. Les quatre décisions de protocole qui structurent tout

Ce sont elles qui méritent le plus d'attention en relecture, parce qu'elles
conditionnent l'interprétation de tous les chiffres.

### 2.1 Le budget de calcul se compte en pas de gradient, pas en époques

Fixer un nombre d'époques confondrait efficacité de données et budget de calcul.
Pire : à budget d'époques constant, un jeu de 64 trajectoires reçoit **1 pas de
gradient par époque** contre 52 pour un jeu de 16 384 — soit 50 fois moins de
calcul, exactement le confondant qu'on cherche à écarter.

Le budget est donc plafonné en pas (30 000) et décidé par arrêt anticipé sur un
jeu de validation tenu à part et **lui aussi bruité** (labels Monte Carlo,
jamais la formule fermée). Le nombre de pas réellement consommés est journalisé
et rapporté dans chaque CSV.

### 2.2 Le critère de sélection est identique pour les deux modèles — et c'est une concession explicite à la baseline

Surveiller chaque modèle sur sa propre loss paraissait naturel. Mesuré : à
n = 1024 (205 points de validation), la baseline surveillée sur `MSE(V)` seule
s'est vu attribuer son **pire** point de contrôle. L'écart de qualité réel est
noyé sous l'erreur d'échantillonnage du plancher de bruit des payoffs.

Le critère retenu est donc la loss composite pour les deux modèles. **La
baseline bénéficie ainsi des labels différentiels pour la sélection de modèle,
jamais pour l'entraînement** : ce choix lui est favorable, et rend la comparaison
conservatrice. Formulé ainsi c'est un point fort ; non formulé ce serait une
faille, d'où sa présence dans le README et dans l'en-tête de `exp1`.

### 2.3 Moyennage des poids (Polyak-Ruppert) — rendu nécessaire par un diagnostic

Constat, époque par époque : `RMSE prix ≈ |biais prix|`, la courbe entière
flottant entre −1,5 € et +2,5 € pendant que la RMSE du delta restait à 0,013.
**L'erreur de prix du twin est un décalage vertical, pas une erreur de forme.**

Interprétation : le terme différentiel contraint la pente ∂V/∂S ; la constante
d'intégration n'est vue que par le terme de valeur, noyé dans le bruit des
payoffs, et exécute une marche aléatoire de pas proportionnel au learning rate.
Cette marche étant **non biaisée**, on l'estime en moyennant les poids. C'est le
modèle moyenné qui est surveillé, sélectionné et retourné.

Un recuit adaptatif du learning rate avait été essayé d'abord : il gelait le pas
trop tôt, la validation « plafonnant » immédiatement puisque son plancher de
bruit écrase le signal.

**Ce que le balayage de λ ne remet pas en cause.** La phase 3 conclut que la
prédiction P1 est *non concluante* (§5), ce qui pourrait se lire comme « une
décision d'architecture prise sur une hypothèse que les données ne confirment
pas ». Ce n'est pas le cas, et il faut distinguer deux choses :

- ce qui justifie le moyennage est une **mesure directe et indépendante** —
  `RMSE prix ≈ |biais prix|` époque par époque, la RMSE du delta restant à
  0.013. Elle ne dépend d'aucun balayage : elle établit que l'erreur de prix
  *est* un décalage vertical, ce qui suffit à motiver un estimateur de moyenne ;
- ce que la phase 3 testait est une **conséquence supplémentaire** du mécanisme
  proposé pour expliquer ce décalage (que la marche s'aggrave quand λ augmente).
  Cette conséquence n'est pas ressortie.

Le diagnostic tient donc, son explication mécanique reste une hypothèse. Le
moyennage serait justifié même si l'explication était fausse.

### 2.4 Baseline honnête, vérifiée par un contrôle bloquant

Mêmes données, **mêmes poids initiaux**, même ordre de batches, même critère de
sélection, même plafond. Seul λ diffère — λ = 0 *est* la baseline.

Le prototype instanciait `TwinNet()` deux fois de suite : les deux modèles ne
partaient donc ni des mêmes poids ni du même ordre de batches, et une part de
l'écart mesuré était du bruit d'initialisation. Corrigé, et vérifié de deux
façons : un test unitaire sur l'identité des poids initiaux, et un contrôle
**bloquant** en phase 3 qui relit le CSV de la phase 2 et lève une
`AssertionError` si λ = 0 ne reproduit pas la baseline à 1e-12 près. Écart
mesuré : **0.000e+00**.

Ce contrôle s'est renforcé tout seul quand la phase 2 est passée à 20 graines : il
apparie par graine, il n'en trouvait donc que 5 en commun avec la phase 3, il en
apparie maintenant **20 sur 20**. L'écart reste exactement nul — ce qui vérifie
aussi, incidemment, que la relance de la phase 2 a bien reproduit les mêmes
modèles graine par graine.

---

## 3. Séparation des métriques de performance et des diagnostics

Deux familles, à ne jamais mettre en regard :

- **Performance** — `rmse_prix`, `rmse_delta`, `rmse_gamma`,
  `fraction_gamma_negatif`, `gamma_min`.
- **Diagnostic** — colonnes suffixées `_diagnostic_oracle` (`biais_prix`,
  `rmse_prix_forme`). Elles retirent un décalage estimé **sur la grille de
  test**, donc à partir de la vérité terrain : ce sont des RMSE corrigées par un
  oracle. Elles éclairent le mécanisme mais ne mesurent aucune performance
  atteignable.

Règle appliquée partout : **aucun écart n'est commenté sans son intervalle de
confiance**, obtenu par bootstrap à 10 000 tirages sur graines appariées. Une
prédiction dont l'intervalle contient la valeur neutre est déclarée *non
concluante*, jamais vérifiée.

---

## 4. Les 16 portes de validation

Toutes doivent passer avant la moindre expérience (`pytest tests/ -v -s`, 32 s).

| # | Vérification | Résultat |
|---|---|---|
| 1 | formules fermées : prix, delta, vega | à `1e-4` |
| 2 | prix Monte Carlo → analytique, 2 000 000 trajectoires | `0.26` erreur-type |
| 3 | delta pathwise moyen → `N(d₁)` | `0.23` erreur-type |
| 4 | autodiff = formule pathwise, **trajectoire par trajectoire** | `4.4e-16` |
| 4 bis | idem en float32, la précision de production | `2.4e-07` |
| 5 | gradient du réseau = quotient différentiel centré | `4.6e-10` |
| 5 bis | `create_graph=True` : la loss sur ∇V atteint les poids | contre-épreuve incluse |
| 6a | double autodiff sur le prix BS = `Γ` analytique | `3.9e-17` |
| 6b | gamma du réseau vs différences finies (teste la dénormalisation) | `2.6e-10` |
| 7 | dérivée pathwise en maturité → `∂V/∂T` analytique | `0.20` erreur-type |
| 8 | moteur de couverture : PnL moyen nul, écart-type en `1/√n` | rapports `1.95` / `1.99` |
| 9 | les **cinq** dérivées pathwise → les cinq Grecques fermées | `0.20` à `0.37` erreur-type |
| 10 | panier à ρ = 1 → redonne exactement le call vanille | `0.47` erreur-type |
| 10 bis | delta pathwise du panier = formule, point à point | `1.1e-16` |

Plus deux tests d'architecture : refus explicite d'une activation `relu`, et
identité des poids initiaux entre baseline et twin.

**Deux portes méritent un mot en relecture.**

*Porte 5 bis.* L'énoncé demandait de comparer le gradient du réseau à un
quotient différentiel « pour vérifier que `create_graph=True` fait bien ce qu'on
croit ». Ce test a un angle mort : la **valeur** du gradient est identique avec
ou sans le drapeau, seul le rattachement au graphe change. Le test passait donc
même sur un réseau où la loss différentielle était débranchée — c'est-à-dire
exactement le cas qu'il devait détecter. La porte 5 bis rétropropage une loss
purement différentielle et vérifie que les poids reçoivent un gradient non nul,
avec la contre-épreuve `create_graph=False` qui doit lever une `RuntimeError`.

*Porte 10.* Il n'existe pas de formule fermée pour un panier arithmétique. Mais
il existe un cas dégénéré où la réponse est connue : avec ρ = 1, volatilités et
spots égaux, les cinq sous-jacents n'en font qu'un et le panier se réduit
exactement à un call vanille. C'est la seule vérification *exacte* possible sur
ce produit.

---

## 5. Résultats

### Phase 2 — efficacité de données (1 dimension)

**Relancée à 20 graines** après la phase 5 : une fois celle-ci portée à 20
graines, c'était la référence 1D qui limitait toute la comparaison
dimensionnelle. C'est aussi le chiffre le plus cité du travail — il devait être
le mieux déterminé, pas le moins.

Ajustement d'une loi de puissance sur le régime asymptotique (n ≥ 512),
bootstrap apparié :

| grandeur | 5 graines (avant) | **20 graines** |
|---|---|---|
| pente classique | −0.318 [−0.495 ; −0.053] | −0.429 [−0.495 ; −0.345] |
| pente twin | −0.351 [−0.586 ; −0.162] | −0.487 [−0.559 ; −0.404] |
| différence de pentes | −0.088 [−0.228 ; +0.175] | −0.058 [−0.166 ; +0.043] |
| **rapport de précision, RMSE delta** | ×2.18 [1.50 ; 2.52] | **×2.16 [1.93 ; 2.42]** |
| rapport de précision, RMSE gamma | ×2.04 [1.25 ; 2.43] | ×2.43 [2.09 ; 2.82] |
| rapport de précision, RMSE prix | ×1.35 [1.05 ; 1.77] | ×1.47 [1.30 ; 1.67] |
| gain horizontal en trajectoires | ×9.4 [5.0 ; **254**] | **×5.4 [4.0 ; 7.8]** |

L'estimation centrale du rapport de précision n'a pratiquement pas bougé
(2.18 → 2.16) : elle était juste. C'est sa **précision** qui change — l'intervalle
passe d'une largeur de 1.02 à 0.49.

L'IC de la différence de pentes contient toujours zéro : **les deux modèles
convergent à la même vitesse**, le twin est simplement décalé. Gain constant, et
non convergence plus rapide. Le résultat est maintenant obtenu avec des pentes
bien déterminées (±0.08 au lieu de ±0.22), donc pour une bonne raison et non par
manque de puissance — ce qui n'était pas acquis : un IC contenant zéro parce que
la mesure est floue et un IC contenant zéro parce que l'effet est nul se
ressemblent beaucoup sur le papier.

**Le gain horizontal devient citable.** À 5 graines il valait ×9.4 avec une queue
haute à 254, parce qu'il se calcule en `exp(−écart_log / pente)` et que la pente
ajustée frôlait zéro. Les pentes étant maintenant nettes, il vaut **×5.4 [4.0 ;
7.8]** : à qualité de delta égale, le réseau classique demande environ cinq fois
plus de trajectoires. C'est une mesure, plus un ordre de grandeur.

**Le facteur 100 à 1000 annoncé n'est pas reproduit** — et l'écart avec l'article
n'est plus imputable à notre imprécision.

### Gamma négatif — critère d'utilisabilité

Un gamma négatif sur un call est une impossibilité financière : le prix est
convexe en S. Un desk rejette le modèle sur ce seul constat, quelle que soit sa
RMSE, parce qu'il prescrit de vendre du sous-jacent quand le marché monte.

À n = 16 384 : **twin 0 % avec IQR [0 ; 0] et γ_min = +0.0018 ; classique 3.3 %
avec IQR [0.4 % ; 12.3 %] et γ_min = −0.0010.**

**Ce chiffre s'est affaibli en passant à 20 graines** et il faut le dire : à
5 graines j'annonçais « 0 % contre 12 % », la médiane du classique n'est plus
que de 3.3 %. L'écart reste net — le twin est à zéro avec un IQR nul, le
classique a un quartile supérieur à 12.3 % — mais l'annoncer comme « 12 % contre
0 % » serait citer une médiane à 5 points qui ne tient pas.

Ce qui, en revanche, se renforce : le twin est à **0 % de médiane dès n = 2048**,
et son IQR devient [0 ; 0] à n = 16 384, tandis que le classique reste positif à
tous les budgets. Le γ_min du twin devient franchement positif (+0.0018) alors
que celui du classique reste négatif (−0.0010).

Réserve importante : aucune des deux courbes n'est monotone, et le twin est
*pire* que le classique à n = 128 et 256 (22.8 % et 19.3 % contre 11.3 % et
10.8 %). À ces tailles le réseau classique est si sous-ajusté qu'il est quasi
affine — son gamma est proche de zéro **par défaut d'apprentissage**, pas par
correction. La métrique n'est interprétable que dans le régime convergé.

### Le gamma n'est jamais supervisé — et c'est le résultat le plus fort

Les labels différentiels sont des dérivées **premières** : `dYdX` est le vecteur
pathwise `∂Y/∂S₀`, rien d'autre. Le gamma du réseau est une dérivée **seconde du
réseau lui-même**, obtenue par double autodiff au moment de l'évaluation
(`entrainement.predire_gamma`). Il n'entre dans aucune loss, à aucun moment,
pour aucun des deux modèles. Vérifiable en une ligne : la loss composite
(`entrainement._perte_composite`) ne voit que `y` et `dydx`.

Et pourtant, sa RMSE s'améliore d'un facteur **×2.43 [2.09 ; 2.82]** — intervalle
qui exclut largement la valeur neutre — et sa fraction de valeurs négatives tombe
à zéro dès n = 2048.

C'est plus profond que « la loss différentielle améliore la dérivée qu'on lui
donne ». **Contraindre l'ordre 1 régularise la fonction entière, y compris à des
ordres jamais supervisés : le terme différentiel ne corrige pas une sortie, il
restreint la classe de fonctions apprises.** C'est ce qui distingue la méthode
d'un simple apprentissage multi-tâche, où chaque tête n'améliore que sa propre
cible.

**Une tentation à laquelle il ne faut pas céder.** Le rapport du gamma (×2.43)
est supérieur à celui du delta (×2.16) : il serait séduisant d'écrire que la
méthode aide *davantage* la dérivée non supervisée que la supervisée. Les deux
grandeurs viennent des mêmes entraînements, on peut donc les comparer en
apparié — et l'écart vaut **+0.272, IC [−0.113 ; +0.631]**. L'intervalle contient
zéro : **les deux rapports ne sont pas distinguables.** Ce qui est établi, et qui
suffit amplement, c'est que le gain sur la dérivée seconde est *du même ordre*
que sur la première.

Cette lecture éclaire aussi pourquoi une activation lisse est une contrainte
*architecturale* et non stylistique. Un réseau ReLU est affine par morceaux : son
delta est constant par morceaux, et son gamma vaut identiquement zéro presque
partout. La question « le modèle produit-il un gamma exploitable ? » n'a alors
même pas de sens à poser — il n'y a rien à régulariser à l'ordre 2. Le refus de
`relu` est levé explicitement dans `reseau.ReseauJumeau`, et testé.

### Phase 3 — effet de λ (20 graines)

| # | prédiction posée d'avance | mesure (IC 95 %) | verdict |
|---|---|---|---|
| P1 | `biais_prix` se dégrade quand λ augmente | ×0.82 [0.54 ; 1.43] puis ×1.35 [0.89 ; 2.66] | **non concluante** |
| P2 | `rmse_prix_forme` stable ou meilleure | ×0.70 [0.53 ; 1.14] | stabilité compatible |
| P3 | `rmse_delta` s'améliore puis plafonne | ×0.55 [0.43 ; **0.78**] puis ×1.03 [0.80 ; 1.12] | **vérifiée** |
| P4 | `fraction_gamma_negatif` s'effondre | −0.195 [−0.265 ; **−0.083**], 22 % → 0 % | **vérifiée** |

**P1 n'est pas corroborée.** Le diagnostic du décalage vertical (§2.3) prédisait
que le niveau se dégraderait à mesure que λ augmente. Les médianes dessinent bien
une courbe en U — minimum à λ = 1, remontée à λ = 1000 — mais aucune comparaison
n'est significative. **Le diagnostic conserve donc le statut d'explication
plausible ; il ne devient pas une prédiction vérifiée.**

L'hypothèse secondaire (« λ achète de la cohérence financière après avoir cessé
d'acheter de la précision ») est également écartée : au-delà de λ = 1, ni le
gamma (−0.0225 [−0.0575 ; +0.0325]) ni le delta (+0.0011 [−0.0103 ; +0.0057]) ne
bougent significativement. **Les deux saturent ensemble.**

Résultat pratique : la méthode est **insensible à λ sur trois ordres de
grandeur** dès lors que λ ≳ 0.5. Ce qui compte est de *mettre* un terme
différentiel, pas de le doser.

### Phase 4 — PnL de couverture (le test métier)

Trois stratégies sur les **mêmes trajectoires** — elles-mêmes extraites d'une
trajectoire fine de pas ppcm(12, 52, 252) = 3276, si bien que changer de
fréquence ne change *que* la fréquence — et **même prix de vente** (10,4506 €,
analytique) pour les trois.

Les deux rapports sont donnés **séparément**. Un multiplicateur unique serait
ambigu : celui de l'écart-type ne s'applique pas à la VaR, les deux distributions
n'ayant pas la même forme.

| fréquence | plancher analytique | classique : ×σ / ×VaR99 | twin : ×σ / ×VaR99 |
|---|---|---|---|
| 12 | σ 1.922 € · VaR99 5.400 € | ×1.09 / ×1.07 | ×1.01 / ×1.01 |
| 52 | σ 0.959 € · VaR99 2.661 € | ×1.37 / ×1.29 | ×1.04 / ×1.02 |
| 252 | σ 0.437 € · VaR99 1.118 € | **×2.37 / ×2.17** | **×1.25 / ×1.23** |

En valeurs absolues à 252 rebalancements : VaR 99 % de **2.423 €** pour le
classique contre **1.369 €** pour le twin, plancher analytique 1.118 €.

**Rebalancer plus souvent ne sauve pas un mauvais delta.** À basse fréquence
l'erreur de discrétisation écrase tout ; quand elle s'effondre, la qualité du
delta devient le facteur limitant.

#### La part imputable au modèle, et pourquoi son bootstrap est à deux niveaux

`σ_imputable = √(σ_total² − σ_plancher²)` est une soustraction **mal
conditionnée** dès que les deux termes sont proches : le bruit relatif y est
amplifié d'un facteur `(σ_total / σ_imputable)²`. Le bootstrap rééchantillonne
donc les **trajectoires** (en variables aléatoires communes aux trois stratégies,
de sorte que σ_plancher et σ_total soient recalculés sur les mêmes chemins) *et*
les graines d'entraînement.

| fréquence | amplification | classique | twin | rapport |
|---|---|---|---|---|
| 12 | ×6.6 | 0.815 € [0.430 ; 1.074] | 0.248 € [0.196 ; 0.363] | ×3.24 [1.77 ; 4.25] |
| 52 | ×2.1 | 0.900 € [0.498 ; 1.083] | 0.291 € [0.256 ; 0.337] | ×3.13 [1.58 ; 4.00] |
| 252 | ×1.2 | 0.939 € [0.552 ; 1.145] | 0.329 € [0.312 ; 0.376] | ×2.87 [1.47 ; 3.54] |

L'ordre des largeurs est maintenant celui qu'impose le conditionnement : le point
à 12 rebalancements est le moins bien déterminé (±40 % contre ±32 % à 252). Le
**rapport**, lui, reste bien plus stable que ses deux termes, parce que le bruit
de trajectoire se compense en partie entre numérateur et dénominateur — c'est
l'intérêt de l'appariement. Aucun tirage ne fait passer le twin sous le plancher
analytique, le rapport est donc défini partout.

**Ce qu'on peut en dire, et ce qu'on ne peut pas.** Les intervalles se recouvrent
tous d'une fréquence à l'autre : il n'y a **aucune différence détectable** entre
fréquences. C'est *compatible avec* — sans l'établir — une propriété du modèle
indépendante du protocole de couverture. Une absence de différence mesurable
n'est pas une constance démontrée, d'autant que le point à basse fréquence est
justement le moins bien déterminé.

### Phase 5 — montée en dimension

**Intégralement relancée à 20 graines** après la relecture (cf. §6, point 9). Le
nombre de graines figure dans le tableau, parce que c'est lui qui détermine si
l'intervalle en face signifie quelque chose.

| régime | rapport de précision | IC 95 % | graines |
|---|---|---|---|
| 1 dimension | ×2.16 | [1.93 ; 2.42] | 20 |
| cinq paramètres (S, K, T, r, σ) | ×1.69 | [1.55 ; 1.84] | 20 |
| panier de cinq actifs corrélés (ρ = 0.5) | ×1.33 | [1.29 ; 1.39] | 20 |

> Le régime « cinq paramètres » a été **remesuré** après que le groupe a adopté le
> domaine de la partie 1 (strike en moneyness, σ jusqu'à 0.80) : il valait ×1.31
> [1.21 ; 1.40] sur l'ancien domaine. Le panier et la 1D ne sont pas concernés.

Ce que le passage de 3 à 20 graines a changé, et qui mérite d'être noté : pour le
régime « cinq paramètres », l'intervalle à 3 graines était `[0.99 ; 1.36]` — il
**contenait 1**, c'est-à-dire l'absence de tout avantage du twin. À 20 graines il
devient `[1.22 ; 1.40]`. Pour le panier, en revanche, l'intervalle n'a presque pas
bougé (`[1.26 ; 1.38]` → `[1.29 ; 1.39]`) : les trois graines étaient tombées
juste. C'était de la chance, pas de la méthode — et on ne pouvait pas le savoir
avant de refaire le calcul.

**L'hypothèse avancée en phase 2 ne se vérifie pas telle quelle.** J'avais
expliqué l'absence du facteur 100–1000 par un argument d'information (en dimension
d, un échantillon différentiel porte 1 + d nombres au lieu de 1, donc l'avantage
devrait croître avec d). Agrégé sur les budgets, le gain décroît.

Le test compare les deux **distributions** bootstrap, et non l'intervalle d'un
régime à l'estimation ponctuelle de l'autre : la valeur 1D n'est pas une
constante, elle porte sa propre incertitude, et la traiter comme exacte
surestimerait la significativité. Écart au régime 1D :

| régime | écart au 1D | IC 95 % |
|---|---|---|
| cinq paramètres | +0.47 | [+0.20 ; +0.77] |
| panier | +0.82 | [+0.59 ; +1.09] |

**Mais cette valeur agrégée est trompeuse, et c'est l'erreur n° 13.** Budget par
budget, le rapport des cinq paramètres vaut ×1.42, ×1.47, ×2.00, ×1.95 : il
**croît** (+0.53 [+0.26 ; +0.91]) et rejoint la 1D au plus gros budget, où l'écart
vaut +0.32 [−0.27 ; +1.09] et contient zéro. Le panier, lui, reste plat
(+0.13 [−0.02 ; +0.32]) et significativement en dessous.

Ce qui distingue les deux régimes n'est donc pas la dimension — elle vaut 5 dans
les deux cas — mais le fait que les cinq dérivées soient **indépendantes** d'un
côté et **quasi colinéaires** de l'autre.

Les deux intervalles excluent zéro par le haut, et largement. Les bornes basses
valaient +0.18 et +0.16 tant que la référence 1D reposait sur cinq graines ;
elles sont maintenant à +0.60 et +0.59. **La conclusion la plus attaquable du
travail est désormais la mieux étayée.**

La référence Monte Carlo du panier (400 000 trajectoires par point de test) a une
erreur-type médiane de **0.018 €**, très en dessous des RMSE mesurées (0.26 à
3.4 €) : elle ne noie pas le signal.

### Le contrôle de capacité — l'explication facile, écartée

Le réseau était resté à 4 × 32 neurones depuis la phase 1 : très surdimensionné
pour une fonction lisse d'une variable, possiblement limitant pour une surface à
cinq entrées. Si les deux modèles butaient sur le même plafond d'approximation,
leurs erreurs se rejoindraient quelle que soit la qualité des labels et le
rapport se comprimerait **mécaniquement** — on mesurerait une limite
d'architecture en croyant mesurer une propriété de la méthode.

`controle_capacite.py` rejoue la phase entière à 128 neurones par couche — ×4 en
largeur, **×16 en nombre de poids par couche cachée** — tout le reste identique.
10 graines et non 20 : le run coûte environ quatre fois plus cher (7 h 36), et
c'est un contrôle de robustesse, pas le résultat rapporté.

| régime | nominal (32 neurones, 20 graines) | élargi (128 neurones, 10 graines) |
|---|---|---|
| cinq paramètres | ×1.69 [1.55 ; 1.84] | ×1.54 [1.44 ; 1.70] |
| panier | ×1.33 [1.29 ; 1.39] | ×1.38 [1.28 ; 1.51] |

Les valeurs agrégées ne remontent pas et l'écart au régime 1D reste positif
(+0.62 [+0.35 ; +0.90] et +0.77 [+0.52 ; +1.06]). **Rien de ce qui est décrit ici
n'est un artefact de capacité.** Les 160 entraînements du contrôle se sont tous
arrêtés par la validation, aucun n'a buté sur le plafond de pas.

**Ce que le contrôle apporte en plus.** Il **réplique la croissance du rapport
avec le budget** sur les cinq paramètres : +0.63 [+0.29 ; +0.99], avec d'autres
graines et une autre architecture. C'est la seconde mesure indépendante de l'effet
décrit en §5, et c'est ce qui permet de le traiter comme un fait plutôt que comme
une singularité d'un run.

### Pourquoi le gain décroît-il ? Une explication partielle, testée

Écarter l'explication par la capacité ne l'explique pas pour autant. Une
hypothèse existe, et elle est testable à peu de frais.

**L'argument.** Le comptage qui fonde la méthode — un échantillon différentiel
porte 1 + d nombres au lieu de 1 — suppose que les d dérivées apportent d
informations *distinctes*. Sur un panier équipondéré,

```
∂Y/∂Sᵢ(0) = e^(−rT) · 1_{A(T)>K} · Sᵢ(T) / (d · Sᵢ(0))
```

les cinq composantes partagent le même indicateur et, si les actifs sont
corrélés, des rapports `Sᵢ(T)/Sᵢ(0)` très semblables : le vecteur gradient pointe
presque toujours dans la même direction. Le contenu informationnel effectif d'un
échantillon est alors bien inférieur à 1 + d.

**La prédiction, posée avant de regarder :** le rapport de précision doit
*croître* quand ρ décroît.

`exp5_correlation_panier.py`, 3 corrélations × 4 budgets × 20 graines, protocole
de la phase 5 strictement inchangé. Les graines sont **appariées entre
corrélations** : à graine fixée, les spots et les normales Z tirés sont
identiques d'un ρ à l'autre, seule la matrice de Cholesky change. La différence
entre corrélations se mesure donc sur les mêmes jeux.

| ρ | rapport de précision (20 graines) |
|---|---|
| 0.00 | ×1.41 [1.34 ; 1.49] |
| 0.50 | ×1.33 [1.29 ; 1.39] |
| 0.90 | ×1.25 [1.17 ; 1.33] |

Différence appariée `rapport(ρ=0) − rapport(ρ=0.9)` : **+0.164, IC [+0.053 ;
+0.275]** — l'intervalle exclut zéro par le haut, et les trois médianes sont
monotones. **L'hypothèse est corroborée.**

**Mais elle ne suffit pas, et c'est le point important.** Même avec des actifs
décorrélés, le rapport plafonne à ×1.41, très loin du ×2.16 de la 1D. Mesurée en
log — l'échelle où un rapport de précision est un décalage vertical — la
corrélation rend compte de **23 % de l'écart 1D → panier, IC [8 % ; 37 %]**. Les
quatre cinquièmes restants n'ont pas d'explication établie.

*Réserve.* ρ change aussi la difficulté du problème : à ρ élevé la volatilité
effective du panier est plus grande et les RMSE des *deux* modèles montent. Le
rapport de précision compare deux modèles sur le même problème, ce qui neutralise
l'essentiel de cet effet — mais pas par construction. On ne peut pas exclure que
le rapport se comprime simplement parce que le problème est plus dur.

*Contrôle croisé gratuit.* Le bras ρ = 0.5 de ce balayage rejoue exactement le
régime « panier » de la phase 5, par un autre script et avec une référence Monte
Carlo recalculée de zéro. Deux comparaisons, toutes deux au niveau de la ligne :

- **La vérité terrain elle-même.** Les deux références — 512 points × 400 000
  trajectoires × 5 actifs, soit plus de 200 millions de trajectoires chacune —
  donnent des points de test et des **deltas identiques au bit près**, et des prix
  à 3.5 × 10⁻¹⁶ en relatif (formatage du CSV).
- **Les 160 entraînements communs.** `rmse_delta`, la grandeur sur laquelle
  reposent toutes les conclusions, est **bit-identique sur les 160 lignes** ;
  `rmse_prix` coïncide à 4.6 × 10⁻¹⁶.

Le déterminisme du protocole et l'appariement des graines se vérifient donc de
bout en bout, et pas seulement sur des médianes arrondies.

---

## 6. Erreurs commises et corrigées

Elles figurent ici parce qu'elles sont le meilleur angle de relecture. Les huit
premières ont été trouvées en relisant mon propre travail ; les points 9 à 12
viennent d'une relecture externe du présent rapport, et le 13 de ce qu'a révélé
la correction du 9. La distinction compte : elle dit ce que l'auto-audit a
attrapé et ce qu'il a laissé passer.

Un motif se dégage, et c'est le plus utile à retenir : **presque toutes ces
fautes consistent à conclure plus que la mesure n'autorise**, et plusieurs sont
des récidives de la même faute à un autre endroit du projet. Énoncer une règle
en §3 ne suffit pas à l'appliquer partout.

**1. Un gain horizontal faux, par artefact de maillage.** J'avais annoncé un
facteur 32 en cherchant le premier budget tabulé où l'enveloppe classique passe
sous le twin. Sur une grille en puissances de deux ce « premier budget » saute
d'un facteur 2 à 8, et il est maximal là où la courbe classique fait un plateau —
donc là où elle est le plus bruitée. J'avais de surcroît écrit que les deux
modèles « s'égalaient » alors que `0.0252 < 0.0328` : le classique était
meilleur. Remplacé par l'ajustement en loi de puissance avec bootstrap.

**2. Une conclusion tirée de médianes sans dispersion.** J'ai annoncé la
prédiction P1 « réfutée » sur la foi des médianes à 5 graines. Le bootstrap donne
un IC contenant la valeur neutre : la bonne formulation est *non concluante*.
C'était exactement la faute reprochée au point précédent. Le balayage a été
relancé à 20 graines.

**3. Une règle de verdict complaisante.** Mon test renvoyait « VÉRIFIÉE » dès que
l'IC contenait la valeur neutre — il habillait une absence de conclusion en
confirmation. Les trois issues sont désormais distinctes, et seule une prédiction
de *stabilité* peut être confirmée par un IC contenant le neutre.

**4. Un bootstrap en rapport sur une proportion.** Pour `fraction_gamma_negatif`,
diviser par une médiane qui tombe à zéro produisait un IC absurde (`[0 ; 2.5e10]`).
Les proportions se comparent en **différence**, avec 0 comme valeur neutre.

**5. Un verdict de phase 5 qui disait l'inverse de la mesure.** Ma logique ne
testait que l'exclusion de la valeur 1D, pas son **sens** : elle annonçait
« croissance établie » là où le gain décroissait. Corrigé.

**6. Un résultat de couverture présenté sur une seule graine.** Le premier run
donnait ×1.61 pour le classique à 252 rebalancements ; la médiane sur 5 graines
est ×2.37. La graine 0 était favorable. La figure met désormais en commun les
cinq graines, en densité.

**7. Une surinterprétation du plancher statistique — et sa suite.** Le script
concluait « le moyennage a épuisé la part optimisable » sur la foi d'un IC
contenant −0.5. Cet IC contenait aussi −0.1 et −0.9 : le test n'avait aucune
puissance. Ne pas pouvoir exclure le plancher n'est pas l'avoir établi.

*Suite, à 20 graines.* La pente vaut maintenant −0.523 [−0.614 ; −0.378] :
l'intervalle contient toujours −1/2 mais exclut −0.25 comme −0.75. La conclusion
est donc devenue licite — et le script la rend, parce que j'avais remplacé la
mise en garde **écrite d'avance** par un test calculé sur l'intervalle réellement
obtenu. C'est la morale de ce point : un avertissement récité alors qu'il est
devenu faux trompe autant qu'une conclusion trop forte.

**8. Un point aberrant qui n'en était pas un — et une explication trop propre.**
À n = 2048 en dimension 5, le run nominal à 3 graines donnait le twin *derrière*
la baseline (×0.59). Avec le réseau élargi ce point redevenait ×1.30, et j'en ai
conclu à une instabilité d'entraînement à 32 neurones.

Le passage à 20 graines montre que cette explication était trop propre. Les trois
graines d'origine donnaient des rapports de **0.49, 1.03 et 1.10** : *une seule*
tirait la médiane vers le bas. À 20 graines le point vaut ×1.23, sans toucher à
l'architecture. Le « point aberrant » était d'abord un artefact du protocole à
trois graines ; l'instabilité à 32 neurones existe peut-être, mais le contrôle de
capacité n'en apportait pas la preuve — il changeait deux choses à la fois.

Ce qui reste vrai et mérite d'être dit : **5 graines sur 20 voient encore le twin
perdre à ce budget.** Ce n'est pas une anomalie, c'est la dispersion réelle, et
elle n'était visible ni à 3 graines ni à travers une médiane.

**9. Un intervalle de confiance calculé sur trois graines.** La phase 5 portait
la conclusion qui *contredit l'article de référence* — donc celle qui sera le plus
attaquée — et elle s'appuyait sur un bootstrap à trois graines. Un bootstrap sur
trois éléments ne peut tirer que **dix multi-ensembles distincts** : les
percentiles à 2.5 % et 97.5 % valent en pratique le minimum et le maximum des
trois valeurs, et la couverture réelle de l'intervalle n'a rien à voir avec 95 %.

Le symptôme était visible dans mes propres chiffres : l'intervalle du panier,
`[1.26 ; 1.38]`, était **plus étroit** que le `[1.50 ; 2.52]` obtenu en 1D sur
cinq graines. Un intervalle qui rétrécit quand on réduit le nombre de graines est
la signature d'une sous-couverture ; mes trois valeurs étaient simplement tombées
proches. J'avais moi-même énoncé la règle contraire en §3 et corrigé exactement
cette faute au point 2 — la récidive était donc parfaitement repérable.

**Phase 5 intégralement relancée à 20 graines**, contrôle de capacité compris.

**10. Une constance affirmée à partir d'intervalles qui se recouvrent.** J'écrivais
que `σ_imputable` était « quasi constante d'une fréquence à l'autre, ce qui valide
la décomposition par les données ». Les trois intervalles se recouvraient presque
intégralement : je n'avais pas établi une constance, j'avais constaté une
**absence de différence détectable**. Même faute qu'au point 3, à l'autre bout du
projet.

**11. Une soustraction mal conditionnée dont l'incertitude n'était pas propagée.**
`σ_imputable = √(σ_total² − σ_plancher²)` amplifie le bruit relatif d'un facteur
`(σ_total/σ_imputable)²` — soit **6.6 à 12 rebalancements contre 1.2 à 252**. Le
point à basse fréquence devait donc être le plus bruité. Or mon intervalle à 12
était *relativement plus serré* (±29 %) que celui à 252 (±36 %) : l'inverse de ce
que le conditionnement impose.

La cause : mon bootstrap ne rééchantillonnait que les cinq graines
d'entraînement et traitait σ_plancher comme une constante exacte. Il ne propageait
donc **ni** l'incertitude Monte Carlo sur σ_total, **ni** celle sur le plancher.
Les cinq graines étaient tombées proches, rien de plus. Le bootstrap est
maintenant à deux niveaux — trajectoires en variables aléatoires communes ×
graines — et l'ordre des largeurs est redevenu celui qu'impose le
conditionnement (±40 % à 12 contre ±32 % à 252).

**12. Trois défauts de présentation qui fabriquaient des contradictions
apparentes.** Le tableau de la phase 4 donnait `σ 0.437 € · VaR99 1.118 €` puis un
multiplicateur unique `×2.37` : appliqué à la VaR il donne 2.65 €, alors que ma
conclusion annonçait 2.42 €. Le multiplicateur portait sur σ, mais rien ne le
disait — deux colonnes séparées désormais. Ensuite, `rmse_gamma` était **déclarée
métrique de performance en §3 et n'apparaissait nulle part** ; elle est maintenant
rapportée (et c'est loin d'être un détail, cf. §5). Enfin « réseau élargi ×4 »
désignait la largeur (32 → 128), soit ×16 le nombre de poids par couche : écrit
ainsi, le contrôle paraissait quatre fois plus faible qu'il ne l'était.

**13. Le maillon faible se déplace, il ne disparaît pas.** Une fois la phase 5
portée à 20 graines, c'est la référence 1D — restée à 5 — qui limitait toute la
comparaison dimensionnelle : l'écart mesuré devait ses bornes basses (+0.16,
+0.18) presque entièrement à l'incertitude de *ce* point. La phase 2 a donc été
relancée à son tour. Résultat : les bornes passent à +0.59 et +0.60, le gain
horizontal cesse d'exploser (×5.4 [4.0 ; 7.8] au lieu de ×9.4 [5.0 ; **254**]),
et le plancher statistique du niveau devient établi (point 7).

Deux chiffres se sont déplacés dans le mauvais sens, et il faut les dire :
la fraction de gamma négatif du réseau classique à n = 16 384 tombe de 12 % à
**3.3 %** — l'annonce « 0 % contre 12 % » reposait sur une médiane à cinq points
et ne tient pas —, et le rapport de précision passe de ×2.18 à ×2.16, changement
négligeable mais qui va dans le sens de la modestie. Le reste s'est renforcé.

La leçon générale : **augmenter le nombre de graines quelque part déplace le
maillon faible ailleurs, il ne le supprime pas.** Le maillon faible actuel est la
phase 4, à 5 graines d'entraînement.

**14. Une moyenne qui cachait une tendance — la plus coûteuse des quatorze.**
J'annonçais « le gain décroît avec la dimension, l'hypothèse est réfutée » sur la
foi d'un rapport de précision **agrégé sur les budgets**. Budget par budget, le
régime à cinq paramètres donne ×1.42, ×1.47, ×2.00, ×1.95 : le rapport **croît**
(+0.53 [+0.26 ; +0.91]) et rejoint celui de la 1D au plus gros budget, où l'écart
contient zéro (+0.32 [−0.27 ; +1.09]).

Trois choses rendent cette erreur instructive.

D'abord, **elle était déjà dans les données antérieures** : la même tendance y
valait +0.27 [+0.06 ; +0.49]. Aucun test n'a échoué, aucun chiffre n'était faux ;
je n'avais simplement jamais regardé cette coupe. Un protocole reproductible ne
protège pas d'une erreur d'interprétation, il rend seulement possible de la
trouver.

Ensuite, **je ne l'ai trouvée que par accident** — parce que le groupe a changé de
domaine d'échantillonnage et qu'il a fallu tout remesurer. Sans cette contrainte
externe, elle serait passée en soutenance.

Enfin, elle change la conclusion dans le bon sens : le contraste entre un régime à
dérivées indépendantes (qui rattrape la 1D) et un panier à dérivées colinéaires
(qui ne rattrape pas) **corrobore l'explication par la colinéarité** bien plus
directement que le balayage en ρ ne le faisait seul. La conclusion honnête était
plus intéressante que la conclusion pressée.

Motif commun aux quatorze : **conclure plus que la mesure n'autorise.** Ici, en
lisant une moyenne comme si elle décrivait chaque point.

---

## 7. Ce qui reste fragile

- **Le facteur 100 à 1000 n'est reproduit nulle part**, et la montée en dimension
  ne le fait pas apparaître. Notre dimension ne monte qu'à 5, alors que les
  chiffres de Huge & Savine portent sur des produits bien plus grands et
  path-dependent : rien ici ne dit ce qui se passe à d = 20.
- **La lecture par la redondance des dérivées n'est pas démontrée.** Trois
  mesures concordent avec elle — croissance du rapport avec le budget sur les
  paramètres indépendants, absence de croissance sur le panier, sens du balayage
  en ρ — mais aucune ne mesure directement le rang effectif du gradient. Le faire
  ne demande pas de réentraîner : c'est la suite naturelle du travail.
- **Le régime à cinq paramètres n'est convergé qu'aux deux plus gros budgets.**
  La conclusion « indistinguable de la 1D » repose sur ces deux points, et
  l'intervalle [−0.27 ; +1.09] reste large. Un budget de plus l'aurait resserré.
- **Deux entraînements du twin sur 80 ont buté sur le plafond de pas** au lieu de
  s'arrêter sur la validation : à ces points, les deux modèles ne sont pas
  également convergés.
- **Comparer un « rapport de précision » entre régimes** suppose que cette
  grandeur soit comparable d'un problème à l'autre. Les trois problèmes n'ont pas
  la même difficulté intrinsèque ; c'est une hypothèse de lecture, pas un fait.
  La même réserve vaut à l'intérieur du balayage en ρ.
- **En dessous de n = 256, l'avantage du twin n'est pas établi** : les deux
  modèles échouent, les IQR se recouvrent, et sur le gamma négatif le twin est
  *plus mauvais* que la baseline. Ce régime n'a rien à dire sur la méthode.
- **La phase 4 repose sur 5 graines d'entraînement.** Le bootstrap à deux niveaux
  fait porter l'essentiel de l'incertitude sur les trajectoires, dont il y a
  10 000, mais la dispersion entre jeux appris reste estimée sur cinq points.
- ~~Le plancher statistique du niveau n'est ni établi ni exclu~~ — **levé par le
  passage à 20 graines.** La pente du biais résiduel vaut −0.523 [−0.614 ;
  −0.378] : l'intervalle contient −1/2 et exclut désormais −0.25 comme −0.75. Le
  test a de la puissance, et le moyennage a bien épuisé la part optimisable. Voir
  §6 point 7 : c'est précisément la conclusion que je m'étais interdit de tirer
  quand l'intervalle était large.
- **Près de l'échéance, le modèle (S, τ) décroche** : RMSE du delta entre 0.065 et
  0.13 à τ = 1/252 contre 0.006 à 0.02 aux maturités longues. √τ a une dérivée
  infinie en 0 et le delta y tend vers une marche d'escalier qu'un réseau lisse ne
  peut que lisser. C'est là que se loge l'essentiel de l'erreur de couverture
  résiduelle.
- **Les deux réseaux restent au-dessus du plancher analytique** en couverture. Le
  twin ne rend pas la couverture parfaite, il en réduit la dégradation.

---

## 8. Écarts assumés par rapport au prototype et au cadrage

**Par rapport à `differential_ml.py`** — quatre corrections, détaillées dans le
README : initialisation partagée entre les deux modèles ; portabilité GPU d'un
scalaire créé sur CPU ; validation du simulateur au spot exact avec critère des
2 erreurs-types explicite ; double précision pour les portes 4 et 5, un quotient
différentiel en float32 plafonnant vers `1e-3` d'erreur d'arrondi.

**Par rapport au cadrage** — le vega tabulé à `37.52` est l'arrondi de `37.5240` ;
exiger `1e-4` contre la valeur arrondie était mathématiquement impossible. La
configuration retient la valeur exacte, ce qui permet la même tolérance sur les
trois grandeurs.

**Point à trancher avec le groupe.** Le tableau de synthèse du cadrage annonce
« Differential ML : coût en données très faible ». Sur nos mesures c'est « coût
en données modérément plus faible, Grecques nettement meilleures ». Il vaut mieux
corriger le tableau que défendre un chiffre que nos propres données contredisent.

**Le domaine à cinq paramètres a changé en cours de route.** Il était tiré à
strike indépendant du spot, `S` et `K` uniformes sur [50, 150]. Le groupe a
retenu le paramétrage en moneyness de la partie 1, `K = m·S` avec
`m ∈ [0.7, 1.3]`, et des bornes plus larges en volatilité — `σ ∈ [0.10, 0.80]`
contre [0.05, 0.60]. La phase 5, régime « cinq paramètres », a donc été relancée
intégralement ; les régimes 1D et panier ne sont pas concernés.

C'est un coût qu'on n'aurait pas payé si la partie 0 avait été faite avant le
code, comme le cadrage le prévoyait. Le contrat est maintenant écrit
(`../donnees_communes/PROTOCOLE_DONNEES.md`) et un test de conformité vérifie que
les trois chaînes du projet — Crank-Nicolson, formule fermée, Monte Carlo
différentiable — rendent bien les mêmes prix sur les mêmes points. Mieux vaut
énoncer cet enchaînement dans le rapport de groupe que de laisser croire que le
domaine avait été fixé d'emblée.

---

## 9. Conclusion

| Question | Réponse mesurée | Graines |
|---|---|---|
| Le twin bat-il la baseline sur les Grecques ? | Oui — ×2.16 [1.93 ; 2.42] en 1D ; ×1.69 [1.55 ; 1.84] et ×1.33 [1.29 ; 1.39] en dimension 5 | 20 |
| Converge-t-il plus vite ? | Non — pentes indistinguables (−0.058 [−0.166 ; +0.043]), gain constant de ×5.4 [4.0 ; 7.8] en trajectoires | 20 |
| Le facteur 100 à 1000 est-il reproduit ? | Non, ni en 1D ni en dimension 5 | — |
| Le gain décroît-il avec la dimension ? | Seulement quand les dérivées sont redondantes. Sur cinq paramètres indépendants, à budget convergé : +0.32 [−0.27 ; +1.09], indistinguable de la 1D | 20 |
| Et sur un panier corrélé ? | Là il décroît à tous les budgets : +0.82 [+0.33 ; +1.58] au plus gros | 20 |
| Pourquoi cette différence ? | Colinéarité des dérivées pathwise, corroborée par le balayage en ρ (+0.164 [+0.053 ; +0.275]) et par le contraste entre les deux régimes | 20 |
| λ demande-t-il un réglage fin ? | Non — insensible sur trois ordres de grandeur dès λ ≳ 0.5 | 20 |
| Les Grecques sont-elles exploitables ? | Oui : 0 % de gamma négatif, IQR [0 ; 0], contre 3.3 % [0.4 % ; 12.3 %] | 20 |
| **Le gamma s'améliore-t-il sans être supervisé ?** | **Oui — ×2.43 [2.09 ; 2.82], et il n'entre dans aucune loss** | 20 |
| Cela change-t-il quelque chose en couverture ? | Oui : erreur imputable au modèle ÷3 ; VaR 99 % 1.369 € contre 2.423 € | 5 × 10 000 traj. |

**Le résultat le plus solide de cette partie n'est pas l'efficacité de données —
c'est la qualité des Grecques et sa traduction en couverture.** C'est aussi le
seul test qu'un desk reconnaîtrait.

**Et le plus intéressant à défendre est ailleurs :** cette qualité s'étend à une
dérivée qu'on n'entraîne jamais. Le terme différentiel ne corrige pas une sortie,
il restreint la classe de fonctions apprises.

---

## 10. Reproductibilité

Tout est déterministe depuis la graine unique du `config.yaml`, propagée à
`random`, `numpy` et `torch`, avec des flux aléatoires séparés pour les données
et pour l'initialisation des poids. Aucun nombre magique n'existe hors du YAML.

```bash
pip install -r requirements.txt
python -m pytest tests/ -v -s                      #   32 s — 16 portes
python experiences/exp1_efficacite_donnees.py      # 4467 s — 20 graines
python experiences/analyse_exp1.py
python experiences/exp2_etude_lambda.py            # 1675 s
python experiences/analyse_exp2.py
python experiences/exp3_pnl_couverture.py          #  179 s
python experiences/analyse_exp3.py                 #   bootstrap à deux niveaux
python experiences/exp4_dimension.py               # 2815 s — 20 graines
python experiences/controle_capacite.py            # 27424 s — 10 graines, réseau élargi
python experiences/analyse_exp4.py
python experiences/exp5_correlation_panier.py      # 4108 s — balayage en ρ, 20 graines
python experiences/analyse_exp5.py
python experiences/exporter_dataset.py             # jeu de données pour le groupe
```

Deux fichiers ne sont pas versionnés parce qu'ils pèsent 15 Mo et se
reconstruisent à l'identique : `dataset_partie3_trajectoires.csv` et
`exp3_pnl_brut.csv`. Les CSV de synthèse et les figures, eux, sont dans le dépôt.
