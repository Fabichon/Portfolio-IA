# Rapport de réalisation — Partie 3, Differential Machine Learning

Franck Danielou — Master MACIA, CY Cergy Paris Université
Document destiné à la relecture. Il rend compte du **travail effectué** : les
décisions de protocole et leurs raisons, les résultats avec leurs intervalles de
confiance, les erreurs commises en cours de route, et ce qui reste fragile. La
documentation d'usage est dans `README.md` ; on ne la répète pas ici.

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

### 2.4 Baseline honnête, vérifiée par un contrôle bloquant

Mêmes données, **mêmes poids initiaux**, même ordre de batches, même critère de
sélection, même plafond. Seul λ diffère — λ = 0 *est* la baseline.

Le prototype instanciait `TwinNet()` deux fois de suite : les deux modèles ne
partaient donc ni des mêmes poids ni du même ordre de batches, et une part de
l'écart mesuré était du bruit d'initialisation. Corrigé, et vérifié de deux
façons : un test unitaire sur l'identité des poids initiaux, et un contrôle
**bloquant** en phase 3 qui relit le CSV de la phase 2 et lève une
`AssertionError` si λ = 0 ne reproduit pas la baseline à 1e-12 près. Écart
mesuré : **0.000e+00** sur 20 graines.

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

Ajustement d'une loi de puissance sur le régime asymptotique (n ≥ 512),
bootstrap apparié :

| grandeur (RMSE delta) | estimation | IC 95 % |
|---|---|---|
| différence de pentes (twin − classique) | −0.088 | [−0.228 ; +0.175] |
| **rapport de précision** | **×2.18** | **[1.50 ; 2.52]** |
| gain horizontal en trajectoires | ×9.4 | [5.0 ; 254] |

L'IC de la différence de pentes contient zéro : **les deux modèles convergent à
la même vitesse**, le twin est simplement décalé. Gain constant d'un ordre de
grandeur, et non convergence plus rapide.

Le gain horizontal est à citer comme ordre de grandeur seulement : il vaut
`exp(−écart_log / pente)` et la pente ajustée sur cinq points a un IC qui frôle
zéro, ce qui fait exploser la queue haute jusqu'à 254.

**Le facteur 100 à 1000 annoncé n'est pas reproduit.**

### Gamma négatif — critère d'utilisabilité

Un gamma négatif sur un call est une impossibilité financière : le prix est
convexe en S. Un desk rejette le modèle sur ce seul constat, quelle que soit sa
RMSE, parce qu'il prescrit de vendre du sous-jacent quand le marché monte.

À n = 16 384 : **twin 0 % avec IQR [0 ; 0] et γ_min = +0.0008 ; classique 12 %
avec IQR [1.5 % ; 13 %] et γ_min = −0.0031.**

Réserve importante : aucune des deux courbes n'est monotone, et le twin est
*pire* que le classique à n = 128 et 256. À ces tailles le réseau classique est
si sous-ajusté qu'il est quasi affine — son gamma est proche de zéro **par
défaut d'apprentissage**, pas par correction. La métrique n'est interprétable
que dans le régime convergé.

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

| fréquence | analytique (plancher) | classique | twin |
|---|---|---|---|
| 12 | σ 1.922 € · VaR99 5.400 € | ×1.09 | ×1.01 |
| 52 | σ 0.959 € · VaR99 2.661 € | ×1.37 | ×1.04 |
| 252 | σ 0.437 € · VaR99 1.118 € | **×2.37** | **×1.25** |

**Rebalancer plus souvent ne sauve pas un mauvais delta.** À basse fréquence
l'erreur de discrétisation écrase tout ; quand elle s'effondre, la qualité du
delta devient le facteur limitant.

En isolant la part imputable au modèle, `σ_imputable = √(σ_total² − σ_plancher²)` :

| fréquence | classique | twin | rapport (bootstrap apparié) |
|---|---|---|---|
| 12 | 0.814 € | 0.244 € | ×3.34 [1.83 ; 3.75] |
| 52 | 0.899 € | 0.288 € | ×3.12 [1.58 ; 3.93] |
| 252 | 0.939 € | 0.326 € | ×2.88 [1.47 ; 3.53] |

Cette quantité est **quasi constante d'une fréquence à l'autre**, ce qui valide
la décomposition par les données : c'est bien une propriété du modèle et non du
protocole de couverture.

### Phase 5 — montée en dimension

| régime | rapport de précision | IC 95 % |
|---|---|---|
| 1 dimension | ×2.18 | [1.50 ; 2.52] |
| cinq paramètres (S, K, T, r, σ) | ×1.24 | [0.99 ; 1.36] |
| — réseau élargi ×4 | ×1.29 | [1.18 ; 1.36] |
| panier de cinq actifs corrélés | ×1.30 | [1.26 ; 1.38] |
| — réseau élargi ×4 | ×1.37 | [1.30 ; 1.48] |

**L'hypothèse avancée en phase 2 est réfutée par la mesure.** J'avais expliqué
l'absence du facteur 100–1000 par un argument d'information (en dimension d, un
échantillon différentiel porte 1 + d nombres au lieu de 1, donc l'avantage
devrait croître avec d). Les intervalles excluent la valeur 1D **par le bas** :
le gain décroît.

Un contrôle de capacité écarte l'explication facile : le réseau était resté à
4 × 32 neurones depuis la phase 1, très surdimensionné en 1D mais possiblement
limitant en dimension 5 — auquel cas les deux modèles butteraient sur le même
plafond d'approximation et le rapport se comprimerait mécaniquement. À 128
neurones les rapports montent à peine et restent loin de 2.18. **La décroissance
n'est pas un artefact de capacité.**

La référence Monte Carlo du panier (400 000 trajectoires par point de test) a une
erreur-type médiane de **0.018 €**, très en dessous des RMSE mesurées (0.26 à
3.4 €) : elle ne noie pas le signal.

---

## 6. Erreurs commises et corrigées

Elles figurent ici parce qu'elles sont le meilleur angle de relecture.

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

**7. Une surinterprétation du plancher statistique.** Le script concluait « le
moyennage a épuisé la part optimisable » sur la foi d'un IC contenant −0.5. Cet
IC contient aussi −0.1 et −0.9 : le test n'a aucune puissance. Ne pas pouvoir
exclure le plancher n'est pas l'avoir établi.

**8. Un point aberrant qui n'en était pas un.** À n = 2048 en dimension 5, le run
nominal donnait le twin *derrière* la baseline (×0.59). Avec le réseau élargi ce
point redevient ×1.30 : c'était une instabilité d'entraînement à 32 neurones. Sans
le contrôle de capacité, je l'aurais présenté comme un résultat.

---

## 7. Ce qui reste fragile

- **Le facteur 100 à 1000 n'est reproduit nulle part**, et la montée en dimension
  ne le fait pas apparaître. Notre dimension ne monte qu'à 5, alors que les
  chiffres de Huge & Savine portent sur des produits bien plus grands et
  path-dependent : rien ici ne dit ce qui se passe à d = 20.
- **Comparer un « rapport de précision » entre régimes** suppose que cette
  grandeur soit comparable d'un problème à l'autre. Les trois problèmes n'ont pas
  la même difficulté intrinsèque ; c'est une hypothèse de lecture, pas un fait.
- **Trois graines seulement en phase 5**, contre cinq en phase 2 et vingt en
  phase 3.
- **En dessous de n = 256, l'avantage du twin n'est pas établi** : les deux
  modèles échouent et les IQR se recouvrent.
- **Le plancher statistique du niveau n'est ni établi ni exclu** (pente −0.401,
  IC [−0.945 ; −0.103]).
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

---

## 9. Conclusion

| Question | Réponse mesurée |
|---|---|
| Le twin bat-il la baseline sur les Grecques ? | Oui, ×2.18 [1.50 ; 2.52] en 1D, ×1.3 en dimension 5 |
| Converge-t-il plus vite ? | Non — pentes indistinguables, gain constant |
| Le facteur 100 à 1000 est-il reproduit ? | Non, ni en 1D ni en dimension 5 |
| Le gain croît-il avec la dimension ? | Non — il décroît, y compris à capacité quadruplée |
| λ demande-t-il un réglage fin ? | Non — insensible sur trois ordres de grandeur dès λ ≳ 0.5 |
| Les Grecques sont-elles exploitables ? | Oui : 0 % de gamma négatif contre 12 % |
| Cela change-t-il quelque chose en couverture ? | Oui : erreur imputable au modèle ÷3, VaR 99 % 1.37 € contre 2.42 € |

**Le résultat le plus solide de cette partie n'est pas l'efficacité de données —
c'est la qualité des Grecques et sa traduction en couverture.** C'est aussi le
seul test qu'un desk reconnaîtrait.

---

## 10. Reproductibilité

Tout est déterministe depuis la graine unique du `config.yaml`, propagée à
`random`, `numpy` et `torch`, avec des flux aléatoires séparés pour les données
et pour l'initialisation des poids. Aucun nombre magique n'existe hors du YAML.

```bash
pip install -r requirements.txt
python -m pytest tests/ -v -s                      #  32 s — 16 portes
python experiences/exp1_efficacite_donnees.py      # 1218 s
python experiences/analyse_exp1.py
python experiences/exp2_etude_lambda.py            # 1675 s
python experiences/analyse_exp2.py
python experiences/exp3_pnl_couverture.py          #  179 s
python experiences/analyse_exp3.py
python experiences/exp4_dimension.py               #  377 s
python experiences/controle_capacite.py            #  775 s
python experiences/analyse_exp4.py
python experiences/exporter_dataset.py             # jeu de données pour le groupe
```

Deux fichiers ne sont pas versionnés parce qu'ils pèsent 15 Mo et se
reconstruisent à l'identique : `dataset_partie3_trajectoires.csv` et
`exp3_pnl_brut.csv`. Les CSV de synthèse et les figures, eux, sont dans le dépôt.
