# Partie 3 — Differential Machine Learning

Franck Danielou — Master MACIA, CY Cergy Paris Université.

**Question traitée.** Si l'information différentielle est ce qui permet à un
modèle de capturer la non-linéarité du prix, que se passe-t-il quand on la
fournit directement comme label ?

**Méthode.** Huge & Savine (Danske Bank, 2020), *Differential Machine Learning*.
Le simulateur Monte Carlo étant différentiable, l'autodiff fournit pour chaque
trajectoire non seulement un payoff mais aussi ses dérivées pathwise. Chaque
échantillon porte donc un scalaire **et** un gradient. Architecture *twin
network*, loss composite :

```
L = MSE(V) + λ · MSE(∇V)
```

> **Par où commencer :** `SYNTHESE.md` — deux pages, la question et cinq
> chiffres.

| Document | Ce que c'est | Pour qui |
|---|---|---|
| `SYNTHESE.md` | deux pages : la question, la méthode, cinq chiffres | entrée par défaut |
| `RAPPORT_FINAL.md` | le rapport argumentatif — question, méthode, résultats, discussion, limites | **évaluation** |
| `presentation/soutenance.pdf` | le diaporama, 22 pages en 16:9 | **soutenance** |
| `presentation/soutenance.html` | le même, interactif (← → naviguer, `F` plein écran) | répétition |
| `README.md` | documentation d'usage, structure du code, résultats détaillés | reprise du code |
| `RAPPORT.md` | journal d'ingénierie chronologique, dont les 14 erreurs commises et corrigées | relecture critique |
| `../donnees_communes/PROTOCOLE_DONNEES.md` | le contrat de données du groupe : domaine, graine, découpe, format | **partie 0** |
| `resultats/LISEZ-MOI-dataset.md` | les jeux propres à la partie 3, et pourquoi ils sont bruités | Jérémy et Yannis |

```bash
python presentation/construire_autonome.py   # regénère le PDF et le HTML autonome
```

Le script produit deux formes distribuables du diaporama : `soutenance.pdf`
(la forme à rendre, et le filet de sécurité si le navigateur de la salle fait
des siennes) et `soutenance_autonome.html` — un fichier unique, figures
incluses, qui s'ouvre hors ligne sur une machine qui n'est pas la sienne.
`--sans-pdf` saute l'impression si aucun navigateur Chromium n'est installé.

## Installation et exécution

```bash
pip install -r requirements.txt
python -m pytest tests/ -v -s      # les portes de validation, à lancer en premier
```

## Structure

| Fichier | Rôle |
|---|---|
| `config.yaml` | tous les hyperparamètres — aucun nombre magique ailleurs |
| `src/config.py` | chargement du YAML, graines, appareil de calcul |
| `src/analytique.py` | formules fermées BS (prix, delta, vega, gamma) — vérité terrain **uniquement** |
| `src/simulateur.py` | Monte Carlo différentiable, dérivées pathwise par autodiff |
| `src/normalisation.py` | mise à l'échelle conjointe valeurs/gradients |
| `src/reseau.py` | `ReseauJumeau` — sert au twin **et** à la baseline |
| `src/entrainement.py` | boucle d'entraînement, loss composite |
| `src/evaluation.py` | métriques ; seul endroit où la formule fermée rencontre le modèle |
| `src/couverture.py` | couverture en delta discrète et PnL résiduel |
| `src/dimension.py` | cinq paramètres et panier corrélé (phase 5) |
| `src/figures.py` | génération des figures |
| `experiences/exp*.py` | les cinq expériences ; `analyse_exp*.py` relisent les CSV sans rien réentraîner |
| `experiences/controle_capacite.py` | contrôle du confondant « architecture » de la phase 5 |
| `experiences/exp5_correlation_panier.py` | balayage en ρ : la colinéarité des dérivées explique-t-elle la décroissance ? |
| `experiences/exporter_dataset.py` | export des jeux propres à la partie 3 — voir `resultats/LISEZ-MOI-dataset.md` |
| `../donnees_communes/` | socle commun aux trois parties : protocole, générateur Crank-Nicolson, test de conformité |
| `tests/test_validation.py` | les portes de validation |
| `resultats/` | figures et CSV, versionnés |

## Portes de validation

Cas de référence `S = K = 100`, `T = 1`, `r = 0.05`, `σ = 0.20`.
Aucune expérience ne doit être lancée si l'une de ces portes échoue.

| # | Vérification | Résultat |
|---|---|---|
| 1 | formules fermées : prix `10.4506 €`, delta `0.63683`, vega `37.52` | ✅ à `1e-4` |
| 2 | prix Monte Carlo → prix analytique sur 2 000 000 de trajectoires | ✅ `10.4479 €`, écart `0.26` erreur-type |
| 3 | delta pathwise moyen → `0.63683` | ✅ `0.63693`, écart `0.23` erreur-type |
| 4 | autodiff = `e^(−rT)·1_{S_T>K}·S_T/S₀`, trajectoire par trajectoire | ✅ écart max `4.4e-16` |
| 4 bis | idem en float32, la précision réellement utilisée | ✅ écart max `2.4e-07` |
| 5 | gradient du réseau = quotient différentiel centré sur ses sorties | ✅ écart max `4.6e-10` |
| 5 bis | `create_graph=True` : la loss sur ∇V atteint bien les poids | ✅ contre-épreuve incluse |
| 6a | double autodiff sur le prix BS = `Γ = φ(d₁)/(S·σ·√T)` | ✅ écart max `3.9e-17` |
| 6b | gamma du réseau = quotient différentiel sur son propre delta | ✅ écart max `2.6e-10` |
| 7 | dérivée pathwise en maturité → `∂V/∂T` analytique | ✅ `6.4127` vs `6.4140`, `0.20` erreur-type |
| 8 | moteur de couverture : PnL moyen nul, écart-type en `1/√n_pas` | ✅ rapports `1.95` et `1.99` (attendu `2`) |
| 9 | les **cinq** dérivées pathwise → les cinq Grecques fermées | ✅ `0.20` à `0.37` erreur-type |
| 10 | panier à ρ = 1 → redonne exactement le call vanille | ✅ `10.4604 €` vs `10.4506 €`, somme des deltas = N(d₁) |
| 10 bis | delta pathwise du panier = `wᵢ·e^(−rT)·1_{A>K}·Sᵢ(T)/Sᵢ(0)` | ✅ écart max `1.1e-16` |

Deux tests complémentaires garantissent les contraintes architecturales : le
refus explicite d'une activation `relu`, et l'identité des poids initiaux entre
la baseline et le twin network.

## Choix méthodologiques et où les lire dans le code

| Point à défendre | Fichier |
|---|---|
| pourquoi les labels sont volontairement bruités | `src/simulateur.py`, en-tête, idée 1 |
| ce qu'est une dérivée pathwise, pourquoi on ne la code pas | `src/simulateur.py`, en-tête idée 2 et `deriver_pathwise` |
| pourquoi ReLU casserait la méthode | `src/reseau.py`, `ACTIVATIONS_LISSES` et le `ValueError` |
| ce que fait `create_graph=True` | `src/reseau.py`, `ReseauJumeau.forward` ; contre-épreuve en porte 5 bis |
| pourquoi la normalisation conditionne λ | `src/normalisation.py`, en-tête |
| pourquoi le graphe du delta compte plus que celui du prix | figure à trois panneaux, panneau 2 ; `fraction_gamma_negatif` |
| pourquoi λ n'a pas besoin d'être réglé finement | phase 3, saturation dès λ ≈ 0.5 |
| pourquoi passer en dimension ne change pas la méthode | `src/dimension.py`, `echantillonner_parametres` |

## Écarts assumés par rapport au prototype `differential_ml.py`

Le prototype reste la référence méthodologique. Quatre corrections :

1. **Initialisation partagée.** Le prototype instanciait `TwinNet()` deux fois
   de suite : baseline et twin ne partaient pas des mêmes poids ni du même
   ordre de batches, si bien qu'une part de l'écart mesuré était du bruit
   d'initialisation. La graine est désormais refixée avant chaque construction
   (`entrainement.entrainer`), et un test le vérifie.
2. **Portabilité GPU.** `torch.exp(torch.tensor(-r*T))` créait un scalaire sur
   CPU, incompatible avec des tenseurs sur GPU.
3. **Validation du simulateur.** Le prototype approchait le spot de référence
   par un intervalle `[99.999, 100.001]` et n'affichait aucune erreur-type. Le
   spot est maintenant fixé exactement à 100 et le critère des 2 erreurs-types
   est calculé explicitement.
4. **Double précision pour les portes 4 et 5.** Un quotient différentiel centré
   en float32 plafonne autour de `1e-3` d'erreur d'arrondi : la tolérance de
   `1e-4` demandée serait inatteignable pour des raisons numériques et non
   méthodologiques. La porte 4 bis vérifie séparément que le pipeline de
   production, lui, tient bien `1e-5` en float32.

## Règle de lecture des résultats

Deux familles de métriques, à ne jamais mettre en regard l'une de l'autre.

**Performance** — `rmse_prix`, `rmse_delta`, `rmse_gamma`,
`fraction_gamma_negatif`, `gamma_min`. Ce sont elles qui vont dans les tableaux
et les courbes de résultats.

**Diagnostic** — les colonnes suffixées `_diagnostic_oracle` (`biais_prix`,
`rmse_prix_forme`). Elles retirent un décalage estimé **sur la grille de test**,
donc à partir de la vérité terrain : ce sont des RMSE corrigées par un oracle.
Elles éclairent le mécanisme mais ne mesurent pas une performance atteignable.

Enfin, **aucun écart n'est commenté sans son intervalle de confiance**. Les
comparaisons passent par un bootstrap à 10 000 tirages sur les graines
appariées, et une prédiction dont l'intervalle contient la valeur neutre est
déclarée *non concluante*, jamais vérifiée.

**Deux garde-fous sur le bootstrap lui-même**, appris à nos dépens (RAPPORT §6,
points 9 et 11) :

1. *Le nombre de graines conditionne la couverture de l'intervalle.* Un bootstrap
   sur 3 graines ne peut tirer que 10 multi-ensembles distincts : ses percentiles
   valent en pratique le minimum et le maximum observés, et l'« IC 95 % » n'en est
   pas un. Un intervalle qui rétrécit quand on réduit le nombre de graines est le
   signe d'une sous-couverture, pas d'une mesure plus précise. Chaque tableau
   affiche donc le nombre de graines à côté de ses intervalles.
2. *Rééchantillonner les graines ne suffit pas quand la grandeur est mal
   conditionnée.* `√(σ_total² − σ_plancher²)` amplifie le bruit relatif d'un
   facteur `(σ_total/σ_imputable)²` ; il faut alors rééchantillonner aussi la
   source de bruit sous-jacente — ici les trajectoires, en variables aléatoires
   communes pour préserver l'appariement (`analyse_exp3.bootstrap_impute`).

## Phase 2 — Expérience 1 : efficacité de données

`python experiences/exp1_efficacite_donnees.py` (4467 s, 20 graines, 420 entraînements).
Sorties : `resultats/exp1_efficacite_donnees.csv`, `.png`, `exp1_trois_panneaux.png`.

### Protocole

`n` est le **budget total de trajectoires simulées**, validation comprise
(80 / 20). Les deux modèles voient le même jeu, partent des mêmes poids,
reçoivent les batches dans le même ordre, et sont sélectionnés par le même
critère de validation. Seul λ diffère. Le budget de calcul est décidé par arrêt
anticipé et compté **en pas de gradient**, jamais en époques : à budget d'époques
fixé, n = 64 recevrait 1 pas par époque contre 52 pour n = 16384, soit un budget
50 fois moindre — exactement le confondant qu'on cherche à écarter.

### Résultats (médiane [Q1 ; Q3] sur 20 graines)

| n | RMSE delta classique | RMSE delta twin | Γ<0 classique | Γ<0 twin |
|---|---|---|---|---|
| 64 | 0.2618 [0.2237 ; 0.3681] | 0.1472 [0.1171 ; 0.2636] | 22.0 % | 14.3 % |
| 128 | 0.2515 [0.1857 ; 0.2819] | 0.1648 [0.1157 ; 0.2334] | 11.3 % | 22.8 % |
| 256 | 0.2084 [0.1282 ; 0.2773] | 0.1008 [0.0713 ; 0.1439] | 10.8 % | 19.3 % |
| 512 | 0.1125 [0.0940 ; 0.1356] | 0.0527 [0.0369 ; 0.0779] | 20.3 % | 3.5 % |
| 1024 | 0.0672 [0.0451 ; 0.0859] | 0.0367 [0.0304 ; 0.0460] | 22.0 % | 2.8 % |
| 2048 | 0.0561 [0.0461 ; 0.0718] | 0.0275 [0.0175 ; 0.0354] | 15.0 % | **0.0 %** |
| 4096 | 0.0494 [0.0420 ; 0.0555] | 0.0186 [0.0139 ; 0.0298] | 8.8 % | 0.5 % |
| 16384 | 0.0225 [0.0188 ; 0.0310] | **0.0100** [0.0084 ; 0.0115] | 3.3 % | **0.0 %** |

### L'écart de précision, mesuré correctement

Ajustement d'une loi de puissance `RMSE = C·n^p` sur le seul régime asymptotique
(n ≥ 512), bootstrap à 10 000 tirages sur les graines appariées :

| grandeur (RMSE delta) | estimation | IC 95 % |
|---|---|---|
| pente classique | −0.429 | [−0.495 ; −0.345] |
| pente twin | −0.487 | [−0.559 ; −0.404] |
| **différence de pentes** | −0.058 | **[−0.166 ; +0.043]** |
| **rapport de précision** | **2.16** | **[1.93 ; 2.42]** |
| gain horizontal en trajectoires | 5.4 | [4.04 ; 7.78] |

Les deux autres métriques de performance, sur le même régime et la même méthode :

| grandeur | rapport de précision | IC 95 % |
|---|---|---|
| RMSE gamma (**jamais supervisée**, cf. plus bas) | ×2.43 | [2.09 ; 2.82] |
| RMSE prix | ×1.47 | [1.30 ; 1.67] |

**Le chiffre à défendre est le rapport de précision : 2.16, IC [1.93 ; 2.42].**
L'IC de la différence de pentes contient zéro : les deux modèles convergent à la
même vitesse, le twin est simplement décalé — *gain constant d'un ordre de
grandeur*, et non convergence plus rapide. C'est exactement la revendication de
Huge & Savine et elle suffit.

Le gain horizontal en découle sous hypothèse de pente commune. À 5 graines son
intervalle n'était pas exploitable — il vaut `exp(−écart_log / pente)`, la pente
frôlait zéro et la queue haute explosait jusqu'à 254. À 20 graines les pentes
sont nettes et il vaut **×5.4 [4.0 ; 7.8]** : à qualité de delta égale, le réseau
classique demande environ cinq fois plus de trajectoires. C'est devenu une
mesure.

> Piège évité : chercher le premier budget tabulé où le classique passe sous le
> twin donne un chiffre faux. Sur une grille en puissances de deux ce « premier
> budget » saute d'un facteur 2 à 8, et il est maximal là où la courbe classique
> fait un plateau — c'est-à-dire là où elle est le plus bruitée.

### Le gamma négatif, critère d'utilisabilité

Un gamma négatif sur un call est une impossibilité financière : le prix d'un
call est convexe en S. Un desk rejette le modèle sur ce seul constat, quelle que
soit la RMSE, parce qu'il prescrit de vendre du sous-jacent quand le marché
monte.

**Au plus gros budget (n = 16384) : le twin est à 0 % avec un IQR [0 ; 0] et
γ_min = +0.0018 ; le classique est à 3.3 % avec un IQR [0.4 % ; 12.3 %] et
γ_min = −0.0010.** La RMSE du gamma, elle, s'améliore d'un facteur
**×2.43 [2.09 ; 2.82]** sur le régime asymptotique.

> Ce chiffre s'est **affaibli** en passant de 5 à 20 graines : j'annonçais
> « 0 % contre 12 % », la médiane du classique n'est plus que de 3.3 %. L'écart
> reste net (IQR du twin nul, quartile supérieur du classique à 12.3 %, et le twin
> est à 0 % de médiane dès n = 2048) mais « 12 % » était une médiane à cinq points.
> C'est le seul chiffre du travail que la relance ait dégradé.

Deux réserves qui interdisent d'en faire une courbe décroissante :

- **Aucune des deux courbes n'est monotone**, et le twin est *pire* que le
  classique à n = 128 et 256.
- À ces petites tailles, le réseau classique est si sous-ajusté qu'il est quasi
  affine : son gamma est proche de zéro **par défaut d'apprentissage**, pas par
  correction. « Γ<0 = 0 % » y signifie « le modèle n'a rien appris », pas « le
  modèle est sain ». La métrique n'est interprétable que dans le régime convergé.

#### Pourquoi c'est le résultat le plus fort de la phase 2

**Le gamma n'est jamais supervisé.** Les labels différentiels sont des dérivées
*premières* (`dYdX` = `∂Y/∂S₀` pathwise). Le gamma est une dérivée *seconde du
réseau lui-même*, calculée par double autodiff à l'évaluation seulement
(`entrainement.predire_gamma`) ; il n'entre dans aucune loss, à aucun moment, pour
aucun des deux modèles — `entrainement._perte_composite` ne voit que `y` et
`dydx`.

Contraindre l'ordre 1 **régularise donc la fonction entière**, y compris à des
ordres jamais supervisés : le terme différentiel ne corrige pas une sortie, il
restreint la classe de fonctions apprises. C'est ce qui distingue la méthode d'un
apprentissage multi-tâche ordinaire, où chaque tête n'améliore que sa propre
cible.

**Ne pas aller trop loin.** Le rapport du gamma (×2.43) dépasse celui du delta
(×2.16), et il serait tentant d'en conclure que la méthode aide *davantage* la
dérivée non supervisée. Les deux grandeurs venant des mêmes entraînements, on
peut les comparer en apparié : l'écart vaut **+0.272, IC [−0.113 ; +0.631]**,
donc **non distinguable**. Ce qui est établi, et qui suffit, c'est que le gain
sur la dérivée seconde est du même ordre que sur la première.

*Question d'oral à préparer :* « pourquoi votre gamma s'améliore-t-il alors que
vous n'entraînez pas dessus ? »

### Trois réserves à énoncer

1. **Le facteur 100 à 1000 annoncé n'est pas reproduit en 1D.** Le gain mesuré
   est un rapport de précision de 2.16 [1.93 ; 2.42], soit ×5.4 [4.0 ; 7.8] en
   nombre de trajectoires. C'est cohérent : avec une seule variable d'entrée, un réseau
   classique interpole déjà correctement. Les ordres de grandeur de Huge &
   Savine viennent de problèmes à 7 dimensions et plus. C'est l'objet de la
   phase 5.
2. **En dessous de n = 256, les deux modèles échouent** et leurs intervalles
   inter-quartiles se recouvrent : l'avantage du twin n'est pas établi dans ce
   régime, et sur le gamma négatif il y est même *plus mauvais* que la baseline.
3. **Le plancher statistique du niveau est atteint** — conclusion devenue licite
   à 20 graines. Le biais résiduel décroît avec une pente de **−0.523, IC
   [−0.614 ; −0.378]** : l'intervalle contient le −0.5 attendu sous le plancher
   `σ_payoff/√n` et exclut désormais −0.25 comme −0.75. À 5 graines il valait
   −0.401 [−0.945 ; −0.103], donc « compatible avec −0.5 » ne voulait rien dire.
   Le moyennage a bien épuisé la part optimisable du niveau.

### Le contrôle qui répond à l'objection du budget de calcul

Un troisième run rejoue la baseline **sans arrêt anticipé**, au plafond de
30 000 pas. Sur 20 graines, il retourne **exactement le même modèle** que la
version arrêtée tôt dans 20/20 cas jusqu'à n = 512, 19/20 à n = 1024 et 2048,
18/20 à n = 4096 et 15/20 à n = 16384 : le meilleur point de contrôle en
validation ne bouge pas si l'on entraîne 2 à 4 fois plus longtemps. Au plus gros
budget, l'effet sur la médiane est marginal et va dans le sens *défavorable* au
twin (0.0219 au budget maximal contre 0.0225 avec arrêt anticipé, à comparer aux
0.0100 du twin).

Le twin ne gagne donc pas parce qu'il s'entraînerait plus longtemps. Il consomme
bien plus de pas que la baseline (×1.09 à ×1.41 selon le budget), mais celle-ci
ne tire rien du supplément qu'on lui offre.

## Deux enseignements méthodologiques de la phase 2

Ils ont demandé une correction du protocole et méritent d'être défendus à l'oral.

**1. L'erreur de prix du twin est un décalage vertical, pas une erreur de forme.**
Mesuré époque par époque : `RMSE prix ≈ |biais prix|`, la courbe entière flottant
entre −1.5 € et +2.5 € pendant que la RMSE delta restait à 0.013. Le terme
différentiel contraint la pente ∂V/∂S ; la constante d'intégration n'est vue que
par le terme de valeur, noyé dans le bruit des payoffs, et exécute une marche
aléatoire de pas proportionnel au learning rate. Cette marche étant **non
biaisée**, on l'estime en moyennant les poids (Polyak-Ruppert, EMA de fenêtre
1000 pas). C'est pourquoi les métriques rapportent `rmse_prix`, `biais_prix` et
`rmse_prix_forme` séparément.

**2. Un critère d'arrêt fondé sur le seul prix est trop peu puissant.** À
n = 1024 (205 points de validation), la baseline surveillée sur `MSE(V)` seule
s'est vu attribuer son **pire** point de contrôle : l'écart de qualité réel est
noyé sous l'erreur d'échantillonnage du plancher de bruit des payoffs. Le critère
de sélection est donc la loss composite, **identique pour les deux modèles**. Il
donne à la baseline une information qu'elle n'utilise pas pour s'entraîner, ce
qui rend la comparaison conservatrice.

## Phase 3 — Expérience 2 : l'effet de λ

`python experiences/exp2_etude_lambda.py` puis `analyse_exp2.py`.
Budget fixé à 1024 trajectoires, λ ∈ {0, 0.1, 0.5, 1, 2, 5, 10, 100, 1000},
**20 graines**. Les valeurs 100 et 1000 ont été ajoutées au balayage demandé
parce que sur [0, 10] la dégradation attendue à grand λ n'apparaissait pas.

Le nombre de graines est passé de 5 à 20 après un premier run : à 5 graines,
aucun effet n'atteignait la significativité hormis l'effondrement du gamma. Les
tendances étaient nettes sur les médianes et tous les intervalles de confiance
contenaient la valeur neutre — c'est-à-dire qu'on ne pouvait rien conclure. Le
balayage étant à budget de trajectoires fixé, les graines ne coûtent que du
calcul.

### Les quatre prédictions, posées avant de voir les résultats

| # | prédiction | effet mesuré (IC 95 %) | verdict |
|---|---|---|---|
| P1 | `biais_prix` **se dégrade** quand λ augmente | λ=0→10 : ×0.82 [0.54 ; 1.43]<br>λ=10→1000 : ×1.35 [0.89 ; 2.66] | **non concluante** |
| P2 | `rmse_prix_forme` stable ou meilleure | λ=0→1000 : ×0.70 [0.53 ; 1.14] | stabilité compatible |
| P3 | `rmse_delta` s'améliore puis plafonne | amélioration ×0.55 [0.43 ; **0.78**]<br>plateau ×1.03 [0.80 ; 1.12] | **VÉRIFIÉE** |
| P4 | `fraction_gamma_negatif` s'effondre | λ=0→1000 : −0.195 [−0.265 ; **−0.083**]<br>22.0 % → 0.0 % | **VÉRIFIÉE** |

### Ce que la phase 3 établit — et ce qu'elle infirme

**P3 et P4 sont vérifiées.** La RMSE delta chute de 45 % entre λ = 0 et λ = 1,
puis ne bouge plus. La fraction de gamma négatif passe de 22 % à 0 %.

**Le diagnostic de la phase 2 n'est PAS corroboré.** Il prédisait que le niveau
du prix se dégraderait à mesure que λ augmente, le terme de valeur pesant de
moins en moins. Les médianes dessinent bien une courbe en U — minimum à λ = 1
(0.379 €), remontée à 0.572 € à λ = 1000 — mais **aucune comparaison n'est
significative**. Le diagnostic du décalage vertical conserve donc le statut
d'explication plausible ; il ne devient pas une prédiction vérifiée. C'est à
énoncer tel quel à la soutenance.

**L'hypothèse secondaire est écartée.** On attendait que le gamma continue de
s'assainir après que le delta a cessé de progresser — λ achèterait de la
cohérence financière après avoir cessé d'acheter de la précision. Testé
explicitement : au-delà de λ = 1, ni le gamma (−0.0225 [−0.0575 ; +0.0325]) ni
le delta (+0.0011 [−0.0103 ; +0.0057]) ne bougent significativement. **Les deux
saturent ensemble**, autour de λ ≈ 0.5 à 1.

**L'arbitrage du cadrage n'est pas observé.** « λ → ∞ ignore le prix » : même à
λ = 1000, où le terme de valeur pèse un millième, la RMSE prix ne passe que de
0.898 € à 0.888 €. La normalisation rend les deux termes d'ordre 1 et la
sélection du point de contrôle se fait sur la loss composite ; il faudrait un λ
bien plus extrême, ou retirer la sélection, pour voir le niveau décrocher.

### Le résultat pratique

**La méthode est insensible à λ sur trois ordres de grandeur, dès lors que
λ ≳ 0.5.** Il n'y a pas de réglage fin à faire : le λ = 1 du prototype est aussi
bon que n'importe quel autre choix dans [0.5, 1000]. Ce qui compte est de
*mettre* un terme différentiel, pas de le doser.

### Contrôle de reproductibilité

λ = 0 doit reproduire exactement la baseline de l'expérience 1. Le contrôle est
automatique et **bloquant** (`controler_lambda_zero`, `AssertionError` au-delà de
1e-12) : **écart mesuré 0.000e+00** sur les 20 graines. Les deux chemins
d'entraînement sont bien un seul et même code.

## Phase 4 — Expérience 3 : PnL de couverture (le test métier)

`python experiences/exp3_pnl_couverture.py` puis `analyse_exp3.py` (179 s).
Vendre un call, se couvrir en delta sur [0, T], mesurer le PnL résiduel sur
10 000 trajectoires, à 12, 52 et 252 rebalancements.

### Ce qui change : le modèle prend deux entrées

Couvrir réclame Δ(S_t, T−t) à chaque date de rebalancement — un réseau fonction
du seul spot, à maturité figée, ne peut pas la fournir. Le modèle prend donc
(S₀, τ) et l'autodiff rend **deux** dérivées pathwise par trajectoire au lieu
d'une. La méthode ne change pas d'une ligne : c'est exactement ce qui la rend
transposable, et c'est le premier pas vers la phase 5.

τ est échantillonné sur [1/252, 1] — strictement positif, parce que la diffusion
fait intervenir √τ dont la dérivée explose en 0, et parce qu'à l'approche de
l'échéance le delta tend vers une fonction en escalier qu'un réseau lisse ne peut
que lisser. C'est une limite de la méthode, et elle se lit dans les résultats :
la RMSE du delta à τ = 1/252 vaut 0.065 à 0.13 selon la graine, contre 0.006 à
0.02 aux maturités longues.

### Le protocole, et les deux contraintes qui le rendent interprétable

1. **Variables aléatoires communes.** Les trois stratégies sont appliquées aux
   mêmes trajectoires — elles-mêmes extraites d'une trajectoire fine de pas
   ppcm(12, 52, 252) = 3276, si bien que changer de fréquence ne change QUE la
   fréquence.
2. **Même prix de vente.** Le call est vendu à 10.4506 € (prix analytique) dans
   les trois cas. Sinon le PnL mélangerait erreur de pricing et erreur de
   couverture.

La stratégie « delta analytique » n'est pas un concurrent : c'est le **plancher**
de discrétisation, celui qu'un modèle parfait subirait quand même.

### Résultats (médiane [Q1 ; Q3] sur 5 graines d'entraînement, 10 000 trajectoires)

Les deux rapports au plancher sont donnés **séparément**. Un multiplicateur
unique serait ambigu : celui de l'écart-type ne s'applique pas à la VaR, les deux
distributions n'ayant pas la même forme.

| fréquence | stratégie | écart-type du PnL (€) | VaR 99 % (€) | ×σ | ×VaR99 |
|---|---|---|---|---|---|
| 12 | analytique | 1.922 | 5.400 | ×1.00 | ×1.00 |
| 12 | classique | 2.087 [1.998 ; 2.129] | 5.758 | ×1.09 | ×1.07 |
| 12 | **twin** | **1.937** [1.937 ; 1.940] | **5.444** | **×1.01** | **×1.01** |
| 52 | analytique | 0.959 | 2.661 | ×1.00 | ×1.00 |
| 52 | classique | 1.315 [1.173 ; 1.412] | 3.420 | ×1.37 | ×1.29 |
| 52 | **twin** | **1.001** [0.998 ; 1.010] | **2.723** | **×1.04** | **×1.02** |
| 252 | analytique | 0.437 | 1.118 | ×1.00 | ×1.00 |
| 252 | classique | 1.036 [0.854 ; 1.142] | 2.423 | ×2.37 | ×2.17 |
| 252 | **twin** | **0.545** [0.544 ; 0.556] | **1.369** | **×1.25** | **×1.23** |

### Le résultat qui compte : rebalancer plus ne sauve pas un mauvais delta

À 12 rebalancements les trois stratégies se valent presque — l'erreur de
discrétisation (1.92 €) écrase tout le reste. À mesure qu'on rebalance plus, ce
plancher s'effondre (1.92 → 0.96 → 0.44 €) et **la qualité du delta devient le
facteur limitant**. Le réseau classique passe alors de ×1.09 à ×2.37 : à
252 rebalancements il annule plus de la moitié du bénéfice de la fréquence.

On le quantifie en isolant la part d'erreur imputable au modèle, les deux sources
étant indépendantes : `σ_imputable = √(σ_total² − σ_plancher²)`.

Cette soustraction est **mal conditionnée** quand les deux termes sont proches :
elle amplifie le bruit relatif d'un facteur `(σ_total/σ_imputable)²`. Le
bootstrap rééchantillonne donc les **trajectoires** (variables aléatoires
communes aux trois stratégies, pour que σ_plancher et σ_total soient recalculés
sur les mêmes chemins) *et* les graines d'entraînement.

| fréquence | amplification | classique | twin | rapport |
|---|---|---|---|---|
| 12 | ×6.6 | 0.815 € [0.430 ; 1.074] | 0.248 € [0.196 ; 0.363] | ×3.24 [1.77 ; 4.25] |
| 52 | ×2.1 | 0.900 € [0.498 ; 1.083] | 0.291 € [0.256 ; 0.337] | ×3.13 [1.58 ; 4.00] |
| 252 | ×1.2 | 0.939 € [0.552 ; 1.145] | 0.329 € [0.312 ; 0.376] | ×2.87 [1.47 ; 3.54] |

**L'erreur imputable au modèle est environ trois fois plus faible pour le twin,
et son intervalle de confiance exclut 1 aux trois fréquences.** Le rapport est
nettement mieux déterminé que chacun de ses deux termes : le bruit de trajectoire
se compense en partie entre numérateur et dénominateur, ce que seul
l'appariement permet.

Sur la dépendance à la fréquence, la formulation exacte est : **les intervalles
se recouvrent tous, il n'y a aucune différence détectable entre fréquences.**
C'est *compatible avec* — sans l'établir — une propriété du modèle indépendante
du protocole de couverture. Une absence de différence mesurable n'est pas une
constance démontrée, d'autant que le point à 12 rebalancements est justement le
moins bien déterminé (±40 %, contre ±32 % à 252).

### Ce qu'un desk retiendrait

À 252 rebalancements, piloter la couverture par le réseau classique multiplie la
**VaR 99 % par 2.2** (1.118 → 2.423 €) là où le twin la multiplie par 1.22
(→ 1.369 €). C'est la traduction financière directe des gammas négatifs de la
phase 2.

Réserve à énoncer : les deux réseaux restent au-dessus du plancher analytique.
Le twin ne rend pas la couverture parfaite, il en réduit la dégradation.

## Phase 5 — Expérience 4 : montée en dimension

`python experiences/exp4_dimension.py` (2815 s, 20 graines),
`controle_capacite.py` (10 graines, réseau élargi), puis `analyse_exp4.py`.
Le balayage de corrélation qui cherche à *expliquer* le résultat est dans
`exp5_correlation_panier.py` (4108 s) / `analyse_exp5.py`.

Deux régimes, tous deux en dimension 5 :

1. **Cinq paramètres** (S, K, T, r, σ) — la formule fermée reste disponible,
   donc la vérité terrain est exacte et les cinq dérivées pathwise sont
   validées une par une (porte 9).
2. **Panier de cinq sous-jacents corrélés** (ρ = 0.5, équipondéré) — il n'existe
   **aucune formule fermée** pour un panier arithmétique. La vérité terrain est
   un Monte Carlo de référence à 400 000 trajectoires par point de test, dont
   l'erreur-type médiane vaut **0.018 €**, très en dessous des RMSE mesurées
   (0.26 à 3.4 €) : elle ne noie pas le signal. C'est le régime où
   Crank-Nicolson, en O(N^d), ne tourne plus.

Le protocole d'entraînement est inchangé depuis la phase 2. Seule la dimension
des entrées change.

### L'hypothèse testée — et réfutée

La phase 2 n'avait pas reproduit le facteur 100 à 1000 annoncé par Huge &
Savine (rapport de précision mesuré : ×2.16). L'explication avancée était un
argument d'information : en dimension d, un échantillon différentiel porte
1 + d nombres au lieu de 1, donc l'avantage devrait **croître** avec d.

| régime | rapport de précision | IC 95 % | écart au 1D | graines |
|---|---|---|---|---|
| 1 dimension (spot seul) | ×2.16 | [1.93 ; 2.42] | — | 20 |
| cinq paramètres (d = 5) | ×1.69 | [1.55 ; 1.84] | +0.47 [+0.20 ; +0.77] | 20 |
| panier de cinq actifs (d = 5) | ×1.33 | [1.29 ; 1.39] | +0.82 [+0.59 ; +1.09] | 20 |

Le verdict compare les deux **distributions** bootstrap, et non l'intervalle d'un
régime à l'estimation ponctuelle de l'autre : la valeur 1D porte sa propre
incertitude, la traiter comme exacte surestimerait la significativité.

**Mais ces valeurs agrègent sur les budgets, et l'agrégation cache l'essentiel.**

| budget | 1 dimension | cinq paramètres | panier |
|---|---|---|---|
| 512 | ×2.16 [1.54 ; 2.72] | ×1.42 [1.12 ; 1.66] | ×1.31 [1.23 ; 1.37] |
| 2048 | ×2.08 [1.61 ; 2.98] | ×1.47 [1.31 ; 1.68] | ×1.28 [1.18 ; 1.38] |
| 8192 | — | **×2.00** [1.75 ; 2.26] | ×1.32 [1.25 ; 1.46] |
| 32768 | ×2.27 (n=16384) | **×1.95** [1.75 ; 2.31] | ×1.44 [1.30 ; 1.62] |

Le rapport **croît avec le budget** sur les cinq paramètres — +0.53 [+0.26 ; +0.91],
croissance établie — alors qu'il est plat sur le panier (+0.13 [−0.02 ; +0.32]) et
en 1D (+0.14 [−0.56 ; +1.00]). Et au plus gros budget, l'écart au régime 1D vaut
+0.32 [−0.27 ; +1.09] sur les cinq paramètres — **il contient zéro** — contre
+0.82 [+0.33 ; +1.58] sur le panier.

**Conclusion : la décroissance du régime à cinq paramètres est pré-asymptotique,
pas dimensionnelle.** Seul le panier décroît vraiment. Ce qui distingue les deux
n'est pas la dimension mais la **redondance des dérivées** : indépendantes d'un
côté, quasi colinéaires de l'autre.

> **Erreur d'analyse à signaler.** Cette lecture par budget n'avait pas été faite ;
> on ne regardait que la valeur agrégée, et on en concluait à une réfutation nette
> de l'hypothèse dimensionnelle. La tendance était **déjà présente dans les données
> antérieures** (+0.27 [+0.06 ; +0.49]) sur un autre domaine d'échantillonnage. Ce
> n'est pas un changement de résultat, c'est une erreur d'interprétation corrigée.

> Cette phase a d'abord été publiée sur **3 graines**, ce qui ne veut rien dire :
> un bootstrap sur 3 éléments ne tire que 10 multi-ensembles distincts, ses
> percentiles valent le minimum et le maximum observés. Relancée à 20 graines,
> l'intervalle des cinq paramètres est passé de `[0.99 ; 1.36]` — qui contenait 1,
> donc l'absence de tout gain — à `[1.22 ; 1.40]`. Celui du panier, lui, n'a
> presque pas bougé : les trois graines étaient tombées juste, par chance.
> Voir RAPPORT §6, point 9.

### Le contrôle qui écarte l'explication facile

Le réseau était resté à 4 × 32 neurones depuis la phase 1 — très surdimensionné
pour une fonction lisse d'une variable, possiblement limitant pour une surface à
cinq entrées. Si les deux modèles butaient sur le même plafond d'approximation,
leurs erreurs se rejoindraient quelle que soit la qualité des labels et le
rapport se comprimerait mécaniquement : on mesurerait une limite d'architecture
en croyant mesurer une propriété de la méthode.

`controle_capacite.py` rejoue la phase à 128 neurones par couche — ×4 en largeur,
**×16 en poids par couche cachée** — tout le reste identique. 10 graines : le run
coûte environ quatre fois plus cher (7 h 36).

| régime | nominal (32 neurones, 20 graines) | élargi (128 neurones, 10 graines) |
|---|---|---|
| cinq paramètres | ×1.69 [1.55 ; 1.84] | ×1.54 [1.44 ; 1.70] |
| panier | ×1.33 [1.29 ; 1.39] | ×1.38 [1.28 ; 1.51] |

Les valeurs agrégées ne remontent pas et l'écart au régime 1D reste positif.
**Rien de ce qui est décrit ci-dessus n'est un artefact de capacité.** Les 160
entraînements se sont tous arrêtés par la validation.

Le contrôle **réplique aussi la croissance avec le budget** sur les cinq
paramètres : +0.63 [+0.29 ; +0.99], avec d'autres graines et une autre
architecture. C'est la seconde mesure indépendante de cet effet.

> **Ce que le contrôle ne prouvait pas.** À n = 2048 sur les cinq paramètres, le
> run nominal à 3 graines donnait ×0.59 — le twin *derrière* la baseline — et le
> réseau élargi ramenait ce point à ×1.30. J'en avais conclu à une instabilité
> d'entraînement à 32 neurones. À 20 graines, le point nominal vaut ×1.23 sans
> qu'on touche à l'architecture : les trois graines d'origine donnaient 0.49, 1.03
> et 1.10, et une seule tirait la médiane. Le contrôle changeait deux choses à la
> fois. Ce qui reste vrai : **5 graines sur 20 voient encore le twin perdre à ce
> budget** — dispersion réelle, invisible sur une médiane à trois points.

### Pourquoi le gain décroît-il ? Le balayage de corrélation

Écarter l'explication par la capacité ne l'explique pas pour autant.
`exp5_correlation_panier.py` teste une hypothèse précise.

**L'argument.** Le comptage qui fonde la méthode — un échantillon différentiel
porte 1 + d nombres au lieu de 1 — suppose que les d dérivées apportent d
informations *distinctes*. Or sur un panier équipondéré,
`∂Y/∂Sᵢ(0) = e^(−rT)·1_{A(T)>K}·Sᵢ(T)/(d·Sᵢ(0))` : les cinq composantes partagent
le même indicateur, et si les actifs sont corrélés, des rapports `Sᵢ(T)/Sᵢ(0)`
très semblables. Le gradient pointe presque toujours dans la même direction et le
contenu informationnel effectif d'un échantillon est bien inférieur à 1 + d.

**Prédiction posée avant de regarder :** le rapport doit *croître* quand ρ décroît.

| ρ | rapport de précision (20 graines) |
|---|---|
| 0.00 | ×1.41 [1.34 ; 1.49] |
| 0.50 | ×1.33 [1.29 ; 1.39] |
| 0.90 | ×1.25 [1.17 ; 1.33] |

Différence appariée `rapport(ρ=0) − rapport(ρ=0.9)` : **+0.164 [+0.053 ; +0.275]**,
l'intervalle exclut zéro. Les graines sont appariées entre corrélations — à graine
fixée les spots et les Z sont identiques, seule la matrice de Cholesky change.
**L'hypothèse est corroborée.**

**Elle n'explique pas tout, mais elle explique le bon régime.** Même décorrélé, le
panier plafonne à ×1.41. En log, la corrélation rend compte de **23 % de l'écart,
IC [8 % ; 37 %]**. Ce qui la renforce n'est pas ce chiffre mais le contraste entre
les deux régimes : le seul des deux qui décroît durablement est celui dont les
dérivées sont redondantes.

*Réserve :* ρ change aussi la difficulté du problème (les RMSE des deux modèles
montent avec ρ). Le rapport compare deux modèles sur le même problème, ce qui
neutralise l'essentiel de cet effet, mais pas par construction.

### Ce que ce résultat dit, et ce qu'il ne dit pas

**Il ne dit pas que la méthode ne sert à rien.** Le twin network gagne dans les
deux régimes, à presque tous les budgets, et son avantage est significatif
(les IC excluent 1 partout). Sur le panier — le régime le plus réaliste, celui
sans formule fermée — le gain est de ×1.33, et les courbes ne se croisent jamais.

**Il dit que la montée en dimension ne reproduit pas l'effet annoncé, et que ce
qui gouverne le gain n'est pas la dimension.** Quatre réserves :

1. **La dimension ne monte qu'à 5.** Les ordres de grandeur de Huge & Savine
   portent sur des produits en dimension bien supérieure et path-dependent.
   Rien ici ne dit ce qui se passe à d = 20.
2. **La lecture par la redondance des dérivées n'est pas démontrée.** Trois
   mesures concordent — croissance avec le budget sur les paramètres
   indépendants, absence de croissance sur le panier, sens du balayage en ρ —
   mais aucune ne mesure directement le rang effectif du gradient. Le faire est
   possible sans réentraîner : c'est la suite naturelle du travail.
3. **Comparer un « rapport de précision » entre régimes** suppose que cette
   grandeur soit comparable d'un problème à l'autre. Les trois problèmes n'ont
   pas la même difficulté intrinsèque ; c'est une hypothèse de lecture, pas un
   fait.
4. **Le régime à cinq paramètres n'est convergé qu'aux deux plus gros budgets**,
   et l'intervalle [−0.27 ; +1.09] reste large. Un budget de plus l'aurait
   resserré.

## Synthèse des cinq phases

| Question | Réponse mesurée |
|---|---|
| Le twin bat-il la baseline sur les Grecques ? | Oui, ×2.16 [1.93 ; 2.42] en 1D, ×1.69 et ×1.33 en dimension 5 |
| Converge-t-il plus vite ? | Non — pentes indistinguables ; gain constant de ×5.4 [4.0 ; 7.8] en trajectoires |
| Le facteur 100 à 1000 est-il reproduit ? | Non, ni en 1D ni en dimension 5 |
| Le gain décroît-il avec la dimension ? | Seulement quand les dérivées sont redondantes. Sur cinq paramètres indépendants, à budget convergé : +0.32 [−0.27 ; +1.09], indistinguable de la 1D |
| Et sur un panier corrélé ? | Là il décroît à tous les budgets : +0.82 [+0.33 ; +1.58] au plus gros |
| Pourquoi cette différence ? | Colinéarité des dérivées pathwise — corroborée par le balayage en ρ et par le contraste entre les deux régimes |
| λ demande-t-il un réglage fin ? | Non — insensible sur trois ordres de grandeur dès λ ≳ 0.5 |
| Les Grecques sont-elles exploitables ? | Oui : 0 % de gamma négatif, IQR [0 ; 0], contre 3.3 % [0.4 % ; 12.3 %] |
| **Le gamma s'améliore-t-il sans être supervisé ?** | **Oui — ×2.43 [2.09 ; 2.82], et il n'entre dans aucune loss** |
| Cela change-t-il quelque chose en couverture ? | Oui : erreur imputable au modèle ÷3, VaR 99 % 1.37 € contre 2.42 € |

**Le résultat le plus solide de la partie 3 n'est pas l'efficacité de données —
c'est la qualité des Grecques et sa traduction en couverture.** Et le plus
intéressant à défendre est que cette qualité s'étend à une dérivée qu'on
n'entraîne jamais.

## État d'avancement

- [x] **Phase 1 — socle** : modules + portes de validation (16 tests au vert)
- [x] **Phase 2 — expérience 1** : efficacité de données
- [x] **Phase 3 — expérience 2** : effet de λ
- [x] **Phase 4 — expérience 3** : PnL de couverture
- [x] **Phase 5 — expérience 4** : montée en dimension + contrôle de capacité
- [x] **Relecture externe** : phase 5 relancée à 20 graines, bootstrap de la
      phase 4 corrigé, balayage de corrélation ajouté (RAPPORT §6, points 9 à 12)
- [x] **Phase 2 relancée à 20 graines** : le gain horizontal devient citable
      (×5.4 [4.0 ; 7.8]), le plancher statistique du niveau devient établi, et
      l'écart dimensionnel passe de [+0.16 ; +1.19] à [+0.59 ; +1.09]
- [ ] Phase 4 à plus de 5 graines d'entraînement — c'est le maillon faible actuel
