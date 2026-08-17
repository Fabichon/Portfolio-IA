# Les données du groupe — une page pour démarrer

Franck, partie 3. Si vous ne lisez qu'un fichier, c'est celui-là.
Le détail complet est dans `PROTOCOLE_DONNEES.md`, mais vous n'en avez pas besoin
pour commencer.

---

## 1. Ce qu'il y a dans l'archive

| fichier | à quoi ça sert |
|---|---|
| `donnees_communes.db` | les données, en SQLite — deux tables |
| `donnees_communes_options_aleatoires.csv` | les mêmes données, en CSV |
| `donnees_communes_options_fixes.csv` | idem, table à paramètres fixes |
| `prise_en_main.py` | **lancez ça en premier** : ça lit les données et ça sort un score |
| `generateur_crank_nicolson.py` | le script qui a produit tout ça |
| `verifier_accord.py` | le test qui vérifie que nos trois méthodes sont d'accord |
| `PROTOCOLE_DONNEES.md` | le détail, si vous voulez creuser |

Les deux formats contiennent **exactement les mêmes chiffres**. Prenez celui qui
vous arrange : SQLite si vous aimez les requêtes, CSV si vous chargez avec pandas.

## 2. Démarrer en une commande

```bash
python prise_en_main.py
```

Ça affiche un point de repère chiffré :

```
degré 1 : RMSE test = 3.6838 €
degré 2 : RMSE test = 1.1338 €
```

C'est une régression polynomiale toute bête sur les cinq paramètres. **Si votre
modèle fait mieux que 1,13 €, il apprend quelque chose. Sinon, il y a un
problème.** C'est la référence la moins chère à battre.

## 3. Les colonnes

10 000 lignes par table, 20 colonnes. Lisez-les **par leur nom**, jamais par leur
position — le schéma a grossi depuis la première version.

**Les cinq entrées de votre modèle, et rien d'autre :**

```
s_0      le prix du sous-jacent aujourd'hui
k        le strike
t        la maturité, en années
r        le taux sans risque
sigma    la volatilité
```

**Ce que vous cherchez à prédire :**

```
prix_crank_nicolson    le prix calculé par le solveur (partie 1) — apprenez sur celui-là
prix_bs_exact          le prix exact par la formule fermée — mesurez contre celui-là
```

Apprendre directement sur `prix_bs_exact` n'aurait pas de sens : ce serait
court-circuiter la méthode qu'on évalue.

**Les six dérivées, si vous en avez besoin :** `delta`, `dV_dK`, `dV_dT`, `rho`,
`vega`, `gamma`. Elles sont exactes (formules fermées), elles ne sont pas
approchées.

**Découpe train/test :** la colonne `sous_ensemble` vaut `entrainement` (8 000
lignes) ou `test` (2 000). **Respectez-la telle quelle** — sinon nos trois
résultats ne sont plus comparables, et le tableau final de la partie 4 ne veut
plus rien dire.

> ⚠️ **N'utilisez PAS comme features** : `moneyness` (c'est juste `k / s_0`, donc
> redondant), et surtout `n_espace`, `m_temps`, `largeur_log`. Ces trois-là
> décrivent le solveur, pas l'option, et elles sont **constantes** sur tout le
> jeu. Les mettre en features rend la matrice de régression non inversible.
> `prise_en_main.py` vous le montre en clair à la section 3.

## 4. Le domaine — c'est le contrat du groupe

Tous les trois, on tire nos options ici, et nulle part ailleurs :

```
s_0        entre 50 et 150
k          = moneyness × s_0,  moneyness entre 0,7 et 1,3
t          entre 0,25 et 2 ans
r          entre 1 % et 8 %
sigma      entre 10 % et 80 %
```

Graine aléatoire : **42**. Relancer le générateur redonne le jeu à l'identique.

**Yannis** : tu n'as pas besoin des labels, mais tu as besoin du **même domaine**
et de la **même découpe test**. Sinon ta colonne du tableau final n'est pas
comparable aux nôtres. Prends au minimum les lignes `test`.

## 5. Ce que la partie 3 a trouvé

Le Differential Machine Learning consiste à entraîner un réseau non seulement sur
les prix, mais aussi sur leurs dérivées, calculées gratuitement par
différentiation automatique.

Trois chiffres :

- **×2,16** — le gain de précision en dimension 1, à budget de données égal
- **×5** — le facteur de réduction du nombre d'échantillons nécessaires pour une
  précision donnée
- le gain **augmente** avec la dimension, il ne diminue pas. Ce n'est pas la
  dimension qui compte, c'est la **redondance** de l'information portée par les
  dérivées.

## 6. Qui fait quoi

| | |
|---|---|
| **Jérémy** | Crank-Nicolson : l'EDP, le schéma, sa stabilité, le changement de variable, la validation contre la formule fermée. **C'est toi qui l'expliques dans le rapport.** |
| **Yannis** | PINN / deep hedging, sur le même domaine et la même grille de test |
| **Franck** | le protocole de données (domaine, graine, découpe, format, test d'accord) + la partie 3 |

## 7. Si quelque chose ne va pas

Avant de me le signaler, lancez ces deux commandes — elles disent si le problème
vient des données ou de votre code :

```bash
python generateur_crank_nicolson.py --porte-seulement
#   attendu : le call de référence vaut 10,4506 €

python verifier_accord.py
#   attendu : les trois méthodes d'accord à 0,01 € près
```

Si ces deux-là passent, les données sont bonnes.
