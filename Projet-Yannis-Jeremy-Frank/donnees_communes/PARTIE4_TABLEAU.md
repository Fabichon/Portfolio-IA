# Le tableau final — à remplir avant la réunion, pas pendant

Trois méthodes, trois colonnes. Le tableau ne veut rien dire si les trois ne sont
pas mesurées **de la même façon, sur les mêmes lignes, contre la même vérité**.
D'où ce protocole : chacun produit sa ligne chez lui, et la réunion sert à
*discuter* les chiffres, pas à les fabriquer.

## Ce que chacun fait, chez lui, avant demain

**1.** Faire prédire son modèle sur les **2 000 lignes marquées `test`**, et écrire
un CSV :

```
id,prix_predit
3,12.4471
7,0.8832
```

Ajoutez `delta_predit` si votre méthode donne aussi le delta.

**2.** Lancer :

```bash
python mesurer_resultat.py mes_predictions.csv --nom "Régression degré 2"
```

Ça imprime votre ligne, déjà formatée. Vous n'avez qu'à la coller ci-dessous.

Si vous ne savez pas à quoi doit ressembler le CSV :
`python mesurer_resultat.py --exemple` en fabrique un.

**Le script refuse de mesurer** si vous avez prédit sur des lignes
d'entraînement, s'il manque des lignes de test, s'il y a des doublons ou des
`NaN`. Ce sont les quatre façons d'obtenir un chiffre d'apparence normale mais
faux — mieux vaut un refus qu'un tableau qu'on ne peut pas défendre.

---

## Le tableau

| méthode | RMSE prix (€) | IC 95 % | RMSE delta | erreur max (€) |
|---|---|---|---|---|
| *repère — régression degré 2* | *1.1338* | *[1.0691 ; 1.2032]* | *—* | *10.0139* |
| Crank-Nicolson + régression (Jérémy) | *1.1479 ?* | *manquant* | | |
| PINN / deep hedging (Yannis) | 0.0146 | [0.0140 ; 0.0151] | 0.0006 | 0.0551 |
| Differential ML (Franck) | *voir §« point à trancher »* | | | |

**État au 20 août.** Yannis a produit sa ligne avec `mesurer_resultat.py`, sur les
2 000 lignes `test` : elle est utilisable telle quelle.

La ligne de Jérémy est **en italique parce qu'elle n'est pas comparable**. Son
1,1479 € vient d'une validation croisée K-Fold sur l'ensemble du jeu, pas des
2 000 lignes `test`. Vérifié en reproduisant les deux protocoles sur le même
modèle (degré 2 complet, 21 termes) :

    découpe commune, contre prix_bs_exact    1.1338 €
    K-Fold 5 plis sur tout le jeu            1.1442 €

L'écart n'est pas dans son modèle, il est dans la façon de mesurer. Il lui suffit
de relancer `mesurer_resultat.py` sur les lignes `test` — cinq minutes.

La ligne en italique n'est pas un résultat, c'est le **plancher gratuit** : une
régression polynomiale de degré 2 sur les cinq paramètres. Toute méthode qui ne
fait pas mieux que 1,13 € doit être expliquée, pas présentée telle quelle.

## La règle de lecture, à appliquer sans exception

**Deux méthodes dont les intervalles de confiance se chevauchent ne sont pas
départageables.** Avec 2 000 lignes de test, le RMSE n'est connu qu'à ±6 % près.

Si Jérémy sort 1,08 et Yannis 1,13, l'écart est dans le bruit : on écrit
« indistinguables », on ne classe pas. Écrire un classement que la mesure ne
porte pas est exactement le genre de chose qu'un jury va chercher.

**Une seconde source d'incertitude, soulevée par Yannis et qui manquait ici.**
Un réseau part d'une initialisation aléatoire. Yannis mesure un facteur ~2 entre
ses graines 42, 43 et 44 — bien plus large que les ±6 % du bootstrap, qui ne
mesure que le tirage du jeu de test. Ça concerne Yannis et Franck, pas Jérémy
dont la régression est déterministe. Conséquence : pour les deux réseaux, une
ligne du tableau devrait citer plusieurs graines, ou au minimum annoncer
laquelle. Yannis déclare la moins bonne de ses trois, ce qui est la convention
prudente.

Si deux résultats sont trop proches pour être départagés et que ça vous gêne :
on peut agrandir le jeu de **test** — et **personne n'a besoin de réentraîner**,
chacun réévalue son modèle déjà entraîné. 8 000 points de test divisent
l'incertitude par deux, pour une minute de calcul.

## Le point à trancher demain

Les trois parties ne répondent pas à la même question, et le tableau ne doit pas
faire croire le contraire :

- **Jérémy** et **Yannis** produisent un prix. Le RMSE ci-dessus les compare
  directement.
- **La partie 3** ne compare pas une méthode à une autre méthode : elle compare
  **un réseau entraîné avec les dérivées à exactement le même réseau entraîné
  sans**. Son résultat est un rapport (×2.16 sur le delta, ×5 en données), pas un
  RMSE sur ce jeu.

Deux façons honnêtes de le présenter, à choisir ensemble :

1. **Une ligne pour la partie 3 dans le tableau commun** — il faut alors que
   Franck fasse tourner son réseau sur les 2 000 lignes de test et produise son
   CSV comme les autres. C'est faisable, mais c'est un chiffre qui répond à une
   *autre* question que la sienne.
2. **Le tableau à deux méthodes, et la partie 3 présentée à part** — comme une
   étude d'ablation, ce qu'elle est réellement.

La seconde est plus juste. La première est plus lisible. À décider à trois, et à
assumer explicitement dans le rapport.

## Ce qu'il faut aussi corriger dans le rapport de groupe

- Le cadrage annonce « Differential ML : coût en données **très faible** ». La
  mesure donne **×5**, pas un ordre de grandeur. L'article annonçait 100 à 1000 ;
  nous ne le retrouvons pas, et c'est un résultat à énoncer, pas à cacher.
- Le cadrage prévoyait de figer le protocole de données **avant** de coder. Ça
  n'a pas été fait, et c'est ce qui a créé le travail de reprise. À écrire tel
  quel : c'est le genre d'honnêteté qui se défend mieux qu'un silence.
