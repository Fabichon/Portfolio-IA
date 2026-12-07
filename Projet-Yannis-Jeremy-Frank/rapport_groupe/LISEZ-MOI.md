# Rapport de groupe — source LaTeX

## Compiler

```bash
tectonic -X compile rapport_groupe.tex
```

Tectonic télécharge ses paquets tout seul, il n'y a rien à installer d'autre.
Avec une distribution TeX classique, `latexmk -pdf rapport_groupe.tex` marche
aussi.

Sortie : `rapport_groupe.pdf`, 26 pages.

## Structure

| chapitre | contenu | auteur |
|---|---|---|
| Avant-propos | comment lire le document | — |
| 1 | le problème commun, les trois approches | — |
| 2 | le socle commun : domaine, données, protocole | Danielou |
| 3 | différences finies et régressions polynomiales | Andry |
| 4 | réseaux informés par la physique | Kouyaté |
| 5 | apprentissage différentiel | Danielou |
| 6 | synthèse comparative et conclusion | — |

## Avant remise — trois points ouverts

Ils sont signalés dans le PDF par des encadrés à filet rouge.

1. **Chapitres 3 et 4 à valider par leurs auteurs.** Ils ont été rédigés à
   partir des rapports individuels pour homogénéiser le document. Les résultats
   et les conclusions sont ceux de leurs auteurs, la formulation est celle de la
   compilation.

2. **Ligne 2 du tableau final.** Le 1,1479 € vient d'un K-fold sur tout le jeu,
   pas des 2 000 lignes de test : il n'est pas comparable aux autres lignes. Une
   relance de `mesurer_resultat.py` lève la réserve.

3. **Résolution de grille de la partie 1.** `N = 400` échoue la porte du groupe
   (10,4483 € contre 10,4506). Cela ne change aucune conclusion — l'erreur du
   solveur est cinquante fois plus petite que celle des modèles — mais `N = 1000`
   rendrait le document cohérent.

## Figures

Dans `figures/`. Les quatre premières viennent des rapports d'Andry et Kouyaté,
les quatre suivantes de `partie3_differential_ml/resultats/`.
