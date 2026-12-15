# Décrire une photo d'oiseau en une phrase (CNN + LSTM)

Un modèle regarde la photo d'un oiseau et écrit une phrase qui le décrit :

> *this bird has a white belly, a short pointed bill and grey wings with white bars*

Il se compose de deux réseaux reliés par un vecteur :
- un **encodeur CNN** (ResNet-18) qui résume l'image ;
- un **décodeur LSTM** qui écrit la phrase mot par mot.

Le projet ne se contente pas d'entraîner un modèle :
- il compare quatre architectures par une matrice d'expériences ;
- il les évalue au-delà de BLEU et CIDEr, avec la reconnaissance de l'espèce, une vérification factuelle des couleurs et un test avec des images mélangées ;
- il choisit le modèle sur la validation, puis n'utilise le jeu de test qu'une seule fois.

**Résultat principal : les métriques classiques se contredisent.** Une phrase constante, identique pour toutes les images, bat le modèle en BLEU-4 (0,576 contre 0,527). Pourtant, le modèle double la précision factuelle (0,578 contre 0,321) et reconnaît l'espèce 22 fois mieux que le hasard. Le choix du modèle repose donc sur l'espèce reconnue à partir de la légende : c'est le seul score qu'une phrase écrite sans regarder l'oiseau ne peut pas gagner.

![Exemples de légendes générées sur le jeu de test](docs/test_examples.png)

## Contexte

Projet individuel du cours de Deep Learning, IMT Mines Albi, automne 2026. Entraînement complet sur un ordinateur portable, sans GPU (Intel i7-1355U, 16 Go), en 110 minutes environ.

## Données

Le jeu de données CUB-200-2011 compte 11 788 photos de 200 espèces d'oiseaux, avec 312 attributs binaires par image et 10 légendes écrites par des humains. La découpe est fixe :
- 4 994 images d'entraînement ;
- 1 000 de validation ;
- 5 794 de test.

Les données ne sont pas incluses dans le dépôt. Le code attend un dossier `data/cub/` contenant :
- `images/` : photos recadrées sur l'oiseau et redimensionnées en 128 × 128 ;
- `images.csv` : `image_id`, `species_id`, `species`, `split` ;
- `captions.csv` : `image_id`, `caption` (dix lignes par image) ;
- `attributes.csv` : `image_id` et 312 colonnes 0/1 ;
- `attribute_names.txt`.

## Méthode

**Encodeur.**
- Les couches `conv1` à `layer3` d'un ResNet-18 pré-entraîné sur ImageNet sont gelées ; leurs sorties sont calculées une fois pour toutes et mises en cache.
- Le dernier bloc, `layer4`, est réentraîné sur une tâche auxiliaire : prédire l'espèce et les 312 attributs.

**Décodeur.**
- Un LSTM génère la phrase mot par mot.
- Le vocabulaire compte 1 156 mots : ceux qui apparaissent au moins 5 fois dans les légendes d'entraînement.

**Matrice d'expériences.** Chaque comparaison ne change qu'un seul élément :

| Run | Encodeur | Vecteur image | Injection de l'image | Question testée |
|---|---|---|---|---|
| A | ImageNet | f (512) | à chaque pas | référence |
| B | réentraîné | f | à chaque pas | A contre B : la tâche auxiliaire aide-t-elle ? |
| C | réentraîné | [f ; p] (512 + 312 attributs) | à chaque pas | B contre C : les attributs explicites aident-ils ? |
| D | réentraîné | [f ; p] | état initial du LSTM | C contre D : comment l'image doit-elle entrer ? |

**Évaluation.**

| Mesure | Ce qu'elle vérifie |
|---|---|
| BLEU-1 à 4, CIDEr-D | proximité avec les dix légendes humaines |
| Espèce reconnue à partir de la légende | la légende contient-elle ce qui distingue cet oiseau ? Mesurée par un classifieur TF-IDF à validation croisée (cross-fitting), sans fuite |
| Précision factuelle | part des couleurs citées qui sont vraies pour cet oiseau, comparée à un autre oiseau tiré au hasard |
| Images mélangées | hausse de la perte quand on associe chaque légende à la photo d'un autre oiseau : le modèle utilise-t-il vraiment l'image ? |
| Légendes distinctes, légendes copiées | diversité, et part des phrases recopiées du jeu d'entraînement |

**Règle de choix, fixée avant l'entraînement.**
1. Écarter tout modèle qui ignore l'image.
2. Garder le meilleur score d'espèce.
3. Départager avec CIDEr-D à 1 point près.

Le jeu de test n'est utilisé qu'une fois, sur le modèle retenu.

## Résultats

**Validation : les quatre architectures (décodage glouton)**

| Run | Perte val. | BLEU-4 | CIDEr-D | Espèce | Précision factuelle | Légendes distinctes |
|---|---|---|---|---|---|---|
| A | 1,826 | 0,517 | 0,442 | 0,101 | 0,569 | 281 |
| **B** | 1,815 | **0,536** | **0,472** | **0,123** | 0,570 | **320** |
| C | 1,825 | 0,510 | 0,440 | 0,115 | 0,561 | 298 |
| D | **1,796** | 0,514 | 0,453 | 0,095 | **0,572** | 271 |

Ce que montrent ces résultats :

- **La tâche auxiliaire aide (A contre B).** Le run B gagne sur toutes les mesures. Prédire les attributs apprend à l'encodeur ce dont parlent les légendes.
- **Les attributs explicites n'apportent rien (B contre C).** Ils sont calculés à partir de f : ils ajoutent des entrées, mais aucune information nouvelle.
- **La perte de validation ne suffit pas pour choisir (C contre D).** Mettre l'image dans l'état initial donne la meilleure perte, mais les légendes les moins spécifiques. 
- **La recherche en faisceau (beam search) trompe les métriques.** Elle fait grimper BLEU-4 (0,674) et CIDEr-D (0,776), mais ne produit que 67 phrases différentes, toutes copiées du jeu d'entraînement. Le décodage glouton est donc conservé.

**Test (5 794 images, utilisé une seule fois)**

| Légende | BLEU-4 | CIDEr-D | Espèce (top 1) | Précision factuelle | Légendes distinctes |
|---|---|---|---|---|---|
| **Modèle (run B, glouton)** | 0,527 | 0,453 | 0,110 | 0,578 | 850 |
| Phrase constante | 0,576 | 0,400 | 0,005 | 0,321 | 1 |
| Plus proche voisin | 0,441 | 0,516 | 0,201 | 0,530 | 2 039 |
| Une légende humaine | 0,232 | 0,229 | 0,239 | 0,625 | 5 746 |

- Le modèle regarde bien l'oiseau : 58 % de ses couleurs sont justes pour son oiseau, contre 27 % pour un autre oiseau.
- Mais il dit souvent des choses communes à beaucoup d'espèces : 62 % de ses phrases existent telles quelles dans le jeu d'entraînement.
- Les humains obtiennent le BLEU le plus bas, car chacun formule à sa façon : BLEU récompense le fait de ressembler à une légende type, plus que de décrire l'oiseau.

![Courbes d'entraînement des quatre décodeurs](docs/decoder_curves.png)

Les chiffres viennent du run complet, enregistré dans `docs/results.json`.

## Lancer le projet

```bash
pip install -r requirements.txt
python caption_birds.py --smoke     # toute la chaîne sur 80 images, moins de 90 s
python caption_birds.py             # entraînement complet (~110 min sur CPU)
python caption_birds.py --resume    # reprendre après une interruption
```

Les poids ImageNet du ResNet-18 sont téléchargés une fois par torchvision. Le dossier de données se change avec `--data`. Les résultats (journal, courbes, exemples, `results.json`) sont écrits dans `outputs/full/`.

## Structure

```
├── caption_birds.py   point d'entrée : enchaîne les étapes, reprise possible à chaque étape
├── cb_config.py       tous les réglages
├── cb_text.py         lecture des tables, découpage en mots, vocabulaire
├── cb_data.py         jeux de données PyTorch et regroupement par longueur
├── cb_encoder.py      ResNet-18 gelé, tâche auxiliaire, sonde linéaire
├── cb_decoder.py      décodeur LSTM (trois façons d'injecter l'image)
├── cb_train.py        entraînement, arrêt anticipé, test de reprise
├── cb_metrics.py      BLEU et CIDEr-D
├── cb_probes.py       espèce reconnue à partir de la légende (validation croisée)
├── cb_factcheck.py    vérification factuelle des couleurs
├── cb_evaluate.py     évaluation, références de comparaison, figures
├── cb_utils.py        journal, sauvegardes atomiques
└── docs/              figures et résultats du run complet
```

## Limites

- Un seul entraînement par architecture : l'écart entre B et C (0,8 point d'espèce) reste dans le bruit.
- La perte de validation baissait encore à la 12e époque : faute de temps et de puissance de calcul, l'entraînement n'a pas été prolongé.
- Le poids de la tâche auxiliaire n'a pas été réglé.
- La vérification factuelle ne lit que les couleurs, et les attributs de CUB sont bruités : les humains n'atteignent que 0,645.

## Références

- Papineni et al., *BLEU*, ACL 2002.
- Vedantam et al., *CIDEr*, CVPR 2015.
- Tanti, Gatt & Camilleri, *Where to put the image in an image caption generator*, Natural Language Engineering, 2018.
- Yao et al., *Boosting image captioning with attributes*, ICCV 2017.
- Devlin et al., *Language models for image captioning: the quirks and what works*, ACL 2015.
- Hendricks et al., *Generating visual explanations*, ECCV 2016.
- Vijayakumar et al., *Diverse beam search*, AAAI 2018.
