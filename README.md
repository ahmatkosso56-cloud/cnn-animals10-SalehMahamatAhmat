# Animals-10 : CNN entraîné de zéro vs transfert d'apprentissage

**Auteur :** Ahmat Saleh Mahamat · Master IA, cohorte de mars · Partie 7

**Dépôt :** https://github.com/ahmatkosso56-cloud/cnn-animals10-SalehMahamatAhmat

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmatkosso56-cloud/cnn-animals10-SalehMahamatAhmat/blob/main/notebook.ipynb)

**Vidéo de présentation (7–10 min) :** https://drive.google.com/drive/folders/13k7mJroHikIJYm0LARE0_CEwivacYmNa?usp=drive_link

---

## 1. Objectif

Classer les images d'[Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) en
**une classe parmi dix**. Le projet compare deux familles de modèles, chacune avec deux
optimiseurs, sur des partitions identiques :

| Exp. | Famille | Optimiseur |
|---|---|---|
| A1 | CNN entraîné de zéro (5 blocs convolutifs, BatchNorm, Dropout) | SGD + momentum de Nesterov |
| A2 | CNN entraîné de zéro (même architecture) | AdamW |
| B1 | ResNet-18 ImageNet, `layer4` et la tête affinés | SGD + momentum de Nesterov |
| B2 | ResNet-18 ImageNet (même configuration) | AdamW |

La comparaison porte sur la convergence, les performances globales et par classe, et le coût
d'entraînement.

## 2. Organisation du dépôt

```text
cnn-animals10-SalehMahamatAhmat/
├── notebook.ipynb          # tout le travail : exercices 1–4 et devoir (sections R1–R13)
├── README.md
├── requirements.txt
├── .gitignore
├── artifacts/              # générés par le notebook, versionnés
│   ├── split.csv           # partition train/val/test de chaque image
│   ├── class_to_idx.json   # correspondance dossier → indice
│   ├── excluded.csv        # images exclues et motif (illisible, doublon)
│   └── dataset_info.json   # source, version et date de téléchargement du dataset
└── results/                # générés par le notebook, versionnés (fichiers légers)
    ├── RESULTS.md          # tous les tableaux de résultats réunis
    ├── experiments.csv/.md # tableau des 4 expériences
    ├── test_metrics.csv/.md, test_per_class.csv/.md, confusion_*.csv, test_errors_*.csv
    ├── lr_search.csv, lr_search/        # recherche du learning rate
    ├── histories/          # métriques train/val par époque (CSV)
    ├── summaries/          # résumé JSON de chaque entraînement
    ├── audit_images.csv    # audit du corpus (taille, mode, MD5, dHash)
    ├── environment.json, config.json, selection.json, summary.json
    └── figures/            # courbes, matrices de confusion, erreurs, augmentations
```

Le dépôt ne contient **ni les données, ni les checkpoints (`checkpoints/*.pt`), ni les poids
préentraînés, ni les identifiants Kaggle** (voir `.gitignore`). Les checkpoints se régénèrent
avec les instructions ci-dessous.

## 3. Environnement

- Exécution sur **Google Colab, GPU Tesla T4**, 2 cœurs CPU, CUDA 13.0.
- Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.4.6, pandas 2.2.3,
  scikit-learn 1.6.1, matplotlib 3.10.0, Pillow 13.0.0. Ces versions sont enregistrées
  automatiquement dans `results/environment.json`.
- Dépendances : `requirements.txt`. Pour PyTorch et torchvision, installer la paire adaptée
  à la machine selon les [instructions officielles](https://pytorch.org/get-started/locally/).
  Sur Colab, ils sont déjà installés.

## 4. Données

- **Source :** [Animals-10 d'Alessio Corrado, sur Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10),
  dossier `raw-img/`, un sous-dossier par classe, noms en italien.
- **Version et date de téléchargement :** version 2 (12 décembre 2019), version courante
  affichée par Kaggle, chargée le 20 décembre 2026. Colab a fourni sa copie en cache, dont le
  chemin n'indique pas de numéro : la version a été relevée sur la page Kaggle.
- **Téléchargement :** le notebook cherche le corpus dans cet ordre :
  1. la variable d'environnement `ANIMALS10_ROOT`, qui pointe vers `raw-img` ;
  2. `data/animals10/raw-img/`, pour un téléchargement manuel depuis Kaggle, archive
     décompressée ;
  3. sinon, un téléchargement automatique avec
     [KaggleHub](https://github.com/Kaggle/kagglehub#download-dataset)
     (`kagglehub.dataset_download('alessiocorrado99/animals10')`). Si une authentification
     est demandée, renseigner `KAGGLE_USERNAME` et `KAGGLE_KEY` (sur Colab : *Secrets*).
     Ne jamais versionner `kaggle.json`.
- **Correspondance des classes** (ordre alphabétique d'`ImageFolder`, dans
  `artifacts/class_to_idx.json`) : 0 `cane` Chien, 1 `cavallo` Cheval, 2 `elefante` Éléphant,
  3 `farfalla` Papillon, 4 `gallina` Poule, 5 `gatto` Chat, 6 `mucca` Vache, 7 `pecora`
  Mouton, 8 `ragno` Araignée, 9 `scoiattolo` Écureuil.
- **Effectifs :** 26 179 images. La classe la plus fréquente est Chien (4 863) et la moins
  fréquente Éléphant (1 446), soit un rapport de 3,4.
- **Qualité :** l'audit vérifie les fichiers illisibles et détecte les doublons exacts (MD5)
  et les quasi-doublons (dHash). Dans une même classe, un seul représentant d'un groupe de
  doublons est gardé. Si la même image apparaît dans plusieurs classes, elle est exclue.
  Aucune image n'est retirée parce qu'elle est difficile. Détail dans `artifacts/excluded.csv`.
  Résultat : aucune image illisible et aucune copie identique octet par octet, mais 663 groupes
  de quasi-doublons. **774 images sont exclues (3,0 %)** : 772 doublons dans une même classe et
  2 exemplaires d'une même photo de cheval, rangée à la fois dans `cavallo` et `mucca`. Il
  reste **25 405 images** (train 17 783, validation 3 811, test 3 811).

## 5. Protocole

- **Partitions :** 70 % / 15 % / 15 % stratifiées (`train_test_split`, `random_state=42`),
  calculées une seule fois après les exclusions et figées dans `artifacts/split.csv`.
  Toutes les expériences utilisent ces partitions. Une nouvelle exécution relit le fichier
  au lieu de recalculer le split.
- **Graine :** 42. Graines, modèle, optimiseur, scheduler et générateur du DataLoader sont
  réinitialisés avant **chaque** entraînement. Les workers du DataLoader sont initialisés par
  `seed_worker`.
- **Prétraitement val/test (déterministe) :** Resize 256 → CenterCrop 224 → ToTensor →
  Normalize(ImageNet). Il est identique à `ResNet18_Weights.IMAGENET1K_V1.transforms()`.
- **Augmentation (train uniquement, identique pour A et B) :**
  `RandomResizedCrop(224, scale=(0.7, 1))`, `RandomHorizontalFlip`, `ColorJitter(0.2, 0.2, 0.2, 0.02)`.
- **Budget commun :**
  - images de 224 × 224, batch de 64 ;
  - **15 époques au maximum**, arrêt anticipé avec une patience de 4 époques sur le F1
    macro de validation ;
  - scheduler : warmup linéaire d'une époque, puis cosinus, par itération ;
  - perte `CrossEntropyLoss` sur 10 logits, sans Softmax ;
  - précision mixte fp16 sur GPU.
- **Optimiseurs :**
  - SGD avec momentum 0,9 (Nesterov) et weight decay de 5·10⁻⁴ ;
  - AdamW, betas (0,9 ; 0,999), weight decay découplé de 0,01.
- **Recherche du learning rate (même protocole pour les 4 expériences) :** 3 valeurs par
  expérience, 2 époques sur un sous-ensemble fixe et stratifié de 30 % du train. La valeur
  retenue est celle au meilleur F1 macro de validation. Si elle se trouve au bord de la
  grille, on ajoute une valeur. Seule B1 était dans ce cas (10⁻²) : l'essai à 3·10⁻² a été
  ajouté et n'a pas fait mieux. B1 a donc eu 4 essais au lieu de 3.

  | Exp. | Grille (F1 macro val) | LR retenu |
  |---|---|---|
  | A1 | 0,01 (0,258) ; **0,03 (0,285)** ; 0,1 (0,128) | 0,03 |
  | A2 | 3·10⁻⁴ (0,234) ; **10⁻³ (0,273)** ; 3·10⁻³ (0,259) | 10⁻³ |
  | B1 | 10⁻³ (0,922) ; 3·10⁻³ (0,949) ; **10⁻² (0,959)** ; 3·10⁻² (0,955) | 10⁻² |
  | B2 | 10⁻⁴ (0,947) ; **3·10⁻⁴ (0,958)** ; 10⁻³ (0,948) | 3·10⁻⁴ |

  Ces scores servent uniquement à choisir le learning rate, ce ne sont pas des résultats finaux.

- **Métriques à chaque époque (train et validation) :** loss moyenne par image (pondérée par
  la taille réelle des lots), accuracy, précision, rappel et F1 macro
  (`labels=range(10)`, `zero_division=0`), calculés sur toutes les prédictions de l'époque.
  Les métriques de train sont mesurées avec augmentation et dropout actifs.

### Modèles

- **A — `SmallCNN` :** 5 blocs `Conv 3×3 → BatchNorm → ReLU` (1, 2, 2, 2, 2 convolutions ;
  32 → 256 canaux), chacun suivi d'un MaxPool, puis Global Average Pooling →
  **Dropout(0,5)** → Linear(256 → 10). Environ 2,35 M paramètres, initialisation de Kaiming.
  La BatchNorm suit chaque convolution pour stabiliser l'apprentissage depuis zéro. Le
  Dropout est placé uniquement dans la tête, car il est peu efficace dans les convolutions
  et interagit mal avec la BatchNorm (justification complète dans le notebook, R2).
- **B — `ResNet18Transfer` :** ResNet-18 avec les poids `torchvision.models.ResNet18_Weights.IMAGENET1K_V1`.
  La tête devient Dropout(0,2) → Linear(512 → 10).
  - Couches gelées : `conv1`, `bn1`, `layer1` à `layer3`.
  - Couches entraînées : `layer4` et la tête, soit 8,40 M paramètres entraînables sur 11,18 M.
  - Les **BatchNorm gelées restent en mode `eval()`** (statistiques ImageNet conservées),
    grâce à une surcharge de `train()`.

## 6. Lancer les expériences

Tout le travail est dans `notebook.ipynb`. Il suffit de l'exécuter **de haut en bas**.

1. Ouvrir le notebook dans Google Colab (*Fichier → Importer le notebook*, ou depuis GitHub),
   puis choisir *Exécution → Modifier le type d'exécution → GPU*.
2. Régler la cellule **0. Paramètres** :
   - `USE_DRIVE = True` : les résultats et checkpoints sont écrits dans
     `MyDrive/cnn-animals10-SalehMahamatAhmat/`, ce qui survit aux déconnexions ;
   - `DEBUG = False` : avec `True`, le notebook tourne sur un petit sous-ensemble fixe,
     uniquement pour tester le code ; les résultats vont alors dans `results/debug/` ;
   - `RUN_LR_SEARCH = True`, `SKIP_DONE = True` ;
   - `RUN_ABLATION`, `RUN_EXTRA_SEEDS` : approfondissements facultatifs.
3. *Exécution → Tout exécuter* (environ 3 h 20 sur un GPU T4). Les sections s'enchaînent dans cet ordre :
   - 1–5 : données, audit, partitions, transformations (exercices 1–4) ;
   - R1 : configuration ; R2–R3 : modèles ; R4 : fonctions d'entraînement ;
   - R5 : recherche du learning rate ; R6 : les 4 entraînements ; R7–R8 : courbes et tableau ;
   - R9 : sélection ; R10 : test final ; R11 : export des résultats ;
   - R12 : approfondissement.
4. En cas de déconnexion, relancer *Tout exécuter*. Les essais terminés sont relus, et un
   essai interrompu repart **de zéro**.
5. Copier `artifacts/` et `results/` du Drive vers le dépôt avant de pousser.

**Pour reproduire à partir de ce dépôt :** copier `artifacts/split.csv` dans le dossier de travail
pour réutiliser exactement les mêmes partitions (sinon, elles sont recalculées avec la même graine).
Mettre `SKIP_DONE = False` pour refaire aussi la recherche du learning rate au lieu de relire
`results/lr_search/`.

En local, avec un GPU, la procédure est la même : installer `requirements.txt`, placer les
données dans `data/animals10/raw-img/` (ou définir `ANIMALS10_ROOT`), puis lancer Jupyter.

## 7. Sélection et test final

- Dans chaque famille, la configuration retenue est celle au **meilleur F1 macro de
  validation**, selon une règle fixée à l'avance (`results/selection.json`).
- Pour chaque entraînement, le checkpoint conservé est celui de la meilleure époque selon ce
  même F1. Il contient :
  - `state_dict` et configuration du modèle et de l'optimiseur ;
  - époque et métriques de validation ;
  - `class_to_idx` et prétraitement ;
  - graine et version de PyTorch.
- Les deux checkpoints retenus sont **rechargés depuis le disque** et évalués une seule fois
  sur les mêmes images de test. Le test n'a servi à aucun réglage.

### Recharger un checkpoint et l'évaluer

Exécuter les sections 1 à R4 du notebook (données, partitions, fonctions), puis :

```python
model, ckpt = load_checkpoint(CHECKPOINT_DIR / 'B2.pt')   # ou A1.pt, A2.pt, B1.pt
print(ckpt['epoch'], ckpt['val_f1_macro'], ckpt['preprocessing'])
out = run_epoch(model, make_eval_loader(test_full, TEST_IDX), nn.CrossEntropyLoss())
```

## 8. Résultats

Tous les tableaux générés sont réunis dans [`results/RESULTS.md`](results/RESULTS.md) ; les
figures sont dans [`results/figures/`](results/figures/).

### Expériences (validation)

| Exp. | Optimiseur | LR | Weight decay | Params entraînables | Meilleure époque | F1 macro val | Accuracy val | Durée |
|---|---|---|---|---|---|---|---|---|
| **A1** (retenu) | SGD | 0,03 | 5·10⁻⁴ | 2 347 178 | 15/15 | **0,8625** | 0,8733 | 40,9 min |
| A2 | AdamW | 0,001 | 0,01 | 2 347 178 | 15/15 | 0,8616 | 0,8735 | 41,1 min |
| B1 | SGD | 0,01 | 5·10⁻⁴ | 8 398 858 | 12/15 | 0,9728 | 0,9753 | 38,6 min |
| **B2** (retenu) | AdamW | 0,0003 | 0,01 | 8 398 858 | 12/15 | **0,9740** | 0,9759 | 40,8 min |

### Test final des deux modèles sélectionnés

3 811 images, identiques pour les deux modèles :

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro | Erreurs |
|---|---|---|---|---|---|---|
| A1, CNN de zéro | 0,398 | 0,867 | 0,860 | 0,850 | 0,853 | 508 |
| **B2, ResNet-18** | **0,104** | **0,975** | **0,973** | **0,973** | **0,973** | **95** |
| Référence : toujours « Chien » | – | 0,189 | 0,019 | 0,100 | 0,032 | 3 089 |

F1 par classe :

| Modèle | Chien | Cheval | Éléphant | Papillon | Poule | Chat | Vache | Mouton | Araignée | Écureuil |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0,877 | 0,863 | 0,877 | 0,863 | 0,914 | 0,834 | 0,797 | 0,770 | 0,912 | 0,824 |
| B2 | 0,971 | 0,968 | 0,979 | 0,979 | 0,982 | 0,956 | 0,966 | 0,961 | 0,990 | 0,977 |

![Matrices de confusion sur le test](results/figures/matrices_confusion_test.png)

### Figures principales

- Courbes train/validation : `results/figures/courbes_train_val.png`
- Comparaison des validations : `results/figures/comparaison_validation.png`
- Matrices de confusion du test : `results/figures/matrices_confusion_test.png`
- Erreurs de test : `results/figures/erreurs_test_*.png` (commentées dans le notebook, section R10)

### Approfondissement : ablation courte du fine-tuning

Essais courts uniquement (2 époques sur 30 % du train, AdamW, validation), avec le même protocole
pour les deux modèles. L'entraînement complet de B3 n'a pas été réalisé.

| Modèle | Couches entraînées | Params entraînables | F1 macro val selon le LR | Meilleur F1 |
|---|---|---|---|---|
| B2 | `layer4` + tête | 8 398 858 | 10⁻⁴ : 0,947 ; **3·10⁻⁴ : 0,958** ; 10⁻³ : 0,948 | **0,958** |
| B3 | tête seule | 5 130 | 10⁻³ : 0,928 ; 3·10⁻³ : 0,948 ; **10⁻² : 0,950** | 0,950 |

Entraîner la tête seule ne fait perdre que 0,8 point : l'essentiel du gain semble venir des poids
ImageNet. Le meilleur learning rate de B3 est en bord de grille, et il n'y a qu'une seule graine :
ce résultat reste indicatif.

## 9. Analyse

Analyse complète et erreurs commentées : notebook, sections R10 et R13.

![Comparaison des quatre expériences](results/figures/comparaison_validation.png)

**Convergence et surapprentissage.** Après une seule époque, les ResNet-18 atteignent déjà un F1
macro de validation de 0,96, alors que les CNN de zéro finissent à 0,86 après 15 époques. Les CNN
ne surapprennent pas nettement (écart train − validation inférieur à 2 points) et progressaient
encore un peu à la dernière époque. Les ResNet-18 retiennent presque parfaitement le train (0,999
contre 0,973 en validation), mais leur loss de validation reste stable.

**Optimiseur et classes difficiles.** SGD et AdamW arrivent au même niveau : l'écart est
d'environ 0,1 point dans chaque famille, et pas dans le même sens. Une seule graine ne permet pas
de les départager. AdamW donne une courbe plus régulière pour le CNN. Mouton, Vache, Écureuil et
Chat sont les classes les plus difficiles pour A1, et c'est là que le transfert apporte le plus
(+19 points pour Mouton). Parmi les 10 erreurs les plus confiantes de B2, 8 viennent d'images
mal étiquetées, hors sujet ou montrant deux animaux.

**Performance et coût.** B2 fait 5 fois moins d'erreurs que A1 pour la même durée d'entraînement.
*Hypothèse :* le temps est surtout limité par le décodage des images sur les 2 cœurs du CPU. Le
transfert est donc nettement préférable ici ; le CNN de zéro garde l'avantage d'être 4,8 fois
plus petit.

## 10. Limites et pistes d'amélioration

**Limites :**
- Une seule graine et un seul split : la variabilité entre entraînements n'est pas mesurée.
- Les classes rares ont peu d'images de test (210 pour Éléphant).
- Le dataset contient des étiquettes fausses, y compris dans le test.
- La recherche du learning rate est courte (2 époques sur 30 % du train).
- La détection des quasi-doublons est heuristique et n'a été vérifiée à l'œil que sur quelques groupes.
- ImageNet contient des classes proches des nôtres, ce qui favorise le transfert.

**Pistes d'amélioration :**
- Perte pondérée ou échantillonnage équilibré, pour viser directement le F1 macro.
- Fine-tuning progressif (`layer3`), ou learning rates différenciés par étage.
- Label smoothing, plus d'époques pour le CNN de zéro, TTA à l'évaluation.
- Répétitions sur 3 à 5 graines.
- Nettoyage manuel des étiquettes douteuses repérées dans les erreurs.

## Références

- [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10) ·
  [KaggleHub](https://github.com/Kaggle/kagglehub#download-dataset)
- [Torchvision : ImageFolder](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html) ·
  [transformations](https://docs.pytorch.org/vision/stable/transforms.html) ·
  [ResNet-18 et ses poids](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [PyTorch : DataLoader](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader) ·
  [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [scikit-learn : métriques multiclasses](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html)
- Li et al., *Understanding the Disharmony between Dropout and Batch Normalization by Variance Shift*, CVPR 2019.
