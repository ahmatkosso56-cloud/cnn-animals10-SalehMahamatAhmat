# Résultats — Animals-10 : CNN de zéro vs transfert

Matériel : Tesla T4 · PyTorch 2.14.1+cu130 · torchvision 0.29.1+cu130

Dataset : alessiocorrado99/animals10 version 2 (relevée sur Kaggle) (téléchargé le 2026-12-20)
Images : 26179 au total, 774 exclues (voir artifacts/excluded.csv), train/val/test = 17783/3811/3811

## Recherche du learning rate (F1 macro val, 2 époques, 30 % du train)

| lr | A1 | A2 | B1 | B2 |
|---|---|---|---|---|
| 0.0001 | — | — | — | 0.9468 |
| 0.0003 | — | 0.2344 | — | 0.9583 |
| 0.001 | — | 0.2732 | 0.9219 | 0.9478 |
| 0.003 | — | 0.2590 | 0.9488 | — |
| 0.01 | 0.2580 | — | 0.9589 | — |
| 0.03 | 0.2850 | — | 0.9546 | — |
| 0.1 | 0.1283 | — | — | — |

## Expériences (validation)

| Exp. | Famille | Optimiseur | LR | Weight decay | Momentum | Batch | Params entraînables | Époques | Meilleure ép. | F1 macro val | Acc. val | Écart F1 train−val (fin) | Durée (min) | s / époque |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | A — CNN de zéro | SGD | 0.03 | 0.0005 | 0.9 (Nesterov) | 64 | 2 347 178 | 15/15 | 15 | 0.8625 | 0.8733 | 0.0176 | 40.9 | 163 |
| A2 | A — CNN de zéro | AdamW | 0.001 | 0.01 | — | 64 | 2 347 178 | 15/15 | 15 | 0.8616 | 0.8735 | 0.0196 | 41.1 | 164 |
| B1 | B — ResNet-18 (transfert) | SGD | 0.01 | 0.0005 | 0.9 (Nesterov) | 64 | 8 398 858 | 15/15 | 12 | 0.9728 | 0.9753 | 0.0261 | 38.6 | 154 |
| B2 | B — ResNet-18 (transfert) | AdamW | 0.0003 | 0.01 | — | 64 | 8 398 858 | 15/15 | 12 | 0.9740 | 0.9759 | 0.0264 | 40.8 | 163 |

Sélection : A → A1, B → B2

## Test final (modèles sélectionnés)

| Modèle | Loss | Accuracy | Précision macro | Rappel macro | F1 macro | F1 macro val | Écart val − test |
|---|---|---|---|---|---|---|---|
| A — CNN de zéro (A1) | 0.3978 | 0.8667 | 0.8598 | 0.8496 | 0.8532 | 0.8625 | 0.0093 |
| B — ResNet-18 (transfert) (B2) | 0.1040 | 0.9751 | 0.9732 | 0.9727 | 0.9729 | 0.9740 | 0.0012 |
| Référence : toujours « Chien » | — | 0.1895 | 0.0189 | 0.1000 | 0.0319 | — | — |

## Test — scores par classe

| Classe | Effectif | Précision A1 | Rappel A1 | F1 A1 | Précision B2 | Rappel B2 | F1 B2 |
|---|---|---|---|---|---|---|---|
| Chien | 722 | 0.900 | 0.856 | 0.877 | 0.968 | 0.974 | 0.971 |
| Cheval | 378 | 0.902 | 0.828 | 0.863 | 0.976 | 0.960 | 0.968 |
| Éléphant | 210 | 0.926 | 0.833 | 0.877 | 0.967 | 0.990 | 0.979 |
| Papillon | 308 | 0.916 | 0.815 | 0.863 | 0.980 | 0.977 | 0.979 |
| Poule | 443 | 0.892 | 0.937 | 0.914 | 0.980 | 0.984 | 0.982 |
| Chat | 247 | 0.781 | 0.895 | 0.834 | 0.945 | 0.968 | 0.956 |
| Vache | 266 | 0.790 | 0.805 | 0.797 | 0.973 | 0.959 | 0.966 |
| Mouton | 257 | 0.799 | 0.743 | 0.770 | 0.972 | 0.949 | 0.961 |
| Araignée | 713 | 0.868 | 0.961 | 0.912 | 0.989 | 0.992 | 0.990 |
| Écureuil | 267 | 0.824 | 0.824 | 0.824 | 0.981 | 0.974 | 0.977 |

## Confusions les plus fréquentes (réel → prédit)

- **A1** : Papillon → Araignée (40), Chien → Chat (36), Cheval → Vache (23), Écureuil → Araignée (23), Chien → Cheval (17), Vache → Mouton (16), Mouton → Chien (15), Mouton → Vache (15)
- **B2** : Chien → Chat (8), Cheval → Chien (6), Vache → Cheval (5), Araignée → Papillon (4), Mouton → Chien (4), Mouton → Éléphant (4), Chien → Cheval (4), Chat → Chien (4)

## Figures

- `figures/augmentations_0.png`
- `figures/augmentations_1.png`
- `figures/comparaison_validation.png`
- `figures/courbes_train_val.png`
- `figures/doublons_contradictoires.png`
- `figures/erreurs_test_A1.png`
- `figures/erreurs_test_B2.png`
- `figures/exemples_tailles.png`
- `figures/lr_search.png`
- `figures/matrices_confusion_test.png`
- `figures/quasi_doublons.png`
- `figures/repartition_classes.png`
- `figures/scheduler.png`
- `figures/tailles_origine.png`