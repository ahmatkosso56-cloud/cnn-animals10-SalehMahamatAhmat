| Exp. | Famille | Optimiseur | LR | Weight decay | Momentum | Batch | Params entraînables | Époques | Meilleure ép. | F1 macro val | Acc. val | Écart F1 train−val (fin) | Durée (min) | s / époque |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | A — CNN de zéro | SGD | 0.03 | 0.0005 | 0.9 (Nesterov) | 64 | 2 347 178 | 15/15 | 15 | 0.8625 | 0.8733 | 0.0176 | 40.9 | 163 |
| A2 | A — CNN de zéro | AdamW | 0.001 | 0.01 | — | 64 | 2 347 178 | 15/15 | 15 | 0.8616 | 0.8735 | 0.0196 | 41.1 | 164 |
| B1 | B — ResNet-18 (transfert) | SGD | 0.01 | 0.0005 | 0.9 (Nesterov) | 64 | 8 398 858 | 15/15 | 12 | 0.9728 | 0.9753 | 0.0261 | 38.6 | 154 |
| B2 | B — ResNet-18 (transfert) | AdamW | 0.0003 | 0.01 | — | 64 | 8 398 858 | 15/15 | 12 | 0.9740 | 0.9759 | 0.0264 | 40.8 | 163 |