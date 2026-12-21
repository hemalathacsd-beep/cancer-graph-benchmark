| Model | Search space / setting |
|---|---|
| Logistic Regression | C in {0.01, 0.1, 1, 10} |
| SVM (RBF) | C in {0.1, 1, 10, 100}, gamma = scale |
| k-NN classifier | k in {5, 11, 21, 31} |
| Random Forest | 300 trees; max depth in {none, 4, 8} x min leaf in {1, 5} |
| XGBoost | depth in {2, 4, 6} x learning rate in {0.05, 0.1}; <= 500 trees, early stopping 30 |
| CatBoost | depth in {4, 6} x learning rate in {0.05, 0.1}; <= 500 trees, early stopping 30 |
| MLP, GE-MLP | learning rate in {0.001, 0.01} x hidden in {128, 256}; dropout 0.5 |
| FT-Transformer | learning rate in {0.001, 0.003} x width in {32, 64}; dropout 0.2 |
| GCN, GraphSAGE, GAT, GT-TConv | learning rate in {0.001, 0.01} x hidden in {64, 128}; dropout 0.5 |
| GT-self/random/kNN/global | learning rate in {0.001, 0.01} x hidden in {64, 128}; dropout 0.2 |
| All neural models | Adam, weight decay 1e-4, full batch, <= 300 epochs, early stopping on validation loss (patience 40) |
| Graph | k = 8 nearest training patients, Euclidean distance on standardised features |
| Selection | highest validation AUROC (validation loss breaks ties), separately in every outer fold |
