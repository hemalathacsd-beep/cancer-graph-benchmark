| Model | Layers | Attention | Hidden size | Parameters (THOR) |
|---|---|---|---|---|
| MLP | 2 linear | none | 256 | 6,402 |
| FT-Transformer | tokenizer + 2 transformer | over the features of one patient | 64 | 70,082 |
| GE-MLP | 2 linear | none (mean of k-NN) | 128 | 6,018 |
| GCN | 2 GCNConv | none (fixed normalised weights) | 128 | 3,202 |
| GraphSAGE | 2 SAGEConv | none (mean) | 64 | 3,138 |
| GAT | 2 GATConv (4 heads, 1 head) | additive, k-NN neighbours | 128 | 3,462 |
| GT-TConv | 2 TransformerConv (4 heads, 1 head) | dot-product, k-NN neighbours | 64 | 6,408 |
| GT-kNN | input + 2 GT layers (4 heads) | dot-product, self + k-NN training patients | 128 | 268,418 |
| GT-random | input + 2 GT layers (4 heads) | dot-product, self + k random training patients | 128 | 268,418 |
| GT-global | input + 2 GT layers (4 heads) | dot-product, self + all training patients | 128 | 268,418 |
| GT-self | input + 2 GT layers (4 heads) | self only | 64 | 68,674 |
