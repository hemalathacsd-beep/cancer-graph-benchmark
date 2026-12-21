# Data

All four data sets are public data sets from the UCI Machine Learning Repository, distributed under CC BY 4.0.
They contain de-identified records; no ethics approval was needed for this secondary analysis.

| File | Data set | Source | Cite |
|---|---|---|---|
| `ThoraricSurgery.arff` (spelling as distributed by UCI) | Thoracic Surgery Data, 470 patients | https://archive.ics.uci.edu/dataset/277/thoracic+surgery+data (doi:10.24432/C5Z60N) | Zięba et al., Applied Soft Computing 14, 99-108 (2014) |
| `dataR2.csv` | Breast Cancer Coimbra, 116 women | https://archive.ics.uci.edu/dataset/451/breast+cancer+coimbra (doi:10.24432/C52P59) | Patrício et al., BMC Cancer 18, 29 (2018) |
| `risk_factors_cervical_cancer.csv` | Cervical Cancer (Risk Factors), 858 patients | https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors (doi:10.24432/C5Z310) | Fernandes et al., IbPRIA 2017, LNCS 10255, 243-250 |
| (scikit-learn) | Breast Cancer Wisconsin (Diagnostic), 569 patients | `sklearn.datasets.load_breast_cancer` (UCI dataset 17) | Street et al., Proc. SPIE 1905, 861-870 (1993) |

MD5 checksums of the files used in the paper:

```
a3eb84ef7b21eb1faba991cbac831235  ThoraricSurgery.arff
7bf9b3a9fa6f7f6f574efa1e7299ce94  dataR2.csv
47f4cde87fb017ae0944847cb1c36fc4  risk_factors_cervical_cancer.csv
```

`python scripts/download_data.py` downloads the files from UCI and compares the checksums. A file obtained
elsewhere may differ in line endings or formatting and then give a different checksum; the loaders in
`cgbench/data.py` print the number of patients, features and positives, which must match Table 2 of the paper
(470/22/70, 569/30/212, 116/9/64, 835/28/54 after cleaning).
