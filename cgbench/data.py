"""Dataset loaders. Every loader returns (X: DataFrame of raw features, y: int array, info: dict).
No scaling or imputation is done here: all preprocessing is fitted inside each training fold (see preprocess.py)."""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

DATA_DIR = os.environ.get('CGB_DATA', os.path.join(os.path.dirname(__file__), '..', 'data'))


def thoracic():
    """UCI Thoracic Surgery Data (Wroclaw Thoracic Surgery Centre, 2007-2011): 470 patients who underwent major lung
    resection for primary lung cancer; target Risk1Yr = death within one year after surgery. Categorical variables are
    encoded without fitting anything: T/F -> 1/0, tumour size OC11..OC14 -> 1..4 (ordinal), Zubrod performance status
    PRZ0..PRZ2 -> 0..2 (ordinal), diagnosis code DGN -> one-hot."""
    import io
    from scipy.io import arff
    raw, _ = arff.loadarff(io.StringIO(open(os.path.join(DATA_DIR, 'ThoraricSurgery.arff')).read()))
    df = pd.DataFrame(raw)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.decode('utf-8')
    y = (df.pop('Risk1Yr') == 'T').astype(int).values
    for c in ['PRE7', 'PRE8', 'PRE9', 'PRE10', 'PRE11', 'PRE17', 'PRE19', 'PRE25', 'PRE30', 'PRE32']:
        df[c] = (df[c] == 'T').astype(int)
    df['PRE14'] = df['PRE14'].str[-1].astype(int) - 0            # OC11..OC14 -> 1..4
    df['PRE6'] = df['PRE6'].str[-1].astype(int)                   # PRZ0..PRZ2 -> 0..2
    dgn = pd.get_dummies(df.pop('DGN'), prefix='DGN').astype(int)
    df = pd.concat([df, dgn[sorted(dgn.columns)]], axis=1)
    return df.astype(float), y, dict(name='Thoracic Surgery (lung cancer)', short='THOR', real=True, binary=[],
                                     note='real, lung cancer, one-year mortality after lung resection')


def coimbra():
    """UCI Breast Cancer Coimbra: 116 women (64 breast-cancer patients, 52 healthy controls), nine anthropometric and
    routine blood-test variables. Positive class = patient."""
    df = pd.read_csv(os.path.join(DATA_DIR, 'dataR2.csv'))
    y = (df.pop('Classification') == 2).astype(int).values
    return df.astype(float), y, dict(name='Breast Cancer Coimbra', short='COIM', real=True, binary=[],
                                     note='real, breast cancer from routine blood analysis')


def wdbc():
    """Wisconsin Diagnostic Breast Cancer (UCI), as shipped with scikit-learn: 569 patients, 30 cytology features.
    Positive class = malignant."""
    d = load_breast_cancer(as_frame=True)
    X = d.data.copy()
    y = (d.target.values == 0).astype(int)                         # sklearn: 0 = malignant
    return X, y, dict(name='Wisconsin Breast Cancer (WDBC)', short='WDBC', real=True, binary=[],
                      note='real clinical (fine-needle aspirate features)')


def cervical():
    """UCI Cervical Cancer (Risk Factors), Hospital Universitario de Caracas: 858 patients, target = Biopsy.
    The three screening-test results (Hinselmann, Schiller, Citology) are excluded because they are near-proxies of
    the biopsy decision; two 'time since STD diagnosis' columns (>90% missing) are dropped. Remaining missing values
    ('?') are imputed inside each training fold, with missing-indicator features."""
    df = pd.read_csv(os.path.join(DATA_DIR, 'risk_factors_cervical_cancer.csv'), na_values='?')
    df = df.drop_duplicates().reset_index(drop=True)
    y = df.pop('Biopsy').astype(int).values
    df = df.drop(columns=['Hinselmann', 'Schiller', 'Citology',
                          'STDs: Time since first diagnosis', 'STDs: Time since last diagnosis'])
    df = df.loc[:, df.nunique(dropna=True) > 1]                    # constant columns carry no information
    return df.astype(float), y, dict(name='Cervical Cancer Risk Factors', short='CCRF', real=True, binary=[],
                                     note='real hospital records, missing values, highly imbalanced')


LOADERS = {'THOR': thoracic, 'WDBC': wdbc, 'COIM': coimbra, 'CCRF': cervical}


def describe():
    rows = []
    for k, f in LOADERS.items():
        X, y, info = f()
        rows.append(dict(dataset=info['name'], key=k, n=len(y), features=X.shape[1], positives=int(y.sum()),
                         positive_rate=round(100 * y.mean(), 1), missing_cells=int(X.isna().sum().sum()),
                         real=info['real'], note=info['note']))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    print(describe().to_string(index=False))
