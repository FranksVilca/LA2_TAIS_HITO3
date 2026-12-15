"""Carga de los datasets NASA MDP (version limpia D'', Shepperd et al. 2013) y
preprocesamiento por fold sin fuga de datos.

Todo transformador (StandardScaler, PCA, MinMaxScaler) se ajusta SOLO con el
fold de entrenamiento y despues se aplica al fold de prueba.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
URL = ("https://raw.githubusercontent.com/klainfo/NASADefectDataset/master/"
       "CleanedData/MDP/D%27%27/{}.arff")


def load_dataset(name: str):
    """Devuelve X (metricas crudas, float) e y (1 = modulo defectuoso)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{name}.arff")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL.format(name), path)
    raw, _ = arff.loadarff(path)
    df = pd.DataFrame(raw)
    label = df.iloc[:, -1].apply(lambda v: v.decode() if isinstance(v, bytes) else str(v))
    y = label.str.strip().str.upper().isin(["Y", "TRUE", "YES"]).astype(int).values
    X = df.iloc[:, :-1].astype(float).values
    return X, y, list(df.columns[:-1])


def log_transform(X: np.ndarray) -> np.ndarray:
    """log1p sobre metricas no negativas (LOC, Halstead... son muy asimetricas)."""
    return np.log1p(np.clip(X, 0, None))


@dataclass
class FoldData:
    Ztr: np.ndarray   # PCA-k estandarizado (entrada de MLP y LogReg)
    Zte: np.ndarray
    Qtr: np.ndarray   # PCA-k escalado a [0, pi] (entrada del hibrido)
    Qte: np.ndarray
    Ftr: np.ndarray   # todas las metricas con log1p (entrada de RF)
    Fte: np.ndarray
    scaler: StandardScaler
    pca: PCA
    minmax: MinMaxScaler
    explained_var: float


def preprocess_fold(X: np.ndarray, tr: np.ndarray, te: np.ndarray, k: int, seed: int) -> FoldData:
    L = log_transform(X)
    sc = StandardScaler().fit(L[tr])
    pca = PCA(n_components=k, random_state=seed).fit(sc.transform(L[tr]))
    Ztr = pca.transform(sc.transform(L[tr]))
    Zte = pca.transform(sc.transform(L[te]))
    mm = MinMaxScaler(feature_range=(0, np.pi)).fit(Ztr)
    Qtr = mm.transform(Ztr)
    Qte = np.clip(mm.transform(Zte), 0, np.pi)   # recorte de los valores de prueba
    return FoldData(Ztr, Zte, Qtr, Qte, L[tr], L[te], sc, pca, mm,
                    float(pca.explained_variance_ratio_.sum()))
