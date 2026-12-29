"""Carga de las series de desarrollo para el modelo (D13–D16)."""
from pathlib import Path

import numpy as np
import pandas as pd

from proyecto.normalizacion import zscore_sujeto_canal

ETIQUETA = {"HC": 0, "MDD": 1}


def cargar_desarrollo(raiz, sujetos=None):
    """Lee data/processed/continuo_final/<sujeto>.npy (129 × 74.000), normaliza (D16) y devuelve
    X (n, 129, 74000) float32, y (n,) int64 y la lista de sujetos en el mismo orden."""
    raiz = Path(raiz)
    tabla = pd.read_csv(raiz / "data/processed/desarrollo_final.csv", dtype={"sujeto": str}).set_index("sujeto")
    sujetos = list(tabla.index) if sujetos is None else [str(s) for s in sujetos]
    X = np.stack([zscore_sujeto_canal(np.load(raiz / "data/processed/continuo_final" / f"{s}.npy")) for s in sujetos])
    y = np.array([ETIQUETA[tabla.loc[s, "grupo"]] for s in sujetos], dtype=np.int64)
    return X, y, sujetos


def segmentar(X, largo):
    """(n, canales, L) → (n · k, canales, largo), k = L // largo segmentos sin traslape por sujeto (D23).

    El segmento j del sujeto i queda en la fila i · k + j y corresponde a X[i, :, j·largo:(j+1)·largo].
    """
    n, c, L = X.shape
    k = L // largo
    return np.ascontiguousarray(X[:, :, :k * largo].reshape(n, c, k, largo).transpose(0, 2, 1, 3)).reshape(n * k, c, largo)


def ventanas(X, largo, paso):
    """(n, canales, L) → (n · k, canales, largo) con ventanas de `largo` cada `paso` muestras (con traslape).

    k = (L - largo) // paso + 1. La ventana j del sujeto i queda en la fila i · k + j (D25).
    """
    n, c, L = X.shape
    k = (L - largo) // paso + 1
    v = np.lib.stride_tricks.sliding_window_view(X, largo, axis=2)[:, :, ::paso, :][:, :, :k, :]   # (n, c, k, largo)
    return np.ascontiguousarray(v.transpose(0, 2, 1, 3)).reshape(n * k, c, largo)
