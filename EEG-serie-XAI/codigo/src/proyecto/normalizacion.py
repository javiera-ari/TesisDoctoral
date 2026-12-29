"""Normalización de la entrada del modelo (D16)."""
import numpy as np

EPS = 1e-6  # µV; evita dividir por cero si un canal fuese plano (hoy ninguno lo es, D4/D10)


def zscore_sujeto_canal(x):
    """Cada canal de un sujeto a media 0 y desviación estándar 1, con estadísticas de ese mismo sujeto.

    x: arreglo (canales, muestras). No usa información de otros sujetos, así que no hay fuga entre
    pliegues de la validación cruzada (D15). Devuelve float32.
    """
    x = np.asarray(x, dtype=np.float64)
    media = x.mean(axis=1, keepdims=True)
    de = x.std(axis=1, keepdims=True)
    return ((x - media) / np.maximum(de, EPS)).astype(np.float32)
