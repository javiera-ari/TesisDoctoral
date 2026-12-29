"""Secuencia espectral por ventana para la BiGRU espectral (D24). Solo numpy."""
import numpy as np

BANDAS = {"delta": (1, 4), "theta": (4, 8), "alfa": (8, 13), "beta": (13, 30), "gamma": (30, 40)}


def secuencia_espectral(x, sfreq=250, ventana_s=4, sub_s=2):
    """x (canales, muestras) → (n_ventanas, 5 · canales): log10 de la potencia por banda en cada ventana.

    Ventanas de `ventana_s` sin traslape (la misma grilla de 4 s del marcado de artefactos). Dentro de
    cada ventana, periodograma de Welch con subventanas Hann de `sub_s` y 50 % de traslape (3 por
    ventana de 4 s), resolución de 0,5 Hz. Orden de las columnas: banda mayor, luego canal
    (columna = banda · canales + canal).
    """
    c, n = x.shape
    nv, ns, paso = int(ventana_s * sfreq), int(sub_s * sfreq), int(sub_s * sfreq) // 2
    k = n // nv
    v = x[:, :k * nv].reshape(c, k, nv).astype(np.float64)                     # (c, k, nv)
    sub = np.lib.stride_tricks.sliding_window_view(v, ns, axis=2)[:, :, ::paso, :]  # (c, k, 3, ns)
    sub = sub - sub.mean(axis=3, keepdims=True)
    P = (np.abs(np.fft.rfft(sub * np.hanning(ns), axis=3)) ** 2).mean(axis=2)   # (c, k, f)
    f = np.fft.rfftfreq(ns, 1 / sfreq)
    bandas = [P[:, :, (f >= lo) & (f < hi)].sum(axis=2) for lo, hi in BANDAS.values()]  # 5 × (c, k)
    return np.log10(np.concatenate(bandas, axis=0).T + 1e-12).astype(np.float32)        # (k, 5c)
