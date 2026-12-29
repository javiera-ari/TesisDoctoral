"""WindowSHAP estacionario (Nayebi et al., 2023) para series multicanal (D26). Solo numpy.

Cada jugador es un par (canal, ventana temporal): la serie (canales, T) se divide en `n_ventanas`
tramos iguales, y un jugador "ausente" toma el valor de una línea base (promedio de ventanas de
fondo). Los valores de Shapley se estiman con KernelSHAP: coaliciones muestreadas según el núcleo de
Shapley (con pares complementarios) y mínimos cuadrados con la restricción de eficiencia
(la suma de los valores = f(x) − f(línea base)).
"""
import itertools
import math

import numpy as np


def peso_nucleo(M, s):
    """Peso del núcleo de Shapley para una coalición de tamaño s (0 < s < M)."""
    return (M - 1) / (math.comb(M, s) * s * (M - s))


def resolver(Z, fz, f0, fx, pesos=None):
    """Mínimos cuadrados ponderados con Σφ = fx − f0. Z: (K, M) coaliciones 0/1; fz: (K,)."""
    Z = np.asarray(Z, dtype=np.float64)
    w = np.ones(len(Z)) if pesos is None else np.asarray(pesos, dtype=np.float64)
    delta = fx - f0
    y = fz - f0 - Z[:, -1] * delta
    X = Z[:, :-1] - Z[:, [-1]]
    sw = np.sqrt(w)
    phi_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return np.append(phi_, delta - phi_.sum())


def muestrear_coaliciones(M, n, rng):
    """n coaliciones (n par): tamaños según el núcleo de Shapley, cada una con su complemento."""
    s = np.arange(1, M)
    p = (M - 1) / (s * (M - s)); p = p / p.sum()
    Z = np.zeros((n, M), dtype=np.uint8)
    for k in range(n // 2):
        idx = rng.choice(M, size=rng.choice(s, p=p), replace=False)
        Z[2 * k, idx] = 1
        Z[2 * k + 1] = 1 - Z[2 * k]
    return Z


def windowshap_estacionario(f, x, linea_base, n_ventanas, n_coaliciones, rng, lote=512):
    """Valores de Shapley de (canal, ventana) para una entrada x (C, T).

    f: función que recibe (lote, C, T) float32 y devuelve (lote,) — aquí, el logit de MDD.
    linea_base: (C, T), valor de los jugadores ausentes.
    Devuelve (C, n_ventanas) con Σ = f(x) − f(línea base).
    """
    C, T = x.shape
    assert T % n_ventanas == 0
    L = T // n_ventanas
    M = C * n_ventanas
    Z = muestrear_coaliciones(M, n_coaliciones, rng)
    dif = (x - linea_base).astype(np.float32)
    fz = []
    for i in range(0, len(Z), lote):
        m = Z[i:i + lote].reshape(-1, C, n_ventanas).repeat(L, axis=2).astype(np.float32)   # (lote, C, T)
        fz.append(f(linea_base[None].astype(np.float32) + m * dif[None]))
    fz = np.concatenate(fz)
    f0, fx = f(linea_base[None].astype(np.float32))[0], f(x[None].astype(np.float32))[0]
    return resolver(Z, fz, f0, fx).reshape(C, n_ventanas)


def shapley_exacto(v, M):
    """Shapley exacto por enumeración (solo para pruebas, M pequeño). v: función de un conjunto (tuple)."""
    phi = np.zeros(M)
    for i in range(M):
        otros = [j for j in range(M) if j != i]
        for r in range(M):
            for S in itertools.combinations(otros, r):
                w = math.factorial(r) * math.factorial(M - r - 1) / math.factorial(M)
                phi[i] += w * (v(tuple(sorted(S + (i,)))) - v(S))
    return phi


# ---------------------------------------------------------------------------------------------------
# Versiones para series largas (D28). Las coaliciones se generan y evalúan por lotes y no se guardan.
# ---------------------------------------------------------------------------------------------------

def _lotes_coaliciones(f, x, linea_base, n_ventanas, n_coaliciones, rng, lote):
    """Genera (X_lote, y_lote) del problema con eficiencia, como en `resolver`, sin guardar todo Z.

    Devuelve también f0 y fx. X_lote: (b, M − 1) float32 con valores en {−1, 0, 1}; y_lote: (b,) float64.
    """
    C, T = x.shape
    assert T % n_ventanas == 0 and lote % 2 == 0
    L, M = T // n_ventanas, C * n_ventanas
    base32 = linea_base.astype(np.float32)
    dif = (x - linea_base).astype(np.float32)
    f0, fx = float(f(base32[None])[0]), float(f(x[None].astype(np.float32))[0])
    delta = fx - f0
    def gen():
        hechas = 0
        while hechas < n_coaliciones:
            b = min(lote, n_coaliciones - hechas)
            b += b % 2
            Z = muestrear_coaliciones(M, b, rng)
            m = Z.reshape(-1, C, n_ventanas).repeat(L, axis=2).astype(np.float32)
            fz = np.asarray(f(base32[None] + m * dif[None]), dtype=np.float64)
            zl = Z[:, -1].astype(np.float32)
            X = Z[:, :-1].astype(np.float32) - zl[:, None]
            yield X, fz - f0 - zl.astype(np.float64) * delta
            hechas += b
    return gen(), f0, fx, M


def windowshap_acumulado(f, x, linea_base, n_ventanas, n_coaliciones, rng, lote=64, ridge=1e-8, dispositivo="cpu"):
    """KernelSHAP por ecuaciones normales acumuladas: XᵀX (M−1 × M−1) y Xᵀy se suman lote a lote.

    Para presupuestos con K ≥ M. Memoria dominada por XᵀX: (M − 1)² · 4 bytes en float32 (los productos
    de valores {−1, 0, 1} son enteros, así que la suma es exacta mientras K < 2²⁴). `ridge` es una
    regularización relativa mínima (λ = ridge · traza / M) para evitar matrices singulares.
    Devuelve (C, n_ventanas) con Σ = f(x) − f(línea base).
    """
    import torch
    lotes, f0, fx, M = _lotes_coaliciones(f, x, linea_base, n_ventanas, n_coaliciones, rng, lote)
    dev = torch.device(dispositivo)
    A = torch.zeros((M - 1, M - 1), dtype=torch.float32, device=dev)
    b = torch.zeros(M - 1, dtype=torch.float64)
    for X, y in lotes:
        Xt = torch.from_numpy(X).to(dev)
        A.addmm_(Xt.T, Xt)
        b += torch.from_numpy(X.T.astype(np.float64) @ y)
    A = A.cpu().double() if M < 20000 else A.cpu()
    del Xt
    lam = ridge * float(torch.diagonal(A).sum()) / (M - 1)
    A.diagonal().add_(lam)
    phi_ = torch.linalg.solve(A, b.to(A.dtype)).double().numpy()
    C = x.shape[0]
    return np.append(phi_, (fx - f0) - phi_.sum()).reshape(C, n_ventanas)


def windowshap_min_norma(f, x, linea_base, n_ventanas, n_coaliciones, rng, lote=64, ridge=1e-8):
    """KernelSHAP con presupuesto K < M: solución de norma mínima φ = Xᵀ (X Xᵀ + λI)⁻¹ y.

    Es lo que puede calcularse cuando el presupuesto no alcanza para identificar los M valores (el sistema
    tiene infinitas soluciones). Memoria: K × (M − 1) · 4 bytes. Devuelve (C, n_ventanas).
    """
    lotes, f0, fx, M = _lotes_coaliciones(f, x, linea_base, n_ventanas, n_coaliciones, rng, lote)
    K = n_coaliciones + n_coaliciones % 2
    X = np.empty((K, M - 1), dtype=np.float32); y = np.empty(K)
    i = 0
    for Xb, yb in lotes:                                 # se llena sin copias intermedias
        X[i:i + len(Xb)], y[i:i + len(Xb)] = Xb, yb
        i += len(Xb)
    X, y = X[:i], y[:i]
    G = (X @ X.T).astype(np.float64)
    G[np.diag_indices_from(G)] += ridge * np.trace(G) / len(G)
    phi_ = (X.T @ np.linalg.solve(G, y).astype(np.float32)).astype(np.float64)
    return np.append(phi_, (fx - f0) - phi_.sum()).reshape(x.shape[0], n_ventanas)


def memoria_matriz(M, n_coaliciones=None):
    """Bytes en float32 de la matriz que domina la memoria: XᵀX si K ≥ M, X si K < M."""
    if n_coaliciones is None or n_coaliciones >= M:
        return 4 * (M - 1) ** 2
    return 4 * n_coaliciones * (M - 1)


def presupuesto_shap(M):
    """Presupuesto por defecto de KernelExplainer (biblioteca shap, nsamples='auto'): 2M + 2048."""
    return 2 * M + 2048
