"""Tests de WindowSHAP (D26): KernelSHAP con todas las coaliciones = Shapley exacto; eficiencia."""
import itertools

import numpy as np

from proyecto.windowshap import peso_nucleo, resolver, shapley_exacto, windowshap_estacionario


def juego(S):
    # función no aditiva: efectos simples + una interacción
    a = [1.0, -2.0, 0.5, 3.0, 0.0]
    s = set(S)
    return sum(a[i] for i in s) + (2.0 if {0, 3} <= s else 0.0)


def test_kernelshap_completo_es_exacto():
    M = 5
    Z, fz, w = [], [], []
    for r in range(1, M):
        for S in itertools.combinations(range(M), r):
            z = np.zeros(M); z[list(S)] = 1
            Z.append(z); fz.append(juego(S)); w.append(peso_nucleo(M, r))
    phi = resolver(np.array(Z), np.array(fz), juego(()), juego(tuple(range(M))), np.array(w))
    assert np.allclose(phi, shapley_exacto(juego, M), atol=1e-9)


def test_windowshap_eficiencia_y_modelo_lineal():
    rng = np.random.default_rng(0)
    C, T, W = 3, 40, 4
    pesos = rng.normal(size=(C, T))
    f = lambda X: (X * pesos).sum(axis=(1, 2))
    x, base = rng.normal(size=(C, T)), np.zeros((C, T))
    phi = windowshap_estacionario(f, x, base, W, 400, rng)
    assert np.isclose(phi.sum(), f(x[None])[0] - f(base[None])[0], atol=1e-6)
    esperado = (x * pesos).reshape(C, W, T // W).sum(axis=2)      # en un modelo lineal, Shapley = contribución exacta
    assert np.allclose(phi, esperado, atol=1e-6)


def _modelo_lineal(rng, C, T):
    pesos = rng.normal(size=(C, T))
    return pesos, (lambda X: (X * pesos).sum(axis=(1, 2)))


def test_acumulado_igual_a_resolver_y_exacto_en_lineal():
    pytest = __import__("pytest"); pytest.importorskip("torch")
    from proyecto.windowshap import windowshap_acumulado
    rng = np.random.default_rng(1)
    C, T, W = 3, 60, 5                                   # M = 15
    pesos, f = _modelo_lineal(rng, C, T)
    x, base = rng.normal(size=(C, T)), np.zeros((C, T))
    phi = windowshap_acumulado(f, x, base, W, 200, np.random.default_rng(2), lote=32)
    assert np.isclose(phi.sum(), f(x[None])[0], atol=1e-6)
    assert np.allclose(phi, (x * pesos).reshape(C, W, T // W).sum(axis=2), atol=1e-5)


def test_acumulado_equivale_a_minimos_cuadrados_con_interaccion():
    pytest = __import__("pytest"); pytest.importorskip("torch")
    from proyecto.windowshap import _lotes_coaliciones, windowshap_acumulado
    rng = np.random.default_rng(3)
    C, T, W = 2, 40, 4                                   # M = 8
    f = lambda X: X[:, 0, :10].sum(axis=1) * X[:, 1, 30:].sum(axis=1) + X.sum(axis=(1, 2))
    x, base = rng.normal(size=(C, T)), np.zeros((C, T))
    phi = windowshap_acumulado(f, x, base, W, 300, np.random.default_rng(4), lote=50, ridge=0)
    lotes, f0, fx, M = _lotes_coaliciones(f, x, base, W, 300, np.random.default_rng(4), 50)
    Xs, ys = zip(*lotes)
    ref = np.linalg.lstsq(np.concatenate(Xs).astype(np.float64), np.concatenate(ys), rcond=None)[0]
    assert np.allclose(phi.ravel()[:-1], ref, atol=1e-6)
    assert np.isclose(phi.sum(), fx - f0, atol=1e-6)


def test_min_norma_eficiencia_y_memoria():
    from proyecto.windowshap import memoria_matriz, presupuesto_shap, windowshap_min_norma
    rng = np.random.default_rng(5)
    C, T, W = 4, 80, 20                                  # M = 80 > K = 40
    pesos, f = _modelo_lineal(rng, C, T)
    x, base = rng.normal(size=(C, T)), np.zeros((C, T))
    phi = windowshap_min_norma(f, x, base, W, 40, rng, lote=20)
    assert phi.shape == (C, W) and np.isclose(phi.sum(), f(x[None])[0], atol=1e-6)
    assert memoria_matriz(80) == 4 * 79 ** 2 and memoria_matriz(80, 40) == 4 * 40 * 79
    assert presupuesto_shap(1032) == 4112
