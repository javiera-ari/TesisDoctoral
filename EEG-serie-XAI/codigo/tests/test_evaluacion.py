"""Tests de métricas y selección (D15, D19, D21)."""
import numpy as np

from proyecto.evaluacion import bootstrap_ic, elegir, exactitud_balanceada, pesos_clase


def test_exactitud_balanceada():
    y = np.array([0, 0, 0, 0, 1, 1])
    assert exactitud_balanceada(y, np.zeros(6)) == 0.5          # siempre HC = azar, aunque acierte 4/6
    assert exactitud_balanceada(y, y) == 1.0
    assert exactitud_balanceada(y, np.array([0, 0, 1, 1, 1, 0])) == 0.5


def test_pesos_clase():
    w = pesos_clase(np.array([0] * 21 + [1] * 16))
    assert np.allclose(w, [37 / 42, 37 / 32])


def test_elegir_configuracion_y_epoca():
    c = {"a": {"ba": np.array([[0.5, 0.7, 0.6], [0.5, 0.7, 0.6]]), "perdida": np.ones((2, 3))},
         "b": {"ba": np.array([[0.6, 0.6, 0.8], [0.6, 0.6, 0.8]]), "perdida": np.ones((2, 3))}}
    cid, ep, _ = elegir(c)
    assert (cid, ep) == ("b", 3)


def test_elegir_desempata_por_perdida():
    c = {"a": {"ba": np.full((2, 2), 0.7), "perdida": np.array([[0.6, 0.5], [0.6, 0.5]])}}
    assert elegir(c)[1] == 2


def test_bootstrap_contiene_estimacion():
    rng = np.random.default_rng(0)
    y = np.array([0] * 26 + [1] * 20)
    pred = np.where(rng.random(46) < 0.8, y, 1 - y)
    lo, hi = bootstrap_ic(y, pred, n=2000, semilla=1)
    assert lo <= exactitud_balanceada(y, pred) <= hi
