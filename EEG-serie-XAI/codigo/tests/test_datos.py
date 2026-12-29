"""Tests de la segmentación (D23)."""
import numpy as np

from proyecto.datos import segmentar


def test_segmentar_orden_y_contenido():
    X = np.arange(2 * 3 * 20, dtype=np.float32).reshape(2, 3, 20)
    S = segmentar(X, 5)
    assert S.shape == (8, 3, 5)
    for i in range(2):
        for j in range(4):
            assert np.array_equal(S[i * 4 + j], X[i, :, j * 5:(j + 1) * 5])


def test_serie_final_da_37_segmentos_de_8_s():
    assert segmentar(np.zeros((1, 2, 74000), dtype=np.float32), 2000).shape == (37, 2, 2000)


def test_ventanas_con_traslape():
    from proyecto.datos import ventanas
    X = np.arange(2 * 3 * 20, dtype=np.float32).reshape(2, 3, 20)
    V = ventanas(X, 8, 4)                       # k = (20 - 8) // 4 + 1 = 4
    assert V.shape == (8, 3, 8)
    assert np.array_equal(V[1 * 4 + 2], X[1, :, 8:16])
    assert ventanas(np.zeros((1, 2, 74000), dtype=np.float32), 1000, 250).shape == (293, 2, 1000)
