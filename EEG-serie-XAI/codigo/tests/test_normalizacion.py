"""Tests de la normalización de la entrada (D16)."""
import numpy as np

from proyecto.normalizacion import zscore_sujeto_canal


def test_media_cero_y_de_uno_por_canal():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 3.0, (129, 2000)) * np.linspace(1, 4, 129)[:, None]
    z = zscore_sujeto_canal(x)
    assert z.shape == x.shape and z.dtype == np.float32
    assert np.allclose(z.mean(axis=1), 0, atol=1e-5)
    assert np.allclose(z.std(axis=1), 1, atol=1e-4)


def test_no_depende_de_la_escala_del_sujeto():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, (4, 1000))
    assert np.allclose(zscore_sujeto_canal(x), zscore_sujeto_canal(7.5 * x + 3.0), atol=1e-5)


def test_canal_plano_no_genera_nan():
    x = np.zeros((2, 100)); x[1] = np.arange(100)
    z = zscore_sujeto_canal(x)
    assert np.isfinite(z).all() and np.allclose(z[0], 0)
