"""Tests de la secuencia espectral (D24)."""
import numpy as np

from proyecto.espectral import BANDAS, secuencia_espectral


def test_forma_serie_final():
    s = secuencia_espectral(np.random.default_rng(0).normal(size=(3, 74000)))
    assert s.shape == (74, 15) and np.isfinite(s).all()


def test_senal_de_10_hz_cae_en_alfa():
    t = np.arange(8 * 250) / 250
    x = np.sin(2 * np.pi * 10 * t)[None, :]
    s = secuencia_espectral(x)                      # (2 ventanas, 5 bandas · 1 canal)
    assert list(BANDAS)[int(np.argmax(s[0]))] == "alfa"
