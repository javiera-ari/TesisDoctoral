"""Tests de forma del modelo (D18). Se omiten si PyTorch no está instalado."""
import pytest

torch = pytest.importorskip("torch")
from proyecto.modelo import CNNBiGRU  # noqa: E402


def test_formas():
    m = CNNBiGRU().eval()
    x = torch.randn(2, 129, 74000)
    assert m.secuencia(x).shape == (2, 296, 32)      # 74.000 / 250 = 296 pasos ≈ 1 por segundo
    assert m(x).shape == (2,)


def test_pocos_parametros():
    n = sum(p.numel() for p in CNNBiGRU().parameters())
    assert n < 150_000, n


def test_trozos_equivalen_a_convolucion_completa():
    """El primer bloque por trozos da lo mismo que una convolución sobre la serie entera (en CPU)."""
    torch.manual_seed(0)
    m = CNNBiGRU(trozos=2).eval()
    x = torch.randn(1, 129, 74000)
    completo = m.bloque1(torch.nn.functional.conv1d(x, m.conv1.weight, padding=m.margen))
    assert torch.allclose(m._primer_bloque(x), completo, atol=1e-5)


def test_bigru_espectral():
    from proyecto.modelo import BiGRUEspectral
    m = BiGRUEspectral().eval()
    assert m(torch.randn(3, 74, 645)).shape == (3,)
    assert sum(p.numel() for p in m.parameters()) < 20_000


def test_amccbdep():
    from proyecto.amccbdep import AMCCBDep
    m = AMCCBDep().eval()
    assert m(torch.randn(2, 16, 1000)).shape == (2,)
    assert sum(p.numel() for p in m.parameters()) < 150_000
