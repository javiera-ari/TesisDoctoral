"""CNN-BiGRU sobre la serie completa (D18)."""
import torch
import torch.nn.functional as F
from torch import nn


class CNNBiGRU(nn.Module):
    """Entrada (lote, 129, 74.000) → logit de MDD por sujeto.

    Tres bloques Conv1d + BatchNorm + GELU + MaxPool reducen el tiempo por el producto de `pools`
    (5·5·10 = 250 → 296 pasos ≈ 1 por segundo a 250 Hz). La BiGRU recorre esos pasos; el promedio de
    sus salidas en el tiempo pasa por Dropout y una capa lineal.

    El primer bloque se calcula en `trozos` partes de la serie (con un margen de kernel//2 muestras a
    cada lado), porque la GPU de Apple (MPS) no admite convoluciones de más de 65.536 muestras. El
    resultado es idéntico al de una sola convolución sobre toda la serie: cada trozo ve los mismos
    vecinos que vería sin cortar, y la normalización por lote se calcula sobre todos los trozos juntos.
    """

    def __init__(self, n_canales=129, filtros=32, kernel=11, pools=(5, 5, 10), oculto=32, dropout=0.5, trozos=2):
        super().__init__()
        self.trozos, self.margen, self.pools = trozos, kernel // 2, pools
        self.conv1 = nn.Conv1d(n_canales, filtros, kernel, padding=0, bias=False)
        self.bloque1 = nn.Sequential(nn.BatchNorm1d(filtros), nn.GELU(), nn.MaxPool1d(pools[0]))
        capas = []
        for p in pools[1:]:
            capas += [nn.Conv1d(filtros, filtros, kernel, padding=kernel // 2, bias=False),
                      nn.BatchNorm1d(filtros), nn.GELU(), nn.MaxPool1d(p)]
        self.resto = nn.Sequential(*capas)
        self.gru = nn.GRU(filtros, oculto, batch_first=True, bidirectional=True)
        self.salida = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * oculto, 1))

    def _primer_bloque(self, x):
        lote, _, largo = x.shape
        t, m = self.trozos, self.margen
        n = largo // t
        assert largo % t == 0 and n % self.pools[0] == 0, "el largo debe dividirse en trozos múltiplos del primer pool"
        partes = []
        for i in range(t):
            a, b = i * n - m, (i + 1) * n + m
            seg = x[:, :, max(a, 0):min(b, largo)]
            partes.append(F.pad(seg, (max(0, -a), max(0, b - largo))))   # ceros solo en los extremos de la serie
        z = self.bloque1(self.conv1(torch.cat(partes, dim=0)))           # (t·lote, filtros, n / pool)
        f, k = z.shape[1], z.shape[2]
        return z.reshape(t, lote, f, k).permute(1, 2, 0, 3).reshape(lote, f, t * k)

    def secuencia(self, x):
        """Salida de la CNN reordenada a (lote, pasos, filtros)."""
        return self.resto(self._primer_bloque(x)).transpose(1, 2)

    def forward(self, x):
        h, _ = self.gru(self.secuencia(x))
        return self.salida(h.mean(dim=1)).squeeze(1)


class BiGRUEspectral(nn.Module):
    """Entrada (lote, ventanas, 5 · 129) → logit de MDD por sujeto (D24).

    Proyección lineal de las 645 log-potencias de cada ventana de 4 s a `d` dimensiones, BiGRU sobre la
    secuencia de ventanas, promedio en el tiempo, Dropout y capa lineal. Cada paso de la secuencia es
    una ventana de 4 s, así que WindowSHAP opera directamente sobre ventanas del registro.
    """

    def __init__(self, n_entrada=645, d=16, oculto=16, dropout=0.5):
        super().__init__()
        self.proyeccion = nn.Sequential(nn.Dropout(0.2), nn.Linear(n_entrada, d), nn.GELU())
        self.gru = nn.GRU(d, oculto, batch_first=True, bidirectional=True)
        self.salida = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * oculto, 1))

    def forward(self, x):
        h, _ = self.gru(self.proyeccion(x))
        return self.salida(h.mean(dim=1)).squeeze(1)
