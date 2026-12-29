"""Reimplementación de AMCCBDep (Yan et al., 2025, Front. Psychiatry 16:1584474) para la replicación D25.

El artículo no publica código ni todos los hiperparámetros. Lo informado se respeta: tres ramas de
convolución temporal con núcleos de 250, 125 y 62 muestras (1, 0,5 y 0,248 · fs), convolución en
profundidad entre canales, atención ECA por rama, promedio (1, 8) tras concatenar, Conformer con 4
cabezas, BiGRU y capa final. Lo NO informado (filtros por rama F1 = 8, multiplicador D = 2, pooling
(1, 4) en cada rama, dimensión del Conformer = 3·F1·D = 48, expansión 4 del FFN, núcleo 7 del módulo
convolucional, 32 unidades GRU por sentido, dropout 0,25, promedio temporal de la BiGRU) se fijó antes
de entrenar y se declara en D25. La salida es un logit (equivalente a softmax de 2 clases).
"""
import math

import torch
from torch import nn


class ECA(nn.Module):
    """Efficient Channel Attention sobre mapas (lote, F, 1, T)."""

    def __init__(self, canales):
        super().__init__()
        k = int(abs((math.log2(canales) + 1) / 2))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        w = x.mean(dim=(2, 3))                                   # (lote, F)
        w = torch.sigmoid(self.conv(w.unsqueeze(1))).squeeze(1)
        return x * w[:, :, None, None]


class BloqueConformer(nn.Module):
    def __init__(self, d, cabezas=4, expansion=4, nucleo=7, dropout=0.25):
        super().__init__()
        ffn = lambda: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, expansion * d), nn.SiLU(), nn.Dropout(dropout),
                                    nn.Linear(expansion * d, d), nn.Dropout(dropout))
        self.ff1, self.ff2 = ffn(), ffn()
        self.ln_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, cabezas, dropout=dropout, batch_first=True)
        self.ln_conv = nn.LayerNorm(d)
        self.conv = nn.Sequential(nn.Conv1d(d, 2 * d, 1), nn.GLU(dim=1),
                                  nn.Conv1d(d, d, nucleo, padding=nucleo // 2, groups=d), nn.BatchNorm1d(d), nn.SiLU(),
                                  nn.Conv1d(d, d, 1), nn.Dropout(dropout))
        self.ln_fin = nn.LayerNorm(d)

    def forward(self, x):                                        # x: (lote, pasos, d)
        x = x + 0.5 * self.ff1(x)
        a = self.ln_att(x)
        x = x + self.att(a, a, a, need_weights=False)[0]
        x = x + self.conv(self.ln_conv(x).transpose(1, 2)).transpose(1, 2)
        return self.ln_fin(x + 0.5 * self.ff2(x))


class AMCCBDep(nn.Module):
    """Entrada (lote, canales, muestras) → logit de MDD por ventana."""

    def __init__(self, n_canales=16, F1=8, D=2, nucleos=(250, 125, 62), gru=32, dropout=0.25):
        super().__init__()
        self.ramas = nn.ModuleList()
        for k in nucleos:
            self.ramas.append(nn.Sequential(
                nn.Conv2d(1, F1, (1, k), padding="same", bias=False), nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F1 * D, (n_canales, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
                nn.AvgPool2d((1, 4)), nn.Dropout(dropout), ECA(F1 * D)))
        d = len(nucleos) * F1 * D
        self.pool = nn.AvgPool2d((1, 8))
        self.conformer = BloqueConformer(d, dropout=dropout)
        self.gru = nn.GRU(d, gru, batch_first=True, bidirectional=True)
        self.salida = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * gru, 1))

    def forward(self, x):
        x = x.unsqueeze(1)                                       # (lote, 1, canales, muestras)
        z = self.pool(torch.cat([r(x) for r in self.ramas], dim=1)).squeeze(2).transpose(1, 2)  # (lote, pasos, d)
        h, _ = self.gru(self.conformer(z))
        return self.salida(h.mean(dim=1)).squeeze(1)
