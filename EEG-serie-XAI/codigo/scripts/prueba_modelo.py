"""
Prueba de humo del modelo CNN-BiGRU (D18): mide tiempo y memoria en un solo pliegue interno.

    /usr/bin/python3 code/scripts/prueba_modelo.py --epocas 3

Entrena con el pliegue externo 0 (D15), usando su validación interna 0 como validación. No toca la
prueba externa de ningún pliegue ni los 6 sujetos de D7. No guarda modelos: solo imprime.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "src"))
from proyecto.datos import cargar_desarrollo  # noqa: E402
from proyecto.modelo import CNNBiGRU  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402


def exactitud_balanceada(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in (0, 1)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=3)
    ap.add_argument("--lote", type=int, default=4)
    args = ap.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(scenario_seed("prueba_modelo"))
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))["pliegues"][0]
    val_ids = [str(s) for s in cv["validacion_interna"][0]]
    tr_ids = [str(s) for s in cv["entrenamiento"] if str(s) not in val_ids]
    assert not set(tr_ids + val_ids) & {str(s) for s in cv["prueba"]}

    t0 = time.time()
    Xtr, ytr, _ = cargar_desarrollo(ROOT, tr_ids)
    Xva, yva, _ = cargar_desarrollo(ROOT, val_ids)
    print(f"Datos: entrenamiento {Xtr.shape} (MDD {ytr.sum()}/{len(ytr)}), validación {Xva.shape} "
          f"(MDD {yva.sum()}/{len(yva)}) · carga {time.time() - t0:.0f} s · dispositivo {dev}")

    modelo = CNNBiGRU().to(dev)
    print(f"Parámetros: {sum(p.numel() for p in modelo.parameters()):,}")
    pesos = cv["pesos_clase"]
    w = torch.tensor([pesos["HC"], pesos["MDD"]], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-2)
    rng = np.random.default_rng(scenario_seed("prueba_modelo", "lotes"))

    for ep in range(1, args.epocas + 1):
        t1 = time.time(); modelo.train(); perdida = []
        for idx in np.array_split(rng.permutation(len(ytr)), int(np.ceil(len(ytr) / args.lote))):
            x = torch.from_numpy(Xtr[idx]).to(dev); y = torch.from_numpy(ytr[idx]).float().to(dev)
            l = torch.nn.functional.binary_cross_entropy_with_logits(modelo(x), y, weight=w[y.long()])
            opt.zero_grad(); l.backward(); opt.step(); perdida.append(l.item())
        modelo.eval()
        with torch.no_grad():
            pr = torch.cat([torch.sigmoid(modelo(torch.from_numpy(Xva[i:i + args.lote]).to(dev))).cpu()
                            for i in range(0, len(yva), args.lote)]).numpy()
        mem = torch.mps.driver_allocated_memory() / 2**30 if dev.type == "mps" else float("nan")
        print(f"época {ep}: pérdida entrenamiento {np.mean(perdida):.3f} · exactitud balanceada validación "
              f"{exactitud_balanceada(yva, (pr > 0.5).astype(int)):.2f} · {time.time() - t1:.0f} s · memoria GPU {mem:.1f} GB")


if __name__ == "__main__":
    main()
