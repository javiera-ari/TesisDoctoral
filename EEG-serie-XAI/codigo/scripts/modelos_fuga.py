"""
Modelos para el análisis XAI de la fuga (D26). Reentrena y GUARDA los modelos que la replicación (D25)
no guardó, con las mismas semillas y particiones:

  A       : AMCCBDep con el protocolo del artículo (ventanas al azar), pliegue 0 de los 10.
  A_perm  : igual que A, pero con las etiquetas permutadas ENTRE SUJETOS (cada sujeto conserva una
            etiqueta para todas sus ventanas, sin relación con MDD/HC). Control: si el protocolo con fuga
            también "acierta" etiquetas sin sentido, lo que se aprende es la identidad.
  B_k     : AMCCBDep con nuestra CV anidada por sujeto, modelo final de cada pliegue externo k (épocas
            ya elegidas en D25, leídas de sus resultados).

    /usr/bin/python3 code/scripts/modelos_fuga.py [--ensayo]
Salida (fuera de git): data/processed/fuga_xai/modelos/
"""
import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "src"))
spec = importlib.util.spec_from_file_location("replica", CODE / "scripts/replica_amccbdep.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
from proyecto.datos import cargar_desarrollo, ventanas  # noqa: E402
from proyecto.evaluacion import exactitud_balanceada, pesos_clase  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402


def entrenar_articulo(W, yv, cfg, max_ep, semilla_modelo):
    """Pliegue 0 del protocolo del artículo, idéntico a D25 (partición, 80/20, parada temprana)."""
    pa, op = cfg["protocolo_articulo"], cfg["optimizacion"]
    rng = np.random.default_rng(scenario_seed("amccbdep", "articulo", "pliegues"))
    prueba = np.array_split(rng.permutation(len(yv)), pa["k"])[0]
    entren = np.setdiff1d(np.arange(len(yv)), prueba)
    r2 = np.random.default_rng(scenario_seed("amccbdep", "articulo", 0))
    entren = r2.permutation(entren)
    n_val = int(len(entren) * pa["validacion_parada"])
    val, tr = entren[:n_val], entren[n_val:]
    torch.manual_seed(semilla_modelo)
    modelo = R.nuevo_modelo(cfg)
    opt = torch.optim.Adam(modelo.parameters(), lr=op["lr"])
    mejor, estado, sin, ep = np.inf, None, 0, 0
    for ep in range(1, max_ep + 1):
        R.una_epoca(modelo, opt, W[tr], yv[tr], None, op["lote"], r2)
        p = np.clip(R.probs(modelo, W[val]), 1e-7, 1 - 1e-7)
        perd = float(np.mean(-(yv[val] * np.log(p) + (1 - yv[val]) * np.log(1 - p))))
        if perd < mejor:
            mejor, estado, sin = perd, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin += 1
            if sin >= pa["paciencia"]:
                break
    modelo.load_state_dict(estado)
    pred = (R.probs(modelo, W[prueba]) >= 0.5).astype(int)
    return modelo, {"epocas": ep, "exactitud_prueba": float(np.mean(pred == yv[prueba])),
                    "exactitud_balanceada_prueba": exactitud_balanceada(yv[prueba], pred),
                    "prueba": prueba.tolist(), "entrenamiento": tr.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensayo", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / "configs/replica_amccbdep.yaml"))
    salida = ROOT / "data/processed" / ("fuga_xai_ensayo" if args.ensayo else "fuga_xai") / "modelos"
    salida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y, sujetos = cargar_desarrollo(ROOT)
    idx = [R.CANALES.index(e) for e in cfg["electrodos"].values()]
    W = ventanas(X[:, idx, :], int(cfg["ventana_s"] * 250), int(cfg["paso_s"] * 250)); del X
    k = W.shape[0] // len(sujetos)
    max_a = 2 if args.ensayo else cfg["protocolo_articulo"]["max_epocas"]
    info = {"sujetos": sujetos, "y": y.tolist(), "ventanas_por_sujeto": k}

    # A: protocolo del artículo, pliegue 0
    if not (salida / "A.pt").exists():
        m, r = entrenar_articulo(W, np.repeat(y, k), cfg, max_a, scenario_seed("amccbdep", "articulo", 0, "modelo"))
        torch.save(m.state_dict(), salida / "A.pt"); json.dump(r, open(salida / "A.json", "w"))
        print(f"A: {r['epocas']} épocas · exactitud por ventana {r['exactitud_prueba']:.3f} · {(time.time()-t0)/60:.0f} min", flush=True)

    # A_perm: mismas ventanas y partición, etiquetas permutadas entre sujetos
    if not (salida / "A_perm.pt").exists():
        y_perm = np.random.default_rng(scenario_seed("fuga_xai", "etiquetas_permutadas")).permutation(y)
        m, r = entrenar_articulo(W, np.repeat(y_perm, k), cfg, max_a, scenario_seed("fuga_xai", "A_perm", "modelo"))
        r["y_permutadas"] = y_perm.tolist(); r["coinciden_con_reales"] = float(np.mean(y_perm == y))
        torch.save(m.state_dict(), salida / "A_perm.pt"); json.dump(r, open(salida / "A_perm.json", "w"))
        print(f"A_perm: {r['epocas']} épocas · exactitud por ventana (etiquetas permutadas) {r['exactitud_prueba']:.3f} · "
              f"{(time.time()-t0)/60:.0f} min", flush=True)

    # B_k: modelos finales de la CV anidada por sujeto (épocas elegidas en D25)
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))
    op = cfg["optimizacion"]; pos = {s: i for i, s in enumerate(sujetos)}
    for pl in cv["pliegues"]:
        kk = pl["pliegue"]
        if (salida / f"B_{kk}.pt").exists():
            continue
        epocas = 1 if args.ensayo else json.load(open(ROOT / "data/processed/replica_amccbdep/sujetos" / f"p{kk}_final.json"))["epocas"]
        entren = [str(s) for s in pl["entrenamiento"]]
        semilla = scenario_seed("amccbdep", "sujetos", kk, "final")
        torch.manual_seed(semilla); rng = np.random.default_rng(semilla)
        modelo = R.nuevo_modelo(cfg); opt = torch.optim.Adam(modelo.parameters(), lr=op["lr"])
        ys = y[[pos[s] for s in entren]]
        w = torch.from_numpy(pesos_clase(ys)).to(R.DEV)
        filas = np.concatenate([np.arange(pos[s] * k, (pos[s] + 1) * k) for s in entren])
        for _ in range(epocas):
            R.una_epoca(modelo, opt, W[filas], np.repeat(ys, k), w, op["lote"], rng)
        torch.save(modelo.state_dict(), salida / f"B_{kk}.pt")
        json.dump({"pliegue": kk, "epocas": epocas, "prueba": [str(s) for s in pl["prueba"]]}, open(salida / f"B_{kk}.json", "w"))
        print(f"B_{kk}: {epocas} épocas · {(time.time()-t0)/60:.0f} min", flush=True)
    json.dump(info, open(salida / "info.json", "w"))
    print(f"→ {salida.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
