"""
Entrenamiento con validación cruzada anidada (D15, D21) del modelo CNN-BiGRU (D18).

    /usr/bin/python3 code/scripts/entrenar_cv.py                       # corrida completa (~12 h)
    /usr/bin/python3 code/scripts/entrenar_cv.py --ensayo              # ensayo: 2 épocas, otra carpeta

Orden del procedimiento en cada pliegue externo k (D21):
  1. División: prueba externa k y entrenamiento externo k, ya fijados en code/configs/particion_cv.yaml (D15).
     La prueba externa no se usa hasta el paso 5.
  2. Balance: pesos por clase calculados SOLO con los sujetos de entrenamiento de cada ajuste (D15).
  3. Normalización: z-score por sujeto y canal al cargar (D16); no usa información de otros sujetos.
  4. Selección: cada configuración se entrena en los 4 pliegues internos; se elige configuración y n.º de
     épocas con la exactitud balanceada media de la validación interna (proyecto.evaluacion.elegir).
  5. Ajuste final y evaluación: se reentrena con todo el entrenamiento externo k durante esas épocas y
     recién entonces se predice la prueba externa k.
Al terminar los 5 pliegues: exactitud balanceada sobre las 46 predicciones, IC 95 % por bootstrap y
criterio de H1 (D19). Los 6 sujetos de D7 (serie cruda) no participan (D17).

Cada ajuste se guarda al terminar, así que si la corrida se interrumpe, al relanzarla continúa donde quedó.
Salida (fuera de git): data/processed/modelo_cv/  (o modelo_cv_ensayo/ con --ensayo).
"""
import argparse
import json
import os
import platform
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
from proyecto.evaluacion import bootstrap_ic, elegir, exactitud_balanceada, pesos_clase  # noqa: E402
from proyecto.modelo import CNNBiGRU  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def predecir(modelo, X, lote):
    modelo.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(modelo(torch.from_numpy(X[i:i + lote]).to(DEV))).cpu()
                          for i in range(0, len(X), lote)]).numpy()


def ajustar(Xtr, ytr, cfg, fijos, epocas, semilla, Xva=None, yva=None):
    """Entrena desde cero. Si hay validación, devuelve su curva por época (exactitud balanceada, pérdida)."""
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    modelo = CNNBiGRU(filtros=cfg["filtros"], oculto=cfg["oculto"], kernel=fijos["kernel"],
                      pools=tuple(fijos["pools"]), dropout=fijos["dropout"]).to(DEV)
    opt = torch.optim.AdamW(modelo.parameters(), lr=fijos["lr"], weight_decay=fijos["weight_decay"])
    w = torch.from_numpy(pesos_clase(ytr)).to(DEV)                       # paso 2: solo con este entrenamiento
    curva = {"ba": [], "perdida": []}
    for _ in range(epocas):
        modelo.train()
        for idx in np.array_split(rng.permutation(len(ytr)), int(np.ceil(len(ytr) / fijos["lote"]))):
            x = torch.from_numpy(Xtr[idx]).to(DEV)
            y = torch.from_numpy(ytr[idx]).float().to(DEV)
            perdida = torch.nn.functional.binary_cross_entropy_with_logits(modelo(x), y, weight=w[y.long()])
            opt.zero_grad(); perdida.backward(); opt.step()
        if Xva is not None:
            p = predecir(modelo, Xva, fijos["lote"])
            pc = np.clip(p, 1e-7, 1 - 1e-7)
            wv = pesos_clase(ytr)[yva]                                     # misma ponderación que el entrenamiento
            curva["perdida"].append(float(np.mean(-wv * (yva * np.log(pc) + (1 - yva) * np.log(1 - pc)))))
            curva["ba"].append(exactitud_balanceada(yva, (p >= 0.5).astype(int)))
    return modelo, curva


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensayo", action="store_true", help="2 épocas por ajuste, salida en modelo_cv_ensayo/")
    args = ap.parse_args()

    ent = yaml.safe_load(open(CODE / "configs/entrenamiento.yaml"))
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))
    ev = yaml.safe_load(open(CODE / "configs/evaluacion.yaml"))["umbral_h1"]
    fijos = dict(ent["fijos"])
    if args.ensayo:
        fijos["max_epocas"] = 2
    salida = ROOT / "data/processed" / ("modelo_cv_ensayo" if args.ensayo else "modelo_cv")
    (salida / "ajustes").mkdir(parents=True, exist_ok=True)

    X, y, sujetos = cargar_desarrollo(ROOT)                               # paso 3: normalización D16
    pos = {s: i for i, s in enumerate(sujetos)}
    print(f"{len(sujetos)} sujetos {X.shape} · dispositivo {DEV} · torch {torch.__version__} · máx. {fijos['max_epocas']} épocas")
    n_total = len(cv["pliegues"]) * (len(ent["configuraciones"]) * cv["k_interno"] + 1)
    hechos, t0 = 0, time.time()

    def avance(texto):
        nonlocal hechos
        hechos += 1
        transc = time.time() - t0
        linea = f"[{hechos}/{n_total}] {texto} · {transc / 60:.0f} min · faltan ~{transc / hechos * (n_total - hechos) / 60:.0f} min"
        print(linea, flush=True)
        with open(salida / "registro.txt", "a") as fh:                    # avance también en archivo
            fh.write(time.strftime("%Y-%m-%d %H:%M ") + linea + "\n")

    predicciones = []
    for pl in cv["pliegues"]:                                              # paso 1: división fijada en D15
        k = pl["pliegue"]
        entren = [str(s) for s in pl["entrenamiento"]]
        prueba = [str(s) for s in pl["prueba"]]
        assert not set(entren) & set(prueba)
        curvas = {}
        for cfg in ent["configuraciones"]:                                # paso 4: selección interna
            c = {"ba": [], "perdida": []}
            for j, val in enumerate(pl["validacion_interna"]):
                f = salida / "ajustes" / f"p{k}_{cfg['id']}_i{j}.json"
                if f.exists():
                    r = json.load(open(f))
                else:
                    val = [str(s) for s in val]
                    tr = [s for s in entren if s not in val]
                    it, iv = [pos[s] for s in tr], [pos[s] for s in val]
                    _, curva = ajustar(X[it], y[it], cfg, fijos, fijos["max_epocas"],
                                       scenario_seed("entrenamiento", k, cfg["id"], j), X[iv], y[iv])
                    r = {"pliegue": k, "config": cfg["id"], "interno": j, "entrenamiento": tr, "validacion": val, **curva}
                    json.dump(r, open(f, "w"))
                    avance(f"pliegue {k} · {cfg['id']} · interno {j} · mejor BA val {max(curva['ba']):.2f}")
                c["ba"].append(r["ba"]); c["perdida"].append(r["perdida"])
            curvas[cfg["id"]] = {"ba": np.array(c["ba"]), "perdida": np.array(c["perdida"])}
        cid, epocas, tabla = elegir(curvas)
        f = salida / "ajustes" / f"p{k}_final.json"
        if f.exists():
            r = json.load(open(f))
        else:                                                              # paso 5: ajuste final y prueba externa
            cfg = next(c for c in ent["configuraciones"] if c["id"] == cid)
            it, ip = [pos[s] for s in entren], [pos[s] for s in prueba]
            modelo, _ = ajustar(X[it], y[it], cfg, fijos, epocas, scenario_seed("entrenamiento", k, cid, "final"))
            p = predecir(modelo, X[ip], fijos["lote"])
            r = {"pliegue": k, "config": cid, "epocas": epocas, "seleccion": tabla,
                 "prueba": prueba, "y": y[ip].tolist(), "prob_mdd": p.tolist()}
            json.dump(r, open(f, "w"))
            torch.save(modelo.state_dict(), salida / f"modelo_p{k}.pt")      # para WindowSHAP (E2)
            avance(f"pliegue {k} · final {cid}, {epocas} épocas · BA prueba externa "
                   f"{exactitud_balanceada(y[ip], (p >= ent['umbral_clase']).astype(int)):.2f}")
        predicciones += [{"sujeto": s, "pliegue": k, "y": int(yy), "prob_mdd": float(pp), "config": r["config"], "epocas": r["epocas"]}
                         for s, yy, pp in zip(r["prueba"], r["y"], r["prob_mdd"])]

    # Resultado global sobre las 46 predicciones de prueba externa (D19)
    yy = np.array([d["y"] for d in predicciones])
    pred = (np.array([d["prob_mdd"] for d in predicciones]) >= ent["umbral_clase"]).astype(int)
    ba = exactitud_balanceada(yy, pred)
    lo, hi = bootstrap_ic(yy, pred, n=ev["n_bootstrap"], semilla=scenario_seed(ev["semilla_id"]))
    h1 = bool(ba >= ev["minimo"] and lo > ev["limite_inferior_ic_mayor_que"])
    resumen = {"exactitud_balanceada": ba, "ic95": [lo, hi], "h1_se_cumple": h1, "n_sujetos": len(yy),
               "sensibilidad_mdd": float(np.mean(pred[yy == 1] == 1)), "especificidad_hc": float(np.mean(pred[yy == 0] == 0)),
               "ensayo": args.ensayo, "torch": torch.__version__, "dispositivo": str(DEV),
               "python": platform.python_version(), "minutos": (time.time() - t0) / 60}
    json.dump({"resumen": resumen, "predicciones": predicciones}, open(salida / "resultados.json", "w"), indent=1)
    print(f"\nExactitud balanceada (46 sujetos): {ba:.3f} · IC 95 % [{lo:.3f}, {hi:.3f}] · "
          f"H1 (≥ {ev['minimo']} y IC > {ev['limite_inferior_ic_mayor_que']}): {'SE CUMPLE' if h1 else 'NO se cumple'}")
    if args.ensayo:
        print("ENSAYO con 2 épocas: este resultado NO se interpreta.")
    print(f"→ {salida.relative_to(ROOT)}/resultados.json")


if __name__ == "__main__":
    main()
