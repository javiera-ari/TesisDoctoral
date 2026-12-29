"""
Segundo intento de modelo DL (D23): CNN-BiGRU sobre segmentos de 8 s, con predicción por sujeto como
promedio de las probabilidades de sus 37 segmentos.

    /usr/bin/python3 code/scripts/entrenar_cv_segmentos.py --ensayo   # 2 épocas, carpeta aparte
    /usr/bin/python3 code/scripts/entrenar_cv_segmentos.py            # corrida completa (~4–6 h)

Motivación: la CNN-BiGRU sobre la serie completa (D18) mostró sobreajuste (36 sujetos por
entrenamiento); el diagnóstico lineal (D22) mostró señal espectral (p = 0,04). Con segmentos, cada
entrenamiento pasa de ~36 a ~1.330 ejemplos.

Mismo orden que D21 en cada pliegue externo:
  1. División (D15): todos los segmentos de un sujeto quedan en el mismo pliegue; la prueba externa no
     se usa hasta el paso 5.
  2. Balance: pesos por clase calculados solo con los sujetos de entrenamiento de cada ajuste.
  3. Normalización (D16) por sujeto y canal sobre la serie completa, antes de segmentar.
  4. Selección en el ciclo interno: configuración y épocas por exactitud balanceada POR SUJETO media.
  5. Ajuste final con todo el entrenamiento externo y predicción de la prueba externa.
Se guarda cada ajuste; si se interrumpe, continúa donde quedó. Salida fuera de git.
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
from proyecto.datos import cargar_desarrollo, segmentar  # noqa: E402
from proyecto.evaluacion import bootstrap_ic, elegir, exactitud_balanceada, pesos_clase  # noqa: E402
from proyecto.modelo import CNNBiGRU  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def prob_sujetos(modelo, S, k, lote):
    """Probabilidad de MDD por sujeto = promedio de sus k segmentos (S ordenado por sujeto)."""
    modelo.eval()
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(modelo(torch.from_numpy(S[i:i + lote]).to(DEV))).cpu()
                       for i in range(0, len(S), lote)]).numpy()
    return p.reshape(-1, k).mean(axis=1), p


def ajustar(Str, ytr_suj, k, cfg, fijos, epocas, semilla, Sva=None, yva_suj=None):
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    modelo = CNNBiGRU(filtros=cfg["filtros"], oculto=cfg["oculto"], kernel=fijos["kernel"],
                      pools=tuple(fijos["pools"]), dropout=fijos["dropout"], trozos=1).to(DEV)
    opt = torch.optim.AdamW(modelo.parameters(), lr=fijos["lr"], weight_decay=fijos["weight_decay"])
    w_np = pesos_clase(ytr_suj)                                            # paso 2: con los sujetos de entrenamiento
    w = torch.from_numpy(w_np).to(DEV)
    yseg = np.repeat(ytr_suj, k)
    curva = {"ba": [], "perdida": []}
    for _ in range(epocas):
        modelo.train()
        for idx in np.array_split(rng.permutation(len(yseg)), int(np.ceil(len(yseg) / fijos["lote"]))):
            x = torch.from_numpy(Str[idx]).to(DEV)
            y = torch.from_numpy(yseg[idx]).float().to(DEV)
            perdida = torch.nn.functional.binary_cross_entropy_with_logits(modelo(x), y, weight=w[y.long()])
            opt.zero_grad(); perdida.backward(); opt.step()
        if Sva is not None:
            p, _ = prob_sujetos(modelo, Sva, k, 4 * fijos["lote"])
            pc = np.clip(p, 1e-7, 1 - 1e-7)
            curva["perdida"].append(float(np.mean(-w_np[yva_suj] * (yva_suj * np.log(pc) + (1 - yva_suj) * np.log(1 - pc)))))
            curva["ba"].append(exactitud_balanceada(yva_suj, (p >= 0.5).astype(int)))
    return modelo, curva


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensayo", action="store_true")
    args = ap.parse_args()
    ent = yaml.safe_load(open(CODE / "configs/entrenamiento_segmentos.yaml"))
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))
    ev = yaml.safe_load(open(CODE / "configs/evaluacion.yaml"))["umbral_h1"]
    fijos = dict(ent["fijos"])
    if args.ensayo:
        fijos["max_epocas"] = 2
    salida = ROOT / "data/processed" / ("modelo_cv_segmentos_ensayo" if args.ensayo else "modelo_cv_segmentos")
    (salida / "ajustes").mkdir(parents=True, exist_ok=True)

    X, y, sujetos = cargar_desarrollo(ROOT)                                # paso 3 (D16), antes de segmentar
    largo = int(ent["segmento_s"] * 250)
    k = X.shape[2] // largo
    S = segmentar(X, largo); del X                                         # (46·37, 129, 2000)
    pos = {s: i for i, s in enumerate(sujetos)}
    filas = lambda ids: np.concatenate([np.arange(pos[s] * k, (pos[s] + 1) * k) for s in ids])
    print(f"{len(sujetos)} sujetos · {k} segmentos de {ent['segmento_s']} s c/u · {S.shape} · {DEV} · máx. {fijos['max_epocas']} épocas", flush=True)

    n_total = len(cv["pliegues"]) * (len(ent["configuraciones"]) * cv["k_interno"] + 1)
    hechos, t0 = 0, time.time()

    def avance(texto):
        nonlocal hechos
        hechos += 1
        tr = time.time() - t0
        linea = f"[{hechos}/{n_total}] {texto} · {tr / 60:.0f} min · faltan ~{tr / hechos * (n_total - hechos) / 60:.0f} min"
        print(linea, flush=True)
        with open(salida / "registro.txt", "a") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M ") + linea + "\n")

    predicciones = []
    for pl in cv["pliegues"]:                                              # paso 1
        kk = pl["pliegue"]
        entren, prueba = [str(s) for s in pl["entrenamiento"]], [str(s) for s in pl["prueba"]]
        assert not set(entren) & set(prueba)
        curvas = {}
        for cfg in ent["configuraciones"]:                                # paso 4
            c = {"ba": [], "perdida": []}
            for j, val in enumerate(pl["validacion_interna"]):
                f = salida / "ajustes" / f"p{kk}_{cfg['id']}_i{j}.json"
                if f.exists():
                    r = json.load(open(f))
                else:
                    val = [str(s) for s in val]
                    tr = [s for s in entren if s not in val]
                    _, curva = ajustar(S[filas(tr)], y[[pos[s] for s in tr]], k, cfg, fijos, fijos["max_epocas"],
                                       scenario_seed("segmentos", kk, cfg["id"], j), S[filas(val)], y[[pos[s] for s in val]])
                    r = {"pliegue": kk, "config": cfg["id"], "interno": j, "entrenamiento": tr, "validacion": val, **curva}
                    json.dump(r, open(f, "w"))
                    avance(f"pliegue {kk} · {cfg['id']} · interno {j} · mejor BA val {max(curva['ba']):.2f}")
                c["ba"].append(r["ba"]); c["perdida"].append(r["perdida"])
            curvas[cfg["id"]] = {"ba": np.array(c["ba"]), "perdida": np.array(c["perdida"])}
        cid, epocas, tabla = elegir(curvas)
        f = salida / "ajustes" / f"p{kk}_final.json"
        if f.exists():
            r = json.load(open(f))
        else:                                                              # paso 5
            cfg = next(c for c in ent["configuraciones"] if c["id"] == cid)
            modelo, _ = ajustar(S[filas(entren)], y[[pos[s] for s in entren]], k, cfg, fijos, epocas,
                                scenario_seed("segmentos", kk, cid, "final"))
            p, pseg = prob_sujetos(modelo, S[filas(prueba)], k, 4 * fijos["lote"])
            yp = y[[pos[s] for s in prueba]]
            r = {"pliegue": kk, "config": cid, "epocas": epocas, "seleccion": tabla, "prueba": prueba,
                 "y": yp.tolist(), "prob_mdd": p.tolist(), "prob_segmentos": pseg.reshape(-1, k).tolist()}
            json.dump(r, open(f, "w"))
            torch.save(modelo.state_dict(), salida / f"modelo_p{kk}.pt")
            avance(f"pliegue {kk} · final {cid}, {epocas} épocas · BA prueba externa "
                   f"{exactitud_balanceada(yp, (p >= ent['umbral_clase']).astype(int)):.2f}")
        predicciones += [{"sujeto": s, "pliegue": kk, "y": int(a), "prob_mdd": float(b), "config": r["config"], "epocas": r["epocas"]}
                         for s, a, b in zip(r["prueba"], r["y"], r["prob_mdd"])]

    yy = np.array([d["y"] for d in predicciones])
    pred = (np.array([d["prob_mdd"] for d in predicciones]) >= ent["umbral_clase"]).astype(int)
    ba = exactitud_balanceada(yy, pred)
    lo, hi = bootstrap_ic(yy, pred, n=ev["n_bootstrap"], semilla=scenario_seed(ev["semilla_id"], "segmentos"))
    nulo_f = ROOT / "data/processed/modelo_lineal/resultados.json"
    p_perm = None
    if nulo_f.exists():
        nulo = np.array(json.load(open(nulo_f))["nulo"])
        p_perm = float((1 + np.sum(nulo >= ba)) / (1 + len(nulo)))           # referencia: nulo del diseño (D22)
    resumen = {"exactitud_balanceada": ba, "ic95": [lo, hi], "h1_se_cumple": bool(ba >= ev["minimo"] and lo > ev["limite_inferior_ic_mayor_que"]),
               "p_frente_al_nulo_D22": p_perm, "sensibilidad_mdd": float(np.mean(pred[yy == 1] == 1)),
               "especificidad_hc": float(np.mean(pred[yy == 0] == 0)), "n_sujetos": len(yy), "ensayo": args.ensayo,
               "torch": torch.__version__, "dispositivo": str(DEV), "python": platform.python_version(), "minutos": (time.time() - t0) / 60}
    json.dump({"resumen": resumen, "predicciones": predicciones}, open(salida / "resultados.json", "w"), indent=1)
    print(f"\nExactitud balanceada (46 sujetos): {ba:.3f} · IC 95 % [{lo:.3f}, {hi:.3f}]"
          + (f" · p frente al nulo {p_perm:.3f}" if p_perm is not None else "")
          + f" · H1: {'SE CUMPLE' if resumen['h1_se_cumple'] else 'NO se cumple'}")
    if args.ensayo:
        print("ENSAYO con 2 épocas: este resultado NO se interpreta.")
    print(f"→ {salida.relative_to(ROOT)}/resultados.json")


if __name__ == "__main__":
    main()
