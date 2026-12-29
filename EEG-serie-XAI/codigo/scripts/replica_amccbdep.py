"""
Replicación de AMCCBDep (D25) bajo dos protocolos, sobre los mismos 46 sujetos de desarrollo.

    /usr/bin/python3 code/scripts/replica_amccbdep.py --protocolo articulo [--ensayo]
    /usr/bin/python3 code/scripts/replica_amccbdep.py --protocolo sujetos  [--ensayo]

(a) articulo: como Yan et al. (2025): las ventanas de 4 s (75 % de traslape) de todos los sujetos se
    reparten AL AZAR en 10 pliegues, así que ventanas casi idénticas de una misma persona quedan en
    entrenamiento y en prueba. Parada temprana con 80/20 al azar. Métrica por ventana.
(b) sujetos: nuestro protocolo (D15, D21): CV anidada por sujeto, mismo orden de 5 pasos; épocas
    elegidas en el ciclo interno; probabilidad del sujeto = promedio de sus 293 ventanas; criterio H1 (D19).
Mismas entradas en ambos: continuo_final (4–300 s, ICA), normalización D16, 16 electrodos del artículo.
Se guarda cada ajuste; si se interrumpe, continúa. Salida fuera de git.
"""
import argparse
import copy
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
from proyecto.amccbdep import AMCCBDep  # noqa: E402
from proyecto.datos import cargar_desarrollo, ventanas  # noqa: E402
from proyecto.evaluacion import bootstrap_ic, elegir, exactitud_balanceada, pesos_clase  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CANALES = [f"E{i}" for i in range(1, 129)] + ["Cz"]


def nuevo_modelo(cfg):
    m = cfg["modelo"]
    return AMCCBDep(n_canales=len(cfg["electrodos"]), F1=m["F1"], D=m["D"], nucleos=tuple(m["nucleos"]),
                    gru=m["gru"], dropout=m["dropout"]).to(DEV)


def probs(modelo, W, lote=256):
    modelo.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(modelo(torch.from_numpy(W[i:i + lote]).to(DEV))).cpu()
                          for i in range(0, len(W), lote)]).numpy()


def una_epoca(modelo, opt, W, y, w, lote, rng):
    modelo.train()
    for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / lote))):
        x = torch.from_numpy(W[idx]).to(DEV)
        t = torch.from_numpy(y[idx]).float().to(DEV)
        peso = None if w is None else w[t.long()]
        perdida = torch.nn.functional.binary_cross_entropy_with_logits(modelo(x), t, weight=peso)
        opt.zero_grad(); perdida.backward(); opt.step()


def protocolo_articulo(W, yv, cfg, salida, ensayo, avance):
    pa, op = cfg["protocolo_articulo"], cfg["optimizacion"]
    max_ep = 2 if ensayo else pa["max_epocas"]
    rng = np.random.default_rng(scenario_seed("amccbdep", "articulo", "pliegues"))
    pliegues = np.array_split(rng.permutation(len(yv)), pa["k"])
    filas = []
    for k, prueba in enumerate(pliegues):
        f = salida / f"pliegue{k}.json"
        if f.exists():
            filas.append(json.load(open(f))); continue
        entren = np.setdiff1d(np.arange(len(yv)), prueba)
        r2 = np.random.default_rng(scenario_seed("amccbdep", "articulo", k))
        entren = r2.permutation(entren)
        n_val = int(len(entren) * pa["validacion_parada"])
        val, tr = entren[:n_val], entren[n_val:]
        torch.manual_seed(scenario_seed("amccbdep", "articulo", k, "modelo"))
        modelo = nuevo_modelo(cfg)
        opt = torch.optim.Adam(modelo.parameters(), lr=op["lr"])
        mejor, mejor_estado, sin_mejora, ep = np.inf, None, 0, 0
        for ep in range(1, max_ep + 1):
            una_epoca(modelo, opt, W[tr], yv[tr], None, op["lote"], r2)
            p = np.clip(probs(modelo, W[val]), 1e-7, 1 - 1e-7)
            perd = float(np.mean(-(yv[val] * np.log(p) + (1 - yv[val]) * np.log(1 - p))))
            if perd < mejor:
                mejor, mejor_estado, sin_mejora = perd, copy.deepcopy(modelo.state_dict()), 0
            else:
                sin_mejora += 1
                if sin_mejora >= pa["paciencia"]:
                    break
        modelo.load_state_dict(mejor_estado)
        pred = (probs(modelo, W[prueba]) >= 0.5).astype(int)
        r = {"pliegue": k, "epocas": ep, "exactitud": float(np.mean(pred == yv[prueba])),
             "exactitud_balanceada": exactitud_balanceada(yv[prueba], pred), "n_ventanas": int(len(prueba))}
        json.dump(r, open(f, "w")); filas.append(r)
        avance(f"(a) pliegue {k} · {ep} épocas · exactitud por ventana {r['exactitud']:.3f}")
    acc = [r["exactitud"] for r in filas]; ba = [r["exactitud_balanceada"] for r in filas]
    return {"exactitud_media": float(np.mean(acc)), "exactitud_de": float(np.std(acc)),
            "exactitud_balanceada_media": float(np.mean(ba)), "pliegues": filas}


def protocolo_sujetos(W, y, k_ven, sujetos, cfg, salida, ensayo, avance):
    ps, op = cfg["protocolo_sujetos"], cfg["optimizacion"]
    max_ep = 2 if ensayo else ps["max_epocas"]
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))
    ev = yaml.safe_load(open(CODE / "configs/evaluacion.yaml"))["umbral_h1"]
    pos = {s: i for i, s in enumerate(sujetos)}
    filas = lambda ids: np.concatenate([np.arange(pos[s] * k_ven, (pos[s] + 1) * k_ven) for s in ids])
    ys = lambda ids: y[[pos[s] for s in ids]]

    def ajustar(tr, epocas, semilla, val=None):
        torch.manual_seed(semilla); rng = np.random.default_rng(semilla)
        modelo = nuevo_modelo(cfg)
        opt = torch.optim.Adam(modelo.parameters(), lr=op["lr"])
        w_np = pesos_clase(ys(tr)); w = torch.from_numpy(w_np).to(DEV)          # paso 2
        Wtr, ytr = W[filas(tr)], np.repeat(ys(tr), k_ven)
        curva = {"ba": [], "perdida": []}
        for _ in range(epocas):
            una_epoca(modelo, opt, Wtr, ytr, w, op["lote"], rng)
            if val is not None:
                p = np.clip(probs(modelo, W[filas(val)]).reshape(-1, k_ven).mean(1), 1e-7, 1 - 1e-7)
                yv = ys(val)
                curva["perdida"].append(float(np.mean(-w_np[yv] * (yv * np.log(p) + (1 - yv) * np.log(1 - p)))))
                curva["ba"].append(exactitud_balanceada(yv, (p >= 0.5).astype(int)))
        return modelo, curva

    pred_tot = []
    for pl in cv["pliegues"]:                                                     # paso 1
        kk = pl["pliegue"]
        entren, prueba = [str(s) for s in pl["entrenamiento"]], [str(s) for s in pl["prueba"]]
        c = {"ba": [], "perdida": []}
        for j, val in enumerate(pl["validacion_interna"]):                        # paso 4
            f = salida / f"p{kk}_i{j}.json"
            if f.exists():
                r = json.load(open(f))
            else:
                val = [str(s) for s in val]
                tr = [s for s in entren if s not in val]
                _, curva = ajustar(tr, max_ep, scenario_seed("amccbdep", "sujetos", kk, j), val)
                r = {"pliegue": kk, "interno": j, **curva}; json.dump(r, open(f, "w"))
                avance(f"(b) pliegue {kk} · interno {j} · mejor BA val {max(curva['ba']):.2f}")
            c["ba"].append(r["ba"]); c["perdida"].append(r["perdida"])
        _, epocas, tabla = elegir({"amccbdep": {"ba": np.array(c["ba"]), "perdida": np.array(c["perdida"])}})
        f = salida / f"p{kk}_final.json"
        if f.exists():
            r = json.load(open(f))
        else:                                                                     # paso 5
            modelo, _ = ajustar(entren, epocas, scenario_seed("amccbdep", "sujetos", kk, "final"))
            p = probs(modelo, W[filas(prueba)]).reshape(-1, k_ven).mean(1)
            r = {"pliegue": kk, "epocas": epocas, "prueba": prueba, "y": ys(prueba).tolist(), "prob_mdd": p.tolist()}
            json.dump(r, open(f, "w"))
            avance(f"(b) pliegue {kk} · final {epocas} épocas · BA prueba externa "
                   f"{exactitud_balanceada(ys(prueba), (p >= 0.5).astype(int)):.2f}")
        pred_tot += [{"sujeto": s, "pliegue": kk, "y": int(a), "prob_mdd": float(b), "epocas": r["epocas"]}
                     for s, a, b in zip(r["prueba"], r["y"], r["prob_mdd"])]
    yy = np.array([d["y"] for d in pred_tot]); pred = (np.array([d["prob_mdd"] for d in pred_tot]) >= 0.5).astype(int)
    ba = exactitud_balanceada(yy, pred)
    lo, hi = bootstrap_ic(yy, pred, n=ev["n_bootstrap"], semilla=scenario_seed(ev["semilla_id"], "amccbdep"))
    nulo = np.array(json.load(open(ROOT / "data/processed/modelo_lineal/resultados.json"))["nulo"])
    return {"exactitud_balanceada": ba, "ic95": [lo, hi], "exactitud": float(np.mean(pred == yy)),
            "p_frente_al_nulo_D22": float((1 + np.sum(nulo >= ba)) / (1 + len(nulo))),
            "h1_se_cumple": bool(ba >= ev["minimo"] and lo > ev["limite_inferior_ic_mayor_que"]),
            "sensibilidad_mdd": float(np.mean(pred[yy == 1] == 1)), "especificidad_hc": float(np.mean(pred[yy == 0] == 0)),
            "predicciones": pred_tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocolo", choices=["articulo", "sujetos"], required=True)
    ap.add_argument("--ensayo", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / "configs/replica_amccbdep.yaml"))
    salida = ROOT / cfg["salida"] / (args.protocolo + ("_ensayo" if args.ensayo else ""))
    salida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, y, sujetos = cargar_desarrollo(ROOT)                                       # D16
    idx = [CANALES.index(e) for e in cfg["electrodos"].values()]
    W = ventanas(X[:, idx, :], int(cfg["ventana_s"] * 250), int(cfg["paso_s"] * 250)); del X
    k_ven = W.shape[0] // len(sujetos)
    print(f"{len(sujetos)} sujetos · {k_ven} ventanas c/u · {W.shape} · {DEV} · protocolo {args.protocolo}"
          f"{' (ENSAYO)' if args.ensayo else ''}", flush=True)
    hechos = [0]

    def avance(texto):
        hechos[0] += 1
        linea = f"[{hechos[0]}] {texto} · {(time.time() - t0) / 60:.0f} min"
        print(linea, flush=True)
        with open(salida / "registro.txt", "a") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M ") + linea + "\n")

    if args.protocolo == "articulo":
        res = protocolo_articulo(W, np.repeat(y, k_ven), cfg, salida, args.ensayo, avance)
        print(f"\n(a) Protocolo del artículo (ventanas al azar): exactitud por ventana {res['exactitud_media']:.3f} "
              f"± {res['exactitud_de']:.3f} · exactitud balanceada {res['exactitud_balanceada_media']:.3f}")
    else:
        res = protocolo_sujetos(W, y, k_ven, sujetos, cfg, salida, args.ensayo, avance)
        print(f"\n(b) Protocolo por sujeto (CV anidada): exactitud balanceada {res['exactitud_balanceada']:.3f} · "
              f"IC 95 % [{res['ic95'][0]:.3f}, {res['ic95'][1]:.3f}] · p frente al nulo {res['p_frente_al_nulo_D22']:.3f} · "
              f"H1: {'SE CUMPLE' if res['h1_se_cumple'] else 'NO se cumple'}")
    res.update({"ensayo": args.ensayo, "torch": torch.__version__, "dispositivo": str(DEV),
                "python": platform.python_version(), "minutos": (time.time() - t0) / 60})
    json.dump(res, open(salida / "resultados.json", "w"), indent=1)
    if args.ensayo:
        print("ENSAYO con 2 épocas: este resultado NO se interpreta.")
    print(f"→ {salida.relative_to(ROOT)}/resultados.json")


if __name__ == "__main__":
    main()
