"""
Escalamiento de WindowSHAP con el largo de la serie (D28).

    /usr/bin/python3 code/scripts/escalamiento_windowshap.py [--ensayo]

Se explican las primeras N muestras (N = 6.000, 12.000, 24.000, 48.000 y 74.000) de 4 sujetos de
desarrollo con el CNN-BiGRU de D18 del pliegue externo donde cada sujeto fue prueba (sujetos no vistos).
Fase 1: se mide el tiempo de una evaluación del modelo en cada largo y se proyecta, para cada escenario,
el número de evaluaciones, la memoria y el tiempo de una explicación. Fase 2: se calculan las
explicaciones que cumplen el criterio de factibilidad declarado en la configuración; las que no lo
cumplen quedan registradas con su proyección.

--ensayo: solo fase 1 y una explicación pequeña (6.000 muestras, 64 coaliciones) para probar el flujo.
Salida (fuera de git): data/processed/escalamiento_windowshap/ (o ..._ensayo/). Se puede reanudar.
"""
import argparse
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
from proyecto.datos import cargar_desarrollo  # noqa: E402
from proyecto.modelo import CNNBiGRU  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402
from proyecto.windowshap import (memoria_matriz, presupuesto_shap, windowshap_acumulado,  # noqa: E402
                                 windowshap_min_norma)

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
C = 129


def elegir_sujetos(cfg):
    import pandas as pd
    t = pd.read_csv(ROOT / "data/processed/desarrollo_final.csv", dtype={"sujeto": str})
    rng = np.random.default_rng(scenario_seed(cfg["sujetos"]["semilla_id"]))
    mdd = sorted(t.loc[t.grupo == "MDD", "sujeto"]); hc = sorted(t.loc[t.grupo == "HC", "sujeto"])
    return list(rng.choice(mdd, cfg["sujetos"]["n_mdd"], replace=False)) + list(rng.choice(hc, cfg["sujetos"]["n_hc"], replace=False))


def cargar_modelos():
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))
    ent = yaml.safe_load(open(CODE / "configs/entrenamiento.yaml"))
    confs = {c["id"]: c for c in ent["configuraciones"]}; fj = ent["fijos"]
    modelos, pliegue_de = {}, {}
    for p in cv["pliegues"]:
        k = p["pliegue"]
        c = confs[json.load(open(ROOT / f"data/processed/modelo_cv/ajustes/p{k}_final.json"))["config"]]
        m = CNNBiGRU(filtros=c["filtros"], oculto=c["oculto"], kernel=fj["kernel"], pools=tuple(fj["pools"]),
                     dropout=fj["dropout"]).to(DEV)
        m.load_state_dict(torch.load(ROOT / f"data/processed/modelo_cv/modelo_p{k}.pt", map_location=DEV))
        modelos[k] = m.eval()
        for s in p["prueba"]:
            pliegue_de[str(s)] = k
    return modelos, pliegue_de


def logit_fn(modelo):
    def f(X):
        with torch.no_grad():
            return modelo(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(DEV)).float().cpu().numpy()
    return f


def tam_lote(cfg, N):
    b = max(2, int(cfg["lote_elementos"] // (C * N)))
    return b - b % 2


def jugadores(esc, N):
    nv = esc["n_ventanas"] if "n_ventanas" in esc else N // esc["largo_tramo"]
    return nv, C * nv


def presupuesto(esc, M):
    return presupuesto_shap(M) if esc["presupuesto"] == "shap" else int(esc["presupuesto"])


def medir_tiempo(f, N, lote, rng, reps=3):
    X = rng.normal(size=(lote, C, N)).astype(np.float32)
    f(X[:2])                                                              # calentamiento
    t = []
    for _ in range(reps):
        t0 = time.time(); f(X); t.append(time.time() - t0)
    return float(np.median(t)) / lote


def fidelidad(f, x, phi, nv, rng, frac=0.1, n_azar=20):
    L = x.shape[1] // nv
    M = phi.size; k = max(1, int(round(frac * M)))
    fx = float(f(x[None])[0])
    def quitar(conjuntos):
        out = []
        for i in range(0, len(conjuntos), 8):
            lote = []
            for S in conjuntos[i:i + 8]:
                m = np.ones(M, dtype=np.float32); m[S] = 0
                lote.append(x * m.reshape(C, nv).repeat(L, axis=1))   # línea base = ceros
            out.append(f(np.stack(lote)))
        return fx - np.concatenate(out)
    v = phi.ravel()
    azar = [rng.choice(M, k, replace=False) for _ in range(n_azar)]
    d = quitar([np.argsort(-v)[:k]] + azar)
    pred = np.array([v[S].sum() for S in azar])
    r = float(np.corrcoef(pred, d[1:])[0, 1]) if np.std(pred) > 0 and np.std(d[1:]) > 0 else float("nan")
    return {"delta_top": float(d[0]), "delta_azar": float(d[1:].mean()), "fidelidad_eliminacion": float(d[0] - d[1:].mean()),
            "fidelidad_aditiva_r": r}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def jaccard_top(a, b, frac=0.1):
    k = max(1, int(round(frac * a.size)))
    A, B = set(np.argsort(-np.abs(a))[:k]), set(np.argsort(-np.abs(b))[:k])
    return len(A & B) / len(A | B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensayo", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / "configs/escalamiento_windowshap.yaml"))
    salida = ROOT / "data/processed" / ("escalamiento_windowshap_ensayo" if args.ensayo else "escalamiento_windowshap")
    (salida / "phi").mkdir(parents=True, exist_ok=True)
    log = open(salida / "registro.txt", "a")
    def avance(t):
        print(t, flush=True); log.write(t + "\n"); log.flush()

    t_ini = time.time()
    sujetos = elegir_sujetos(cfg)
    X, y, _ = cargar_desarrollo(ROOT, sujetos)
    modelos, pliegue_de = cargar_modelos()
    fs = {s: logit_fn(modelos[pliegue_de[s]]) for s in sujetos}
    avance(f"D28 · {time.strftime('%Y-%m-%d %H:%M')} · dispositivo {DEV} · torch {torch.__version__} · sujetos "
           + ", ".join(f"{s} ({'MDD' if y[i] else 'HC'}, pliegue {pliegue_de[s]})" for i, s in enumerate(sujetos)))

    # Fase 1: tiempo por evaluación y proyección
    f_t = salida / "tiempos.json"
    tiempos = json.load(open(f_t)) if f_t.exists() else {}
    rng = np.random.default_rng(scenario_seed("escalamiento_windowshap", "tiempos"))
    for N in cfg["largos"]:
        if str(N) not in tiempos:
            tiempos[str(N)] = {"s_por_evaluacion": medir_tiempo(fs[sujetos[0]], N, tam_lote(cfg, N), rng), "lote": tam_lote(cfg, N)}
            json.dump(tiempos, open(f_t, "w"), indent=1)
        avance(f"  N = {N:>6}: {1000 * tiempos[str(N)]['s_por_evaluacion']:.1f} ms por evaluación (lote {tiempos[str(N)]['lote']})")

    fact = cfg["factibilidad"]
    plan = []
    avance(f"{'escenario':<28}{'N':>7}{'M':>8}{'K':>8}{'memoria GB':>12}{'horas proy.':>13}  factible")
    for nombre, esc in cfg["escenarios"].items():
        for N in cfg["largos"]:
            nv, M = jugadores(esc, N); K = presupuesto(esc, M)
            mem = memoria_matriz(M, K) / 1e9
            horas = K * tiempos[str(N)]["s_por_evaluacion"] / 3600
            ok = mem <= fact["memoria_max_gb"] and horas <= fact["horas_max_por_explicacion"]
            plan.append({"escenario": nombre, "N": N, "n_ventanas": nv, "M": M, "K": K, "memoria_gb": mem,
                         "horas_proyectadas": horas, "factible": bool(ok), "metodo": "acumulado" if K >= M else "min_norma"})
            avance(f"{nombre:<28}{N:>7}{M:>8}{K:>8}{mem:>12.2f}{horas:>13.2f}  {'sí' if ok else 'no'}")

    # Fase 2: explicaciones
    ejecutar = [p for p in plan if p["factible"]]
    if args.ensayo:
        ejecutar = [dict(plan[0], K=64, metodo="min_norma")]
    for p in sorted(ejecutar, key=lambda q: q["horas_proyectadas"]):
        esc = cfg["escenarios"][p["escenario"]]
        lista = sujetos if esc["sujetos"] == "todos" else [sujetos[0], sujetos[cfg["sujetos"]["n_mdd"]]]
        if args.ensayo:
            lista = lista[:1]
        for s in lista:
            x = X[sujetos.index(s), :, :p["N"]]
            for sem in range(1 if args.ensayo else cfg["semillas_por_explicacion"]):
                arch = salida / "phi" / f"{p['escenario']}_N{p['N']}_{s}_s{sem}.npz"
                if arch.exists():
                    continue
                r = np.random.default_rng(scenario_seed("escalamiento_windowshap", p["escenario"], p["N"], s, sem))
                t0 = time.time()
                base = np.zeros_like(x)
                if p["metodo"] == "acumulado":
                    phi = windowshap_acumulado(fs[s], x, base, p["n_ventanas"], p["K"], r, lote=tam_lote(cfg, p["N"]),
                                               dispositivo=str(DEV) if p["M"] > 4000 else "cpu")
                else:
                    phi = windowshap_min_norma(fs[s], x, base, p["n_ventanas"], p["K"], r, lote=tam_lote(cfg, p["N"]))
                seg = time.time() - t0
                fx, f0 = float(fs[s](x[None])[0]), float(fs[s](base[None])[0])
                fid = fidelidad(fs[s], x, phi, p["n_ventanas"], np.random.default_rng(scenario_seed("d28_fid", s, sem)))
                meta = {**p, "sujeto": s, "grupo": "MDD" if y[sujetos.index(s)] else "HC", "semilla": sem, "segundos": seg,
                        "f_x": fx, "f_base": f0, "error_eficiencia": float(phi.sum() - (fx - f0)), **fid}
                np.savez(arch, phi=phi.astype(np.float32), meta=json.dumps(meta))
                avance(f"  {p['escenario']} N={p['N']} {s} semilla {sem}: {seg / 60:.1f} min · fidelidad "
                       f"{fid['fidelidad_eliminacion']:.3f} · r aditiva {fid['fidelidad_aditiva_r']:.2f} · "
                       f"total {(time.time() - t_ini) / 60:.0f} min")

    # Resumen por escenario y largo
    filas = []
    for p in plan:
        archs = sorted((salida / "phi").glob(f"{p['escenario']}_N{p['N']}_*.npz"))
        fila = dict(p, medido=bool(archs))
        if archs:
            ds = [np.load(a) for a in archs]
            metas = [json.loads(str(d["meta"])) for d in ds]
            fila.update({"minutos_medidos": float(np.mean([m["segundos"] for m in metas]) / 60),
                         "fidelidad_eliminacion": float(np.mean([m["fidelidad_eliminacion"] for m in metas])),
                         "fidelidad_aditiva_r": float(np.nanmean([m["fidelidad_aditiva_r"] for m in metas])),
                         "max_error_eficiencia": float(np.max(np.abs([m["error_eficiencia"] for m in metas])))})
            pares = {}
            for d, m in zip(ds, metas):
                pares.setdefault(m["sujeto"], []).append(d["phi"].ravel())
            est = [(spearman(*v[:2]), jaccard_top(*v[:2])) for v in pares.values() if len(v) >= 2]
            if est:
                fila.update({"spearman_semillas": float(np.mean([e[0] for e in est])),
                             "jaccard_top10": float(np.mean([e[1] for e in est])), "n_sujetos": len(est)})
        filas.append(fila)
    res = {"decision": "D28", "ensayo": args.ensayo, "dispositivo": str(DEV), "torch": torch.__version__,
           "sujetos": sujetos, "tiempos": tiempos, "filas": filas, "minutos_total": (time.time() - t_ini) / 60}
    json.dump(res, open(salida / "resultados.json", "w"), indent=1)
    avance(f"→ {salida.relative_to(ROOT)}/resultados.json · {(time.time() - t_ini) / 60:.0f} min")


if __name__ == "__main__":
    main()
