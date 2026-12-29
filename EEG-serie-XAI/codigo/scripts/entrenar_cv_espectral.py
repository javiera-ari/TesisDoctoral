"""
Tercera arquitectura (D24, último intento): BiGRU sobre la secuencia espectral de cada sujeto.

    /usr/bin/python3 code/scripts/entrenar_cv_espectral.py --ensayo
    /usr/bin/python3 code/scripts/entrenar_cv_espectral.py

Motivación: el diagnóstico lineal (D22) mostró señal espectral (p = 0,04); las arquitecturas sobre la
señal en bruto (D18, D23) aprendieron rasgos de cada individuo. Aquí el modelo recibe, por cada
ventana de 4 s, el log de la potencia en 5 bandas de los 129 canales (74 × 645 por sujeto).

Mismo orden que D21 en cada pliegue externo:
  1. División (D15); la prueba externa no se usa hasta el paso 5.
  2. Balance: pesos por clase con los sujetos de entrenamiento de cada ajuste.
  3. Normalización: D16 sobre la señal (antes de calcular potencias) + estandarización de cada
     característica con media y DE de las ventanas de entrenamiento de cada ajuste (sin fuga).
  4. Selección en el ciclo interno (configuración y épocas, exactitud balanceada media por sujeto).
  5. Ajuste final con todo el entrenamiento externo y predicción de la prueba externa.
Aumento de datos en entrenamiento: tramos de 37 ventanas consecutivas al azar; evaluación con las 74.
CPU, determinista. Salida fuera de git.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "src"))
from proyecto.datos import ETIQUETA  # noqa: E402
from proyecto.espectral import secuencia_espectral  # noqa: E402
from proyecto.evaluacion import bootstrap_ic, elegir, exactitud_balanceada, pesos_clase  # noqa: E402
from proyecto.modelo import BiGRUEspectral  # noqa: E402
from proyecto.normalizacion import zscore_sujeto_canal  # noqa: E402
from proyecto.seeds import scenario_seed  # noqa: E402

torch.use_deterministic_algorithms(True)


def cargar_secuencias(salida):
    cache = salida / "secuencias.npz"
    if cache.exists():
        z = np.load(cache)
        return z["S"], z["y"], [str(s) for s in z["sujetos"]]
    import pandas as pd
    tabla = pd.read_csv(ROOT / "data/processed/desarrollo_final.csv", dtype={"sujeto": str}).set_index("sujeto")
    sujetos = list(tabla.index)
    S = np.stack([secuencia_espectral(zscore_sujeto_canal(np.load(ROOT / "data/processed/continuo_final" / f"{s}.npy")))
                  for s in sujetos])
    y = np.array([ETIQUETA[tabla.loc[s, "grupo"]] for s in sujetos], dtype=np.int64)
    np.savez(cache, S=S, y=y, sujetos=np.array(sujetos))
    return S, y, sujetos


def predecir(modelo, S):
    modelo.eval()
    with torch.no_grad():
        return torch.sigmoid(modelo(torch.from_numpy(S))).numpy()


def ajustar(Str, ytr, cfg, fijos, epocas, semilla, Sva=None, yva=None):
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    media = Str.reshape(-1, Str.shape[2]).mean(0)                              # paso 3: solo entrenamiento
    de = Str.reshape(-1, Str.shape[2]).std(0) + 1e-6
    Str = ((Str - media) / de).astype(np.float32)
    Sva = None if Sva is None else ((Sva - media) / de).astype(np.float32)
    modelo = BiGRUEspectral(n_entrada=Str.shape[2], d=cfg["d"], oculto=cfg["oculto"], dropout=fijos["dropout"])
    opt = torch.optim.AdamW(modelo.parameters(), lr=fijos["lr"], weight_decay=fijos["weight_decay"])
    w_np = pesos_clase(ytr); w = torch.from_numpy(w_np)                         # paso 2
    L, R = Str.shape[1], fijos["recorte_entrenamiento"]
    curva = {"ba": [], "perdida": []}
    for _ in range(epocas):
        modelo.train()
        for idx in np.array_split(rng.permutation(len(ytr)), int(np.ceil(len(ytr) / fijos["lote"]))):
            ini = rng.integers(0, L - R + 1, size=len(idx))
            x = torch.from_numpy(np.stack([Str[i, a:a + R] for i, a in zip(idx, ini)]))
            y = torch.from_numpy(ytr[idx]).float()
            perdida = torch.nn.functional.binary_cross_entropy_with_logits(modelo(x), y, weight=w[y.long()])
            opt.zero_grad(); perdida.backward(); opt.step()
        if Sva is not None:
            p = np.clip(predecir(modelo, Sva), 1e-7, 1 - 1e-7)
            curva["perdida"].append(float(np.mean(-w_np[yva] * (yva * np.log(p) + (1 - yva) * np.log(1 - p)))))
            curva["ba"].append(exactitud_balanceada(yva, (p >= 0.5).astype(int)))
    return modelo, (media, de), curva


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensayo", action="store_true")
    args = ap.parse_args()
    ent = yaml.safe_load(open(CODE / "configs/entrenamiento_espectral.yaml"))
    cv = yaml.safe_load(open(CODE / "configs/particion_cv.yaml"))
    ev = yaml.safe_load(open(CODE / "configs/evaluacion.yaml"))["umbral_h1"]
    fijos = dict(ent["fijos"])
    if args.ensayo:
        fijos["max_epocas"] = 3
    base = ROOT / "data/processed/modelo_cv_espectral"
    salida = base.with_name(base.name + "_ensayo") if args.ensayo else base
    (salida / "ajustes").mkdir(parents=True, exist_ok=True)
    base.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    S, y, sujetos = cargar_secuencias(base)                                    # la caché se comparte con el ensayo
    pos = {s: i for i, s in enumerate(sujetos)}
    ix = lambda ids: [pos[str(s)] for s in ids]
    print(f"Secuencias {S.shape} · {time.time() - t0:.0f} s · máx. {fijos['max_epocas']} épocas · CPU", flush=True)
    n_total = len(cv["pliegues"]) * (len(ent["configuraciones"]) * cv["k_interno"] + 1)
    hechos = 0

    def avance(texto):
        nonlocal hechos
        hechos += 1
        tr = time.time() - t0
        linea = f"[{hechos}/{n_total}] {texto} · {tr / 60:.0f} min · faltan ~{tr / hechos * (n_total - hechos) / 60:.0f} min"
        print(linea, flush=True)
        with open(salida / "registro.txt", "a") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M ") + linea + "\n")

    predicciones = []
    for pl in cv["pliegues"]:                                                 # paso 1
        k = pl["pliegue"]
        entren, prueba = [str(s) for s in pl["entrenamiento"]], [str(s) for s in pl["prueba"]]
        assert not set(entren) & set(prueba)
        curvas = {}
        for cfg in ent["configuraciones"]:                                   # paso 4
            c = {"ba": [], "perdida": []}
            for j, val in enumerate(pl["validacion_interna"]):
                f = salida / "ajustes" / f"p{k}_{cfg['id']}_i{j}.json"
                if f.exists():
                    r = json.load(open(f))
                else:
                    val = [str(s) for s in val]
                    tr = [s for s in entren if s not in val]
                    _, _, curva = ajustar(S[ix(tr)], y[ix(tr)], cfg, fijos, fijos["max_epocas"],
                                          scenario_seed("espectral", k, cfg["id"], j), S[ix(val)], y[ix(val)])
                    r = {"pliegue": k, "config": cfg["id"], "interno": j, "entrenamiento": tr, "validacion": val, **curva}
                    json.dump(r, open(f, "w"))
                    avance(f"pliegue {k} · {cfg['id']} · interno {j} · mejor BA val {max(curva['ba']):.2f}")
                c["ba"].append(r["ba"]); c["perdida"].append(r["perdida"])
            curvas[cfg["id"]] = {"ba": np.array(c["ba"]), "perdida": np.array(c["perdida"])}
        cid, epocas, tabla = elegir(curvas)
        f = salida / "ajustes" / f"p{k}_final.json"
        if f.exists():
            r = json.load(open(f))
        else:                                                                 # paso 5
            cfg = next(c for c in ent["configuraciones"] if c["id"] == cid)
            modelo, (media, de), _ = ajustar(S[ix(entren)], y[ix(entren)], cfg, fijos, epocas, scenario_seed("espectral", k, cid, "final"))
            p = predecir(modelo, ((S[ix(prueba)] - media) / de).astype(np.float32))
            r = {"pliegue": k, "config": cid, "epocas": epocas, "seleccion": tabla, "prueba": prueba,
                 "y": y[ix(prueba)].tolist(), "prob_mdd": p.tolist()}
            json.dump(r, open(f, "w"))
            torch.save({"estado": modelo.state_dict(), "media": media, "de": de, "config": cfg}, salida / f"modelo_p{k}.pt")
            avance(f"pliegue {k} · final {cid}, {epocas} épocas · BA prueba externa "
                   f"{exactitud_balanceada(y[ix(prueba)], (p >= ent['umbral_clase']).astype(int)):.2f}")
        predicciones += [{"sujeto": s, "pliegue": k, "y": int(a), "prob_mdd": float(b), "config": r["config"], "epocas": r["epocas"]}
                         for s, a, b in zip(r["prueba"], r["y"], r["prob_mdd"])]

    yy = np.array([d["y"] for d in predicciones])
    pred = (np.array([d["prob_mdd"] for d in predicciones]) >= ent["umbral_clase"]).astype(int)
    ba = exactitud_balanceada(yy, pred)
    lo, hi = bootstrap_ic(yy, pred, n=ev["n_bootstrap"], semilla=scenario_seed(ev["semilla_id"], "espectral"))
    nulo = np.array(json.load(open(ROOT / "data/processed/modelo_lineal/resultados.json"))["nulo"])
    p_perm = float((1 + np.sum(nulo >= ba)) / (1 + len(nulo)))
    resumen = {"exactitud_balanceada": ba, "ic95": [lo, hi], "p_frente_al_nulo_D22": p_perm,
               "h1_se_cumple": bool(ba >= ev["minimo"] and lo > ev["limite_inferior_ic_mayor_que"]),
               "sensibilidad_mdd": float(np.mean(pred[yy == 1] == 1)), "especificidad_hc": float(np.mean(pred[yy == 0] == 0)),
               "n_sujetos": len(yy), "ensayo": args.ensayo, "torch": torch.__version__, "dispositivo": "cpu",
               "python": platform.python_version(), "minutos": (time.time() - t0) / 60}
    json.dump({"resumen": resumen, "predicciones": predicciones}, open(salida / "resultados.json", "w"), indent=1)
    print(f"\nExactitud balanceada (46 sujetos): {ba:.3f} · IC 95 % [{lo:.3f}, {hi:.3f}] · p frente al nulo {p_perm:.3f} · "
          f"H1: {'SE CUMPLE' if resumen['h1_se_cumple'] else 'NO se cumple'}")
    if args.ensayo:
        print("ENSAYO con 3 épocas: este resultado NO se interpreta.")
    print(f"→ {salida.relative_to(ROOT)}/resultados.json")


if __name__ == "__main__":
    main()
