"""
Explicaciones WindowSHAP de los modelos con y sin fuga, y métricas de identidad (D26).

    /usr/bin/python3 code/scripts/explicar_fuga.py [--ensayo]

Para A, A_perm y A_azar se explican las mismas 460 ventanas (10 por sujeto) del conjunto de PRUEBA del
pliegue 0 de A: ventanas no vistas, pero de personas vistas. Para B, cada ventana se explica con el
modelo B_k del pliegue externo donde ese sujeto fue prueba: personas no vistas.
Pregunta: ¿las explicaciones de A se parecen más dentro de cada persona que dentro de cada grupo?
Salida (fuera de git): data/processed/fuga_xai/
"""
import argparse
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
from proyecto.seeds import scenario_seed  # noqa: E402
from proyecto.windowshap import windowshap_estacionario  # noqa: E402


def logit_fn(modelo):
    modelo.eval()
    def f(X):
        with torch.no_grad():
            return modelo(torch.from_numpy(np.ascontiguousarray(X)).to(R.DEV)).float().cpu().numpy()
    return f


def metricas(phi, suj, grp, rng, n_perm):
    V = phi.reshape(len(phi), -1)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    S = V @ V.T
    n = len(V); np.fill_diagonal(S, np.nan)
    mismo_s = suj[:, None] == suj[None]
    mismo_g = grp[:, None] == grp[None]
    def indices(sj):
        ms = sj[:, None] == sj[None]
        dentro = np.nanmean(S[ms]); entre_mg = np.nanmean(S[~ms & mismo_g])
        return dentro - entre_mg, dentro, entre_mg
    idn, dentro, entre_mg = indices(suj)
    entre_g = np.nanmean(S[~mismo_g])
    nulo = []
    for _ in range(n_perm):
        sp = suj.copy()
        for g in np.unique(grp):                                   # permutar sujetos dentro de cada grupo
            m = grp == g; sp[m] = rng.permutation(sp[m])
        nulo.append(indices(sp)[0])
    nulo = np.array(nulo)
    S2 = np.where(np.isnan(S), -np.inf, S); vec = S2.argmax(1)
    return {"similitud_dentro_sujeto": float(dentro), "similitud_entre_sujetos_mismo_grupo": float(entre_mg),
            "similitud_entre_grupos": float(entre_g), "indice_identidad": float(idn),
            "indice_grupo": float(entre_mg - entre_g),
            "p_identidad": float((1 + np.sum(nulo >= idn)) / (1 + len(nulo))), "nulo_identidad_p95": float(np.percentile(nulo, 95)),
            "vecino_reconoce_sujeto": float(np.mean(suj[vec] == suj)), "azar_sujeto": 1 / len(np.unique(suj)),
            "vecino_reconoce_grupo": float(np.mean(grp[vec] == grp))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensayo", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / "configs/replica_amccbdep.yaml"))
    fx = yaml.safe_load(open(CODE / "configs/fuga_xai.yaml"))
    base = ROOT / "data/processed" / ("fuga_xai_ensayo" if args.ensayo else "fuga_xai")
    mdir = base / "modelos"
    t0 = time.time()
    X, y, sujetos = cargar_desarrollo(ROOT)
    idx = [R.CANALES.index(e) for e in cfg["electrodos"].values()]
    W = ventanas(X[:, idx, :], int(cfg["ventana_s"] * 250), int(cfg["paso_s"] * 250)); del X
    k = W.shape[0] // len(sujetos)
    infoA = json.load(open(mdir / "A.json"))
    prueba, entren = np.array(infoA["prueba"]), np.array(infoA["entrenamiento"])

    rng = np.random.default_rng(scenario_seed("fuga_xai", "ventanas"))
    nv = 2 if args.ensayo else fx["ventanas_por_sujeto"]
    elegidas = np.concatenate([rng.choice(prueba[prueba // k == i], size=nv, replace=False) for i in range(len(sujetos))])
    suj = elegidas // k; grp = y[suj]
    linea_base = W[rng.choice(entren, size=200, replace=False)].mean(0)

    modelos = {}
    for nombre in ["A", "A_perm"]:
        m = R.nuevo_modelo(cfg); m.load_state_dict(torch.load(mdir / f"{nombre}.pt", map_location=R.DEV)); modelos[nombre] = m
    torch.manual_seed(scenario_seed("fuga_xai", "A_azar")); modelos["A_azar"] = R.nuevo_modelo(cfg)
    B = {}
    for kk in range(5):
        m = R.nuevo_modelo(cfg); m.load_state_dict(torch.load(mdir / f"B_{kk}.pt", map_location=R.DEV))
        for s in json.load(open(mdir / f"B_{kk}.json"))["prueba"]:
            B[sujetos.index(s)] = logit_fn(m)

    ws = fx["windowshap"]; ncoal = 64 if args.ensayo else ws["n_coaliciones"]
    resultados = {}
    for nombre in fx["modelos"]:
        f_arch = base / f"phi_{nombre}.npz"
        if f_arch.exists():
            phi = np.load(f_arch)["phi"]
        else:
            fs = {n: logit_fn(m) for n, m in modelos.items()}
            phi = np.zeros((len(elegidas), len(idx), ws["n_ventanas"]), dtype=np.float32)
            for j, w_i in enumerate(elegidas):
                f = B[suj[j]] if nombre == "B" else fs[nombre]
                r2 = np.random.default_rng(scenario_seed("fuga_xai", nombre, int(w_i)))
                phi[j] = windowshap_estacionario(f, W[w_i], linea_base, ws["n_ventanas"], ncoal, r2)
                if (j + 1) % 46 == 0:
                    print(f"  {nombre}: {j + 1}/{len(elegidas)} explicaciones · {(time.time() - t0) / 60:.0f} min", flush=True)
            np.savez(f_arch, phi=phi, ventanas=elegidas, sujeto=suj, grupo=grp)
        resultados[nombre] = metricas(phi, suj, grp, np.random.default_rng(scenario_seed("fuga_xai", "perm", nombre)),
                                      100 if args.ensayo else fx["metricas"]["permutaciones"])
        r = resultados[nombre]
        print(f"{nombre}: índice de identidad {r['indice_identidad']:.3f} (p = {r['p_identidad']:.3f}) · índice de grupo "
              f"{r['indice_grupo']:.3f} · vecino reconoce sujeto {r['vecino_reconoce_sujeto']:.2f} (azar {r['azar_sujeto']:.2f}) "
              f"· grupo {r['vecino_reconoce_grupo']:.2f}", flush=True)
    resultados["modelos_info"] = {"A": infoA, "A_perm": json.load(open(mdir / "A_perm.json"))}
    resultados["ensayo"] = args.ensayo; resultados["minutos"] = (time.time() - t0) / 60
    json.dump(resultados, open(base / "resultados.json", "w"), indent=1)
    print(f"→ {base.relative_to(ROOT)}/resultados.json")


if __name__ == "__main__":
    main()
