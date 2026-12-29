"""
Partición de sujetos en conjunto de prueba (3 MDD + 3 HC) y conjunto de desarrollo (#15, D7).

    python code/scripts/particion_prueba.py

1. Verifica la integridad de las series de TODOS los sujetos (antes de sortear):
   - etiqueta MDD/HC disponible,
   - .mat legible: 129 canales, frecuencia de muestreo 250 Hz, al menos 300 s,
   - señal continua filtrada y cruda presentes, con forma (129, N) igual al .mat,
   - sin valores NaN/Inf,
   - ningún canal plano (desviación estándar <= 0,1 µV) en la versión filtrada.
2. Sortea 3 sujetos por grupo entre los que pasan todas las verificaciones, con una semilla
   derivada de un identificador fijo (seeds.scenario_seed), estable entre procesos.
3. Escribe code/configs/particion.yaml. Si algún sujeto falla, se informa y no participa del
   sorteo; nunca se elige a mano.
"""
import csv
import struct
import sys
from pathlib import Path

import numpy as np
import yaml

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / "src"))
from proyecto.seeds import scenario_seed  # noqa: E402

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = CODE / "configs" / "particion.yaml"


class _Id(str):
    """Id de sujeto: se escribe siempre entre comillas en el YAML (evita perder el 0 inicial)."""


yaml.SafeDumper.add_representer(_Id, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v, style="'"))

N_PRUEBA_POR_GRUPO = 3
SEMILLA_ID = "particion_prueba"
N_CANALES, SFREQ, MIN_MUESTRAS = 129, 250.0, int(300 * 250)


def leer_cabecera_mat(path):
    """Lee nombre, dimensiones y samplingRate de un .mat v5 de Net Station sin cargar la señal."""
    variables = {}
    with open(path, "rb") as fh:
        head = fh.read(128)
        endian = ">" if head[126:128] == b"MI" else "<"
        while True:
            tag = fh.read(8)
            if len(tag) < 8:
                break
            tipo, n = struct.unpack(endian + "II", tag)
            inicio = fh.tell()
            b = fh.read(min(n, 256))
            if tipo == 14:  # miMATRIX sin comprimir
                dims = struct.unpack(endian + "2i", b[24:32])
                nn = struct.unpack(endian + "I", b[36:40])[0]
                nombre = b[40:40 + nn].decode(errors="ignore")
                o = 40 + ((nn + 7) // 8) * 8
                valor = struct.unpack(endian + "d", b[o + 8:o + 16])[0] if dims == (1, 1) else None
                variables[nombre] = (dims, valor)
            fh.seek(inicio + n + (8 - n % 8) % 8)
    return variables


def verificar(sujeto, archivo_mat):
    """Devuelve la lista de errores de un sujeto (vacía si sus series están correctas)."""
    errores = []
    try:
        variables = leer_cabecera_mat(archivo_mat)
    except Exception as exc:  # se informa como error del sujeto, no se omite
        return [f".mat ilegible: {type(exc).__name__}: {exc}"]
    eeg = max(((k, d) for k, (d, _) in variables.items() if k not in ("samplingRate",)),
              key=lambda kv: kv[1][0] * kv[1][1], default=(None, (0, 0)))
    filas, n = eeg[1]
    if filas != N_CANALES:
        errores.append(f".mat con {filas} canales (se esperan {N_CANALES})")
    sr = variables.get("samplingRate", (None, None))[1]
    if sr != SFREQ:
        errores.append(f"samplingRate = {sr} (se espera {SFREQ})")
    if n < MIN_MUESTRAS:
        errores.append(f"{n} muestras (< {MIN_MUESTRAS} = 300 s)")
    for version in ("filtrada", "cruda"):
        f = PROC / f"continuo_{version}" / f"{sujeto}.npy"
        if not f.exists():
            errores.append(f"falta {f.relative_to(ROOT)}")
            continue
        x = np.load(f, mmap_mode="r")
        if x.shape != (N_CANALES, n):
            errores.append(f"{version}: forma {x.shape} (se espera {(N_CANALES, n)})")
            continue
        if not np.isfinite(x).all():
            errores.append(f"{version}: contiene NaN o Inf")
        if version == "filtrada":
            planos = int((x.std(axis=1) <= 0.1).sum())
            if planos:
                errores.append(f"filtrada: {planos} canal(es) plano(s)")
    return errores


def main():
    resumen = list(csv.DictReader(open(PROC / "resumen_preprocesamiento.csv", encoding="utf-8")))
    grupo = {r["sujeto"].zfill(8): r["grupo"] for r in resumen}
    archivos = {p.name[:8]: p for p in sorted(RAW.rglob("*.mat"))}

    elegibles, fallas = {"MDD": [], "HC": []}, {}
    for s in sorted(archivos):
        if grupo.get(s) not in elegibles:
            fallas[s] = [f"sin etiqueta MDD/HC (grupo = {grupo.get(s)})"]
            continue
        err = verificar(s, archivos[s])
        if err:
            fallas[s] = err
        else:
            elegibles[grupo[s]].append(s)

    print(f"Sujetos verificados: {len(archivos)} | sin errores: "
          f"{sum(map(len, elegibles.values()))} (MDD {len(elegibles['MDD'])}, HC {len(elegibles['HC'])})")
    for s, err in fallas.items():
        print(f"  {s} EXCLUIDO DEL SORTEO: " + "; ".join(err))

    semilla = scenario_seed(SEMILLA_ID)
    rng = np.random.default_rng(semilla)
    prueba = {g: [_Id(s) for s in sorted(rng.choice(sorted(ids), N_PRUEBA_POR_GRUPO, replace=False).tolist())]
              for g, ids in sorted(elegibles.items(), reverse=True)}  # orden fijo: MDD, HC
    desarrollo = {g: sorted(set(ids) - set(prueba[g])) for g, ids in elegibles.items()}

    salida = {
        "descripcion": "Partición de sujetos (#15, D7). Prueba: no se usa en ninguna decisión ni ajuste.",
        "semilla_id": SEMILLA_ID,
        "semilla": semilla,
        "criterio": f"{N_PRUEBA_POR_GRUPO} sujetos por grupo, al azar entre los que pasan la verificación de integridad",
        "prueba": prueba,
        "desarrollo": {"n_MDD": len(desarrollo["MDD"]), "n_HC": len(desarrollo["HC"])},
        "excluidos_del_sorteo_por_errores": {_Id(s): e for s, e in fallas.items()},
    }
    OUT.write_text(yaml.safe_dump(salida, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\nSemilla: {semilla} (scenario_seed('{SEMILLA_ID}'))")
    print(f"Prueba MDD: {prueba['MDD']}\nPrueba HC:  {prueba['HC']}")
    print(f"Desarrollo: {len(desarrollo['MDD'])} MDD + {len(desarrollo['HC'])} HC")
    print(f"Escrito en {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
