#!/usr/bin/env bash
# De punta a punta con un comando (estándar §6): entorno exacto, tests, experimento y análisis.
#
# Uso, desde la raíz del repositorio:
#   bash code/scripts/run_all.sh --quick           # E0 (minutos): verifica que todo funciona
#   bash code/scripts/run_all.sh configs/E1.yaml   # experimento completo
#   bash code/scripts/run_all.sh configs/E1.yaml --jobs 4
# Si la máquina se apaga, volver a correr el mismo comando retoma desde la última unidad completa.
#
# Requisitos: macOS o Linux y uv (https://docs.astral.sh/uv/). Compatible con bash 3.2 (macOS).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CODE="$ROOT/code"
VENV="$ROOT/.venv"
CONFIG=""
JOBS=""
QUICK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) QUICK=1; shift ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) CONFIG="$1"; shift ;;
  esac
done
[[ $QUICK -eq 1 ]] && CONFIG="configs/E0.yaml"
[[ -n "$CONFIG" ]] || { echo "Uso: run_all.sh --quick | run_all.sh configs/E1.yaml"; exit 1; }
step() { printf '\n\033[1m▶ %s\033[0m\n' "$1"; }

step "1/4 Entorno"
command -v uv >/dev/null || { echo "Falta uv: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
if [[ -z "$JOBS" ]]; then
  CORES="$( (sysctl -n hw.physicalcpu 2>/dev/null || nproc) | head -1)"
  JOBS=$(( CORES > 3 ? CORES - 2 : 1 ))
fi
[[ -x "$VENV/bin/python" ]] || uv venv -q --python 3.12 "$VENV"
if [[ -f "$CODE/requirements.lock" ]]; then
  VIRTUAL_ENV="$VENV" uv pip install -q -r "$CODE/requirements.lock"
else  # primera vez: se instala y se fija el entorno exacto, que luego se versiona
  VIRTUAL_ENV="$VENV" uv pip install -q -r "$CODE/requirements.txt"
  { echo "# Entorno exacto. Generado con 'uv pip freeze'."; VIRTUAL_ENV="$VENV" uv pip freeze; } > "$CODE/requirements.lock"
  echo "Se creó code/requirements.lock: versionarlo."
fi
PY="$VENV/bin/python"
export PYTHONHASHSEED=0   # se fija ANTES de lanzar Python (estándar §6)
echo "Procesos en paralelo: $JOBS"

step "2/4 Tests"
(cd "$CODE" && "$PY" -m pytest -q -p no:cacheprovider)

step "3/4 Experimento ($CONFIG)"
EXP="$("$PY" -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))['experiment_id'])" "$CODE/$CONFIG")"
RESUME=()
LAST="$(ls -d "$CODE/results/$EXP"/*/ 2>/dev/null | sort | tail -1 || true)"
[[ -n "$LAST" && ! -e "$LAST/DONE" ]] && RESUME=(--resume "$LAST") && echo "Retomando $LAST"
(cd "$CODE" && "$PY" scripts/run_experiment.py "$CONFIG" --jobs "$JOBS" ${RESUME[@]+"${RESUME[@]}"})
RUN_DIR="$(ls -d "$CODE/results/$EXP"/*/ | sort | tail -1)"

step "4/4 Análisis"
"$PY" "$CODE/scripts/analyze.py" "$RUN_DIR"
echo
echo "Listo: $RUN_DIR"
echo "Para compartir: git add code/results && git commit -m 'Resultados $EXP' && git push"
