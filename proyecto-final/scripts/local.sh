#!/usr/bin/env bash
# Levanta el sistema SIN Docker (procesos locales), util para probar rapido.
# Con Docker usen docker compose (ver README).
#
#   scripts/local.sh iniciar N        coordinador + N nodos + dashboard (:8080)
#   scripts/local.sh matar-nodo K     kill -9 al nodo K (inyeccion de falla)
#   scripts/local.sh nodo K           (re)lanza el nodo K
#   scripts/local.sh detener          detiene todo
#   scripts/local.sh limpiar          detiene todo y borra estado/ y modelos/
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
RUN=.run; mkdir -p $RUN logs
export PYTHONUNBUFFERED=1 COORDINADOR=${COORDINADOR:-localhost:50051}
[[ -f analisis_pb2.py ]] || $PY -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. analisis.proto

lanzar_nodo() {
  NODO_ID=nodo-$1 setsid $PY nodo.py > logs/nodo-$1.log 2>&1 &
  echo $! > $RUN/nodo-$1.pid
  echo "nodo-$1 pid $(cat $RUN/nodo-$1.pid)"
}

case "${1:-}" in
  iniciar)
    setsid $PY coordinador.py > logs/coordinador.log 2>&1 &
    echo $! > $RUN/coordinador.pid
    sleep 2
    for k in $(seq 1 "${2:-2}"); do lanzar_nodo "$k"; done
    if [[ "${SIN_DASHBOARD:-0}" != "1" ]]; then
      setsid $PY dashboard/app.py > logs/dashboard.log 2>&1 &
      echo $! > $RUN/dashboard.pid
      echo "dashboard en http://localhost:8080"
    fi ;;
  nodo) lanzar_nodo "$2" ;;
  matar-nodo)
    pid=$(cat $RUN/nodo-$2.pid); kill -9 -- -"$pid" 2>/dev/null || kill -9 "$pid"
    echo "nodo-$2 detenido con SIGKILL" ;;
  detener|limpiar)
    for f in $RUN/*.pid; do [[ -f $f ]] || continue; kill -9 -- -"$(cat "$f")" 2>/dev/null || true; rm -f "$f"; done
    [[ "$1" == "limpiar" ]] && rm -rf estado modelos
    echo "detenido" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
