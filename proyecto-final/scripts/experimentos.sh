#!/usr/bin/env bash
# Experimentos propios para la bitacora. TODOS se envian por el sistema distribuido.
# Con el sistema levantado en Docker:
#   bash scripts/experimentos.sh
# Sin Docker (scripts/local.sh iniciar 2):
#   CLI="python3 client.py" COORDINADOR=localhost:50051 bash scripts/experimentos.sh
#
# Cada bloque imprime sus job_id; al terminar, arma la tabla de cada experimento con:
#   python3 scripts/tabla_bitacora.py <job_id> <job_id> ...
set -euo pipefail
cd "$(dirname "$0")/.."
CLI=${CLI:-docker compose run --rm -T cliente python3 client.py}

echo "== E1: regresion lineal con y sin las variables fisicas 1/d^2 y area/d^2"
$CLI enviar --modelo lineal --config '{"tipo": "ridge", "alpha": 1}' \
  --grid '{"ingenieria": [true, false]}'

echo "== E2: MLP sin ingenieria de variables (puede la red aprender sola el 1/d^2?)"
$CLI enviar --modelo mlp --config '{"capas": [64, 32], "tasa": 0.003, "epocas": 300}' \
  --grid '{"ingenieria": [true, false]}'

echo "== E3: CNN, mas epocas de entrenamiento"
$CLI enviar --modelo cnn --config '{"filtros": 16, "tasa": 0.001, "tam_img": 64}' \
  --grid '{"epocas": [20, 40]}'

echo "== E4: MLP para predecir puntos de RADAR en vez de lidar"
$CLI enviar --modelo mlp --config '{"capas": [64, 32], "tasa": 0.003, "epocas": 300}' \
  --grid '{"objetivo": ["lidar_points", "radar_points"]}'

echo
echo "Esperen a que terminen (dashboard o 'client.py estado') y luego armen cada tabla con"
echo "  python3 scripts/tabla_bitacora.py <job_ids del experimento>"
