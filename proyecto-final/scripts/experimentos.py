"""Experimentos propios para la bitacora (version en Python: funciona igual en Windows).
TODOS se envian por el sistema distribuido.

  python scripts/experimentos.py              envia los 4 experimentos y espera a que terminen
  python scripts/experimentos.py --tablas     solo imprime las tablas (si ya terminaron)

Al final imprime una tabla en Markdown por experimento, lista para pegar en bitacora.md.
"""
import argparse
import json
import os
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import grpc  # noqa: E402

import analisis_pb2 as pb  # noqa: E402
import analisis_pb2_grpc as pb_grpc  # noqa: E402

EXPERIMENTOS = [
    ("E1", "Regresion lineal con y sin las variables fisicas 1/d^2 y area/d^2",
     "lineal", {"tipo": "ridge", "alpha": 1}, {"ingenieria": [True, False]}),
    ("E2", "MLP sin ingenieria de variables (puede la red aprender sola el 1/d^2?)",
     "mlp", {"capas": [64, 32], "tasa": 0.003, "epocas": 300}, {"ingenieria": [True, False]}),
    ("E3", "CNN con mas epocas",
     "cnn", {"filtros": 16, "tasa": 0.001, "tam_img": 64}, {"epocas": [24, 48]}),
    ("E4", "MLP para predecir puntos de radar en vez de lidar",
     "mlp", {"capas": [64, 32], "tasa": 0.003, "epocas": 300},
     {"objetivo": ["lidar_points", "radar_points"]}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coordinador", default=os.getenv("COORDINADOR", "localhost:50051"))
    ap.add_argument("--tablas", action="store_true", help="no envia nada, solo imprime tablas")
    a = ap.parse_args()
    stub = pb_grpc.CoordinadorStub(grpc.insecure_channel(a.coordinador))

    ids_por_exp = {}
    for eid, titulo, modelo, base, grid in EXPERIMENTOS:
        r = stub.EnviarPeticion(pb.Peticion(modelo=modelo, config_json=json.dumps(base),
                                            grid_json=json.dumps(grid)), timeout=30)
        ids_por_exp[eid] = [e.job_id for e in r.envios]
        if not a.tablas:
            nuevos = sum(e.nuevo for e in r.envios)
            print(f"{eid}: {titulo}\n    {len(r.envios)} trabajos ({nuevos} nuevos, "
                  f"{len(r.envios) - nuevos} ya existian): {', '.join(ids_por_exp[eid])}")

    todos = sum(ids_por_exp.values(), [])
    if not a.tablas:
        print("\nEsperando a que terminen (pueden ver el avance en http://localhost:8080)...")
    while True:
        r = stub.ConsultarEstado(pb.ConsultaEstado(job_ids=todos), timeout=30)
        fin = sum(t.estado in ("terminado", "fallido") for t in r.trabajos)
        print(f"\r  {fin}/{len(todos)} terminados", end="", flush=True)
        if fin == len(todos):
            print("\n")
            break
        time.sleep(3)

    for eid, titulo, *_ in EXPERIMENTOS:
        print(f"### {eid} - {titulo}\n")
        sys.stdout.flush()
        subprocess.run([sys.executable, "scripts/tabla_bitacora.py", *ids_por_exp[eid]])


if __name__ == "__main__":
    main()
