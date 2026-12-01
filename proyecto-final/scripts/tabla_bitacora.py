"""Arma tablas en Markdown para la bitacora. Pide los datos al coordinador por gRPC
(el sistema debe estar levantado); con --db lee directamente un archivo resultados.db.

  python3 scripts/tabla_bitacora.py --referencia          mejor config por modelo (conjunto de referencia)
  python3 scripts/tabla_bitacora.py JOB_ID JOB_ID ...      tabla de un experimento
  python3 scripts/tabla_bitacora.py --todos               todos los trabajos terminados

Copien la salida a bitacora.md. Las metricas de prueba se llaman rmse/r2/accuracy y las de
validacion val_rmse/val_r2/val_accuracy.
  COORDINADOR=localhost:50051 por defecto.
"""
import argparse
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cola import Cola  # noqa: E402
from pipelines.comun import calcular_job_id  # noqa: E402
from referencia import REFERENCIA  # noqa: E402

DB = None                      # se llena con --db
OCULTAR = {"seed"}


def _leer_grpc():
    import grpc
    import analisis_pb2 as pb
    import analisis_pb2_grpc as pb_grpc
    destino = os.getenv("COORDINADOR", "localhost:50051")
    stub = pb_grpc.CoordinadorStub(grpc.insecure_channel(destino))
    r = stub.ConsultarEstado(pb.ConsultaEstado(), timeout=60)
    return [{"job_id": t.job_id, "modelo": t.modelo, "config": t.config_json,
             "resultado": t.resultado_json, "tiempo_s": t.tiempo_s, "nodo": t.nodo}
            for t in r.trabajos if t.estado == "terminado"]


def leer(job_ids=None):
    if DB:
        con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        filas = con.execute("SELECT * FROM jobs WHERE estado='terminado' ORDER BY rowid").fetchall()
        filas = [dict(f) for f in filas]
    else:
        filas = _leer_grpc()
    if job_ids:
        orden = {j: i for i, j in enumerate(job_ids)}
        filas = sorted([f for f in filas if f["job_id"] in orden], key=lambda f: orden[f["job_id"]])
        faltan = set(job_ids) - {f["job_id"] for f in filas}
        if faltan:
            print(f"(aun sin terminar o inexistentes: {', '.join(sorted(faltan))})\n")
    return filas


def cfg_txt(f):
    c = json.loads(f["config"])
    return ", ".join(f"{k}={v}" for k, v in sorted(c.items()) if k not in OCULTAR)


def fmt(v, d=4):
    return "-" if v is None else f"{v:.{d}f}"


def tabla(filas):
    reg = [f for f in filas if f["modelo"] != "cnn"]
    cnn = [f for f in filas if f["modelo"] == "cnn"]
    if reg:
        print("| job_id | modelo | configuracion | val RMSE | val R2 | test RMSE | test R2 | tiempo (s) | nodo |")
        print("|---|---|---|---|---|---|---|---|---|")
        for f in reg:
            m = json.loads(f["resultado"])
            print(f"| `{f['job_id']}` | {f['modelo']} | {cfg_txt(f)} | {fmt(m.get('val_rmse'), 2)} | "
                  f"{fmt(m.get('val_r2'))} | {fmt(m.get('rmse'), 2)} | {fmt(m.get('r2'))} | "
                  f"{f['tiempo_s']:.1f} | {(f['nodo'] or '')[:12]} |")
        print()
    if cnn:
        print("| job_id | configuracion | val accuracy | test accuracy | matriz de confusion (test) | tiempo (s) | nodo |")
        print("|---|---|---|---|---|---|---|")
        for f in cnn:
            m = json.loads(f["resultado"])
            print(f"| `{f['job_id']}` | {cfg_txt(f)} | {fmt(m.get('val_accuracy'))} | {fmt(m.get('accuracy'))} | "
                  f"{m.get('matriz_confusion')} | {f['tiempo_s']:.1f} | {(f['nodo'] or '')[:12]} |")
        print()


def referencia():
    criterio = {"lineal": "val_r2", "mlp": "val_r2", "cnn": "val_accuracy"}
    filas = {f["job_id"]: f for f in leer()}
    print("| Modelo | Trabajos | Mejor job_id (por validacion) | Configuracion | Val | Test | Tiempo (s) | Nodo |")
    print("|---|---|---|---|---|---|---|---|")
    for modelo, (base, grid) in REFERENCIA.items():
        ids = [calcular_job_id(modelo, c) for c in Cola.expandir(base, grid)]
        hechos = [filas[i] for i in ids if i in filas]
        if not hechos:
            print(f"| {modelo} | 0/{len(ids)} | - | - | - | - | - | - |")
            continue
        clave = criterio[modelo]
        b = max(hechos, key=lambda f: json.loads(f["resultado"]).get(clave) or float("-inf"))
        m = json.loads(b["resultado"])
        if modelo == "cnn":
            val, test = f"acc={fmt(m.get('val_accuracy'))}", f"acc={fmt(m.get('accuracy'))}"
        else:
            val = f"RMSE={fmt(m.get('val_rmse'), 2)} R2={fmt(m.get('val_r2'))}"
            test = f"RMSE={fmt(m.get('rmse'), 2)} R2={fmt(m.get('r2'))}"
        print(f"| {modelo} | {len(hechos)}/{len(ids)} | `{b['job_id']}` | {cfg_txt(b)} | {val} | {test} | "
              f"{b['tiempo_s']:.1f} | {(b['nodo'] or '')[:12]} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_ids", nargs="*")
    ap.add_argument("--referencia", action="store_true")
    ap.add_argument("--todos", action="store_true")
    ap.add_argument("--db", help="leer un archivo resultados.db en vez de preguntar al coordinador")
    a = ap.parse_args()
    global DB
    DB = a.db
    if a.referencia:
        referencia()
    elif a.todos:
        tabla(leer())
    elif a.job_ids:
        tabla(leer(a.job_ids))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
