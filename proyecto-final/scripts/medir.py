"""Mide T_distribuido con 1, 2 y 4 nodos, varias repeticiones, y calcula la reduccion
contra T_base (resultados/baseline.json, de baseline.py).

Cada corrida parte de estado LIMPIO: se borran estado y modelos (si no, la idempotencia
devolveria los resultados de la corrida anterior al instante). El tiempo incluye el arranque
de los contenedores (o procesos) y su registro.

  python3 scripts/medir.py --modo docker --nodos 1 2 4 --repeticiones 3
  python3 scripts/medir.py --modo local  --nodos 1 2   --repeticiones 1

Salidas en resultados/: mediciones.csv, resumen_medicion.md y sistema_N<n>_r<k>.json
(este ultimo sirve para scripts/verificar_metricas.py).
"""
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
import grpc  # noqa: E402

import analisis_pb2 as pb  # noqa: E402
import analisis_pb2_grpc as pb_grpc  # noqa: E402
from referencia import REFERENCIA  # noqa: E402


def sh(cmd):
    """cmd: lista de argumentos (funciona igual en Linux, Mac y Windows)."""
    print("   $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def limpiar_estado(modo):
    """Estado limpio. En Docker, estado y modelos son volumenes: `down -v` los borra."""
    if modo == "docker":
        sh(["docker", "compose", "down", "-v", "--remove-orphans"])
    else:
        shutil.rmtree("estado", ignore_errors=True)
        shutil.rmtree("modelos", ignore_errors=True)
        os.makedirs("estado", exist_ok=True)
        os.makedirs("modelos", exist_ok=True)


def consultar(stub, ids, intentos=10):
    """ConsultarEstado con reintentos: un retraso pasajero no debe tirar la medicion."""
    for i in range(intentos):
        try:
            return stub.ConsultarEstado(pb.ConsultaEstado(job_ids=ids), timeout=60)
        except grpc.RpcError as e:
            print(f"\n   (consulta fallo: {e.code().name}; reintento {i + 1}/{intentos})", flush=True)
            time.sleep(min(30, 2 ** i))
    raise RuntimeError("el coordinador no responde")


def esperar_coordinador(stub, limite=180):
    t0 = time.time()
    while time.time() - t0 < limite:
        try:
            r = stub.ConsultarEstado(pb.ConsultaEstado(), timeout=2)
            if any(n.estado == "vivo" and n.listo for n in r.nodos):
                return
        except grpc.RpcError:
            pass
        time.sleep(0.5)
    raise RuntimeError("el coordinador o los nodos no respondieron")


def correr_referencia(stub):
    ids = []
    for modelo, (base, grid) in REFERENCIA.items():
        r = stub.EnviarPeticion(pb.Peticion(modelo=modelo, config_json=json.dumps(base),
                                            grid_json=json.dumps(grid)), timeout=30)
        ids += [e.job_id for e in r.envios]
    while True:
        r = consultar(stub, ids)
        fin = sum(t.estado in ("terminado", "fallido") for t in r.trabajos)
        print(f"\r   {fin}/{len(ids)} terminados", end="", flush=True)
        if fin == len(ids):
            print()
            return {t.job_id: {"modelo": t.modelo, "nodo": t.nodo, "estado": t.estado,
                               "reasignaciones": t.reasignaciones, "tiempo_s": t.tiempo_s,
                               "metricas": json.loads(t.resultado_json or "{}")}
                    for t in r.trabajos}
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["docker", "local"], default="docker")
    ap.add_argument("--nodos", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--baseline", default="resultados/baseline.json")
    ap.add_argument("--coordinador", default="localhost:50051")
    a = ap.parse_args()
    os.makedirs("resultados", exist_ok=True)
    stub = pb_grpc.CoordinadorStub(grpc.insecure_channel(a.coordinador))
    filas = []
    for n in a.nodos:
        for rep in range(1, a.repeticiones + 1):
            print(f"== {n} nodo(s), repeticion {rep}", flush=True)
            if a.modo == "docker":
                limpiar_estado(a.modo)
                t0 = time.perf_counter()                       # incluye arranque de contenedores
                sh(["docker", "compose", "up", "-d", "--scale", f"nodo={n}", "coordinador", "nodo"])
            else:
                sh(["bash", "scripts/local.sh", "detener"])
                limpiar_estado(a.modo)
                t0 = time.perf_counter()
                os.environ["SIN_DASHBOARD"] = "1"
                sh(["bash", "scripts/local.sh", "iniciar", str(n)])
            esperar_coordinador(stub)
            res = correr_referencia(stub)
            t = time.perf_counter() - t0
            ok = sum(r["estado"] == "terminado" for r in res.values())
            print(f"   T_distribuido = {t:.1f} s ({ok}/{len(res)} terminados)", flush=True)
            with open(f"resultados/sistema_N{n}_r{rep}.json", "w") as f:
                json.dump({"T_s": t, "nodos": n, "resultados": res}, f, indent=1)
            filas.append({"nodos": n, "repeticion": rep, "T_s": round(t, 2),
                          "terminados": ok, "total": len(res)})
            with open("resultados/mediciones.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(filas[0]))
                w.writeheader()
                w.writerows(filas)
    sh(["docker", "compose", "down"] if a.modo == "docker" else ["bash", "scripts/local.sh", "detener"])
    resumir(filas, a.baseline)


def resumir(filas, ruta_baseline):
    tb = json.load(open(ruta_baseline))["t_base"] if os.path.exists(ruta_baseline) else None
    lineas = [f"T_base = {tb:.1f} s\n" if tb else "(sin baseline: corran baseline.py)\n",
              "| Nodos | Repeticiones | T promedio (s) | Desv. estandar (s) | Min-max (s) | Reduccion vs T_base |",
              "|---|---|---|---|---|---|"]
    for n in sorted({f["nodos"] for f in filas}):
        ts = [f["T_s"] for f in filas if f["nodos"] == n]
        prom = statistics.mean(ts)
        de = statistics.stdev(ts) if len(ts) > 1 else 0.0
        red = f"{(tb - prom) / tb * 100:.1f} %" if tb else "-"
        lineas.append(f"| {n} | {len(ts)} | {prom:.1f} | {de:.1f} | {min(ts):.1f}-{max(ts):.1f} | {red} |")
    txt = "\n".join(lineas) + "\n"
    open("resultados/resumen_medicion.md", "w").write(txt)
    print("\n" + txt)


if __name__ == "__main__":
    main()
