"""Cliente: envia peticiones, consulta el estado y muestra el mejor resultado.

Sin argumentos abre el menu interactivo. Con argumentos (para scripts):
  python3 client.py referencia [--esperar]                 34 trabajos de referencia
  python3 client.py enviar --modelo mlp --config '{"capas":[64]}' --grid '{"tasa":[0.001,0.01]}' [--esperar]
  python3 client.py estado                                 tabla de trabajos y nodos
  python3 client.py mejor                                  mejor resultado por modelo
  python3 client.py exportar resultados/sistema.json       metricas de todos los terminados
"""
import argparse
import json
import os
import sys
import time

import grpc

import analisis_pb2
import analisis_pb2_grpc
from referencia import REFERENCIA
from reintento import con_reintentos

COORDINADOR = os.getenv("COORDINADOR", "coordinador:50051")
NOMBRES = {"lineal": "Regresion lineal", "mlp": "MLP", "cnn": "CNN"}
# metrica de seleccion (en VALIDACION) por modelo
CRITERIO = {"lineal": "val_r2", "mlp": "val_r2", "cnn": "val_accuracy"}


class Cliente:
    def __init__(self):
        self.stub = analisis_pb2_grpc.CoordinadorStub(grpc.insecure_channel(COORDINADOR))

    # ---------------------------------------------------------------- rpc
    def enviar(self, modelo, base, grid):
        try:
            r = con_reintentos(lambda: self.stub.EnviarPeticion(
                analisis_pb2.Peticion(modelo=modelo, config_json=json.dumps(base),
                                      grid_json=json.dumps(grid)), timeout=10))
        except grpc.RpcError as e:
            print(f"\nRechazado: {e.code().name} - {e.details()}")
            return []
        nuevos = sum(x.nuevo for x in r.envios)
        print(f"\n{len(r.envios)} trabajos de {NOMBRES[modelo]} "
              f"({nuevos} nuevos, {len(r.envios) - nuevos} ya existian)")
        return [x.job_id for x in r.envios]

    def estado(self, ids=()):
        return con_reintentos(lambda: self.stub.ConsultarEstado(
            analisis_pb2.ConsultaEstado(job_ids=list(ids)), timeout=10))

    # ----------------------------------------------------------- vistas
    def esperar(self, ids):
        t0 = time.time()
        print("Esperando resultados (Ctrl+C para volver al menu)...")
        try:
            while True:
                r = self.estado(ids)
                c = {}
                for t in r.trabajos:
                    c[t.estado] = c.get(t.estado, 0) + 1
                vivos = sum(n.estado == "vivo" for n in r.nodos)
                print(f"\r  pendientes={c.get('pendiente', 0)} "
                      f"corriendo={c.get('corriendo', 0)} "
                      f"terminados={c.get('terminado', 0)} "
                      f"fallidos={c.get('fallido', 0)} | nodos vivos={vivos}   ",
                      end="", flush=True)
                if c.get("pendiente", 0) + c.get("corriendo", 0) == 0:
                    total = time.time() - t0
                    print(f"\n\nTiempo total: {total:.1f} s")
                    return total
                time.sleep(2)
        except KeyboardInterrupt:
            print()

    def exportar(self, ruta):
        r = self.estado()
        salida = {t.job_id: {"modelo": t.modelo, "config": json.loads(t.config_json),
                             "nodo": t.nodo, "intentos": t.intentos,
                             "reasignaciones": t.reasignaciones, "tiempo_s": t.tiempo_s,
                             "metricas": json.loads(t.resultado_json)}
                  for t in r.trabajos if t.estado == "terminado"}
        os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
        with open(ruta, "w") as f:
            json.dump(salida, f, indent=2)
        print(f"{len(salida)} resultados exportados a {ruta}")

    def tabla(self, ids=()):
        r = self.estado(ids)
        print(f"\n{'job_id':<18}{'modelo':<8}{'estado':<11}{'nodo':<14}{'int':<5}{'reasig':<7}")
        for t in r.trabajos:
            print(f"{t.job_id:<18}{t.modelo:<8}{t.estado:<11}{t.nodo[:12]:<14}"
                  f"{t.intentos:<5}{t.reasignaciones:<7}")
        print("\nNodos:")
        for n in r.nodos:
            extra = " (circuito abierto)" if n.circuito_abierto else ""
            print(f"  {n.nodo_id[:14]:<16}{n.estado:<7}listo={n.listo} "
                  f"ultimo latido hace {n.segundos_sin_latido:.0f}s{extra}")

    def mejor(self, ids=()):
        r = self.estado(ids)
        for modelo in ("lineal", "mlp", "cnn"):
            ok = [t for t in r.trabajos if t.modelo == modelo and t.estado == "terminado"]
            if not ok:
                continue
            crit = CRITERIO[modelo]

            def clave(t):
                m = json.loads(t.resultado_json)
                v = m.get(crit)
                return v if v is not None else float("-inf")

            b = max(ok, key=clave)
            m = json.loads(b.resultado_json)
            print(f"\n=== Mejor {NOMBRES[modelo]} ({len(ok)} terminados; "
                  f"elegido por {crit}) ===")
            print("config :", b.config_json)
            if modelo == "cnn":
                print(f"test   : accuracy={m['accuracy']:.4f}  (val={m['val_accuracy']:.4f})")
                print("matriz de confusion (filas=real, cols=pred):", m["matriz_confusion"])
            else:
                print(f"test   : RMSE={m['rmse']:.2f}  R2={m['r2']:.4f}")
                print(f"val    : RMSE={m['val_rmse']:.2f}  R2={m['val_r2']:.4f}")
            print(f"nodo={b.nodo}  tiempo={b.tiempo_s:.1f}s  job_id={b.job_id}")


def menu():
    print("\n" + "=" * 40)
    print("   SISTEMA DISTRIBUIDO DE ENTRENAMIENTO")
    print("=" * 40)
    print("1. Regresion lineal (grid de referencia, 8 trabajos)")
    print("2. MLP              (grid de referencia, 18 trabajos)")
    print("3. CNN              (grid de referencia, 8 trabajos)")
    print("4. Conjunto de referencia completo (34 trabajos)")
    print("5. Estado de trabajos y nodos")
    print("6. Mejor resultado por modelo")
    print("7. Peticion personalizada (JSON)")
    print("0. Salir")
    return input("Opcion: ").strip()


def main():
    c = Cliente()
    mios = []
    while True:
        op = menu()
        try:
            if op == "0":
                break
            elif op in ("1", "2", "3"):
                m = {"1": "lineal", "2": "mlp", "3": "cnn"}[op]
                ids = c.enviar(m, *REFERENCIA[m])
                mios += ids
                if ids:
                    c.esperar(ids)
                    c.mejor(ids)
            elif op == "4":
                ids = []
                for m, (base, grid) in REFERENCIA.items():
                    ids += c.enviar(m, base, grid)
                mios += ids
                if ids:
                    c.esperar(ids)
                    c.mejor(ids)
            elif op == "5":
                c.tabla(mios)
            elif op == "6":
                c.mejor(mios)
            elif op == "7":
                m = input("Modelo (lineal/mlp/cnn): ").strip()
                base = json.loads(input('Config fija (JSON, ej. {"alpha": 1}): ') or "{}")
                grid = json.loads(input('Grid (JSON, ej. {"alpha": [0.1, 1]}) o vacio: ') or "{}")
                ids = c.enviar(m, base, grid)
                mios += ids
                if ids:
                    c.esperar(ids)
                    c.mejor(ids)
            else:
                print("Opcion invalida.")
        except json.JSONDecodeError:
            print("JSON invalido.")
        except grpc.RpcError as e:
            print(f"\nError de comunicacion: {e.code().name}")


def cli(argv):
    ap = argparse.ArgumentParser(description="Cliente del sistema distribuido")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("referencia")
    s.add_argument("--esperar", action="store_true")
    s = sub.add_parser("enviar")
    s.add_argument("--modelo", required=True)
    s.add_argument("--config", default="{}")
    s.add_argument("--grid", default="{}")
    s.add_argument("--esperar", action="store_true")
    sub.add_parser("estado")
    sub.add_parser("mejor")
    sub.add_parser("exportar").add_argument("ruta")
    a = ap.parse_args(argv)
    c = Cliente()
    if a.cmd == "referencia":
        ids = []
        for m, (base, grid) in REFERENCIA.items():
            ids += c.enviar(m, base, grid)
        if a.esperar and ids:
            c.esperar(ids)
            c.mejor(ids)
    elif a.cmd == "enviar":
        ids = c.enviar(a.modelo, json.loads(a.config), json.loads(a.grid))
        for i in ids:
            print("  job_id:", i)
        if not ids:
            sys.exit(2)
        if a.esperar:
            c.esperar(ids)
            c.mejor(ids)
    elif a.cmd == "estado":
        c.tabla()
    elif a.cmd == "mejor":
        c.mejor()
    elif a.cmd == "exportar":
        c.exportar(a.ruta)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cli(sys.argv[1:])
    else:
        main()
