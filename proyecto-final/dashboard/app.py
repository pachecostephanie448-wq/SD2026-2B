"""Dashboard en tiempo real (punto extra). Corre en su propio contenedor.

  coordinador --gRPC (Eventos: server streaming + ConsultarEstado)--> dashboard --SSE--> navegador

* Una sola suscripcion gRPC por dashboard, sin importar cuantos navegadores haya.
* Si el dashboard se cae o se satura, el coordinador sigue igual (cola de eventos acotada).
* Cada navegador tiene una cola acotada; si no la vacia, se le desconecta.
* Si el flujo se corta, se reconecta con backoff + jitter.

python3 dashboard/app.py   (COORDINADOR=host:50051 PUERTO_WEB=8080)
"""
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import grpc  # noqa: E402

import analisis_pb2 as pb  # noqa: E402
import analisis_pb2_grpc as pb_grpc  # noqa: E402
from reintento import espera_backoff  # noqa: E402

COORDINADOR = os.getenv("COORDINADOR", "localhost:50051")
PUERTO_WEB = int(os.getenv("PUERTO_WEB", "8080"))
MAX_CLIENTES = 50
ESTATICO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

lock = threading.Lock()
estado = {"trabajos": [], "nodos": [], "conectado": False}
eventos = []            # ultimos 200 (sin "avance")
clientes = set()


def difundir(tipo, datos):
    msg = f"event: {tipo}\ndata: {json.dumps(datos)}\n\n".encode()
    with lock:
        cs = list(clientes)
    for q in cs:
        try:
            q.put_nowait(msg)
        except queue.Full:
            with lock:
                clientes.discard(q)


def a_dict(r):
    return {
        "trabajos": [{"job_id": t.job_id, "modelo": t.modelo, "estado": t.estado, "nodo": t.nodo,
                      "intentos": t.intentos, "reasignaciones": t.reasignaciones,
                      "config": t.config_json, "tiempo_s": t.tiempo_s, "error": t.error[-200:],
                      "metricas": json.loads(t.resultado_json) if t.resultado_json else None,
                      "epoca": t.epoca, "epocas": t.epocas, "perdida": t.perdida}
                     for t in r.trabajos],
        "nodos": [{"nodo_id": n.nodo_id, "estado": n.estado, "listo": n.listo,
                   "segundos_sin_latido": n.segundos_sin_latido, "fallos": n.fallos,
                   "circuito_abierto": n.circuito_abierto} for n in r.nodos],
        "conectado": True,
    }


def bucle_estado(stub):
    while True:
        try:
            d = a_dict(stub.ConsultarEstado(pb.ConsultaEstado(), timeout=3))
        except grpc.RpcError:
            d = dict(estado, conectado=False)
        with lock:
            estado.clear()
            estado.update(d)
        difundir("estado", d)
        time.sleep(1.5)


def bucle_eventos(stub):
    n = 0
    while True:
        try:
            for ev in stub.Eventos(pb.Vacio()):
                n = 0
                if ev.tipo == "ping":
                    continue
                d = {"tipo": ev.tipo, "ts": ev.ts, "datos": json.loads(ev.datos_json or "{}")}
                if ev.tipo != "avance":
                    with lock:
                        eventos.append(d)
                        del eventos[:-200]
                difundir("evento", d)
        except grpc.RpcError as e:
            espera = espera_backoff(n, base=0.5, tope=10)
            n += 1
            print(f"[dashboard] flujo cortado ({e.code().name}); reconecto en {espera:.1f}s", flush=True)
            time.sleep(espera)


class Manejador(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _enviar(self, codigo, tipo, cuerpo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(ESTATICO, "index.html"), "rb") as f:
                self._enviar(200, "text/html; charset=utf-8", f.read())
        elif self.path == "/salud":
            self._enviar(200, "text/plain", b"ok")
        elif self.path == "/eventos":
            with lock:
                if len(clientes) >= MAX_CLIENTES:
                    self._enviar(503, "text/plain", b"demasiados clientes")
                    return
                q = queue.Queue(maxsize=500)
                clientes.add(q)
                inicio = dict(estado, eventos=list(eventos))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                self.wfile.write(f"event: inicio\ndata: {json.dumps(inicio)}\n\n".encode())
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15)
                    except queue.Empty:
                        msg = b": ping\n\n"
                    self.wfile.write(msg)
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                with lock:
                    clientes.discard(q)
        else:
            self._enviar(404, "text/plain", b"no encontrado")


def main():
    stub = pb_grpc.CoordinadorStub(grpc.insecure_channel(COORDINADOR))
    threading.Thread(target=bucle_estado, args=(stub,), daemon=True).start()
    threading.Thread(target=bucle_eventos, args=(stub,), daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PUERTO_WEB), Manejador)
    srv.daemon_threads = True
    print(f"[dashboard] http://0.0.0.0:{PUERTO_WEB} (coordinador {COORDINADOR})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
