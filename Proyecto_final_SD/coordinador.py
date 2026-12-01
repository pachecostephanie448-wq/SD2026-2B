"""Coordinador gRPC: recibe peticiones, mantiene la cola y reparte trabajos."""
import json
import os
import queue
import shutil
import tempfile
import threading
import time
from concurrent import futures

import grpc

import analisis_pb2
import analisis_pb2_grpc
from cola import MODELOS, Cola
from eventos import BusEventos
from pipelines.comun import es_sintetico, version_datos

DB = os.getenv("DB_PATH", "estado/resultados.db")
DIR_CKPT = os.path.join(os.path.dirname(DB) or ".", "checkpoints")
MAX_JOBS_POR_PETICION = 500
MAX_MSG = 64 * 1024 * 1024
NOMBRES_CKPT = ("checkpoint.pt", "checkpoint.joblib")


def guardar_ckpt(job_id, nombre, datos):
    """Escritura atomica del checkpoint que mando un nodo (sirve para reanudar en otra laptop)."""
    carpeta = os.path.join(DIR_CKPT, job_id)
    os.makedirs(carpeta, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=carpeta)
    with os.fdopen(fd, "wb") as f:
        f.write(datos)
    os.replace(tmp, os.path.join(carpeta, nombre))


def leer_ckpt(job_id):
    carpeta = os.path.join(DIR_CKPT, job_id)
    for nombre in NOMBRES_CKPT:
        ruta = os.path.join(carpeta, nombre)
        if os.path.exists(ruta):
            with open(ruta, "rb") as f:
                return nombre, f.read()
    return "", b""


class Servicio(analisis_pb2_grpc.CoordinadorServicer):

    def __init__(self, cola, bus):
        self.cola = cola
        self.bus = bus
        self.version = version_datos()
        self.version_mala = set()      # nodos con otra version de datos (ya avisados)
        self.progreso = {}          # job_id -> (nodo, epoca, epocas, perdida); solo en memoria
        self.lock = threading.Lock()

    def EnviarPeticion(self, req, ctx):
        if req.modelo not in MODELOS:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,
                      f"Modelo no soportado: '{req.modelo}'. Usa: {', '.join(MODELOS)}")
        try:
            base = json.loads(req.config_json or "{}")
            grid = json.loads(req.grid_json or "{}")
            assert isinstance(base, dict) and isinstance(grid, dict)
            assert all(isinstance(v, list) and v for v in grid.values())
        except Exception:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT,
                      "config_json debe ser un objeto y grid_json un objeto de listas")

        configs = Cola.expandir(base, grid)
        if len(configs) > MAX_JOBS_POR_PETICION:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "grid demasiado grande")

        envios = []
        for c in configs:
            jid, nuevo, estado = self.cola.enviar(req.modelo, c)
            envios.append(analisis_pb2.InfoEnvio(job_id=jid, nuevo=nuevo, estado=estado))
            self.bus.publicar("encolado" if nuevo else "duplicado", job_id=jid,
                              modelo=req.modelo, estado=estado)
        print(f"[peticion] {req.modelo}: {len(envios)} trabajos "
              f"({sum(e.nuevo for e in envios)} nuevos)", flush=True)
        return analisis_pb2.RespuestaPeticion(envios=envios)

    def ConsultarEstado(self, req, ctx):
        with self.lock:
            prog = dict(self.progreso)
        trabajos = []
        for j in self.cola.estado(list(req.job_ids)):
            p = prog.get(j["job_id"])
            if p and (j["estado"] != "corriendo" or p[0] != j["nodo"]):
                p = None                                   # avance de un intento viejo
            trabajos.append(analisis_pb2.InfoTrabajo(
                job_id=j["job_id"], modelo=j["modelo"], estado=j["estado"],
                nodo=j["nodo"] or "", intentos=j["intentos"],
                reasignaciones=j["reasignaciones"], config_json=j["config"] or "",
                resultado_json=j["resultado"] or "", error=j["error"] or "",
                tiempo_s=j["tiempo_s"] or 0.0,
                epoca=p[1] if p else 0, epocas=p[2] if p else 0,
                perdida=p[3] if p else 0.0))
        nodos = [analisis_pb2.InfoNodo(
            nodo_id=n["nodo_id"], estado=n["estado"], listo=n["listo"],
            segundos_sin_latido=n["segundos_sin_latido"], fallos=n["fallos"],
            circuito_abierto=n["circuito_abierto"]) for n in self.cola.nodos()]
        return analisis_pb2.ListaTrabajos(trabajos=trabajos, nodos=nodos)

    def Heartbeat(self, req, ctx):
        listo = req.listo
        if req.version_datos and req.version_datos != self.version:
            listo = False                          # datos distintos: no recibe trabajos
            if req.nodo_id not in self.version_mala:
                self.version_mala.add(req.nodo_id)
                msg = (f"nodo {req.nodo_id} tiene otra version de datos ({req.version_datos} != "
                       f"{self.version}); no recibira trabajos. Copien la carpeta datos/ del coordinador")
                print("[datos]", msg, flush=True)
                self.bus.publicar("monitor", texto=msg)
        nuevo = self.cola.heartbeat(req.nodo_id, listo)
        if nuevo:
            self.bus.publicar("nodo_vivo", nodo_id=req.nodo_id, listo=req.listo)
        return analisis_pb2.Ack(aceptado=True)

    def PedirTrabajo(self, req, ctx):
        t = self.cola.pedir(req.nodo_id, list(req.modelos_libres))
        if t is None:
            return analisis_pb2.Trabajo()
        nombre, ckpt = leer_ckpt(t["job_id"])
        print(f"[asigna] {t['job_id']} ({t['modelo']}) -> {req.nodo_id}"
              f"{' (con checkpoint)' if ckpt else ''}", flush=True)
        self.bus.publicar("asignado", job_id=t["job_id"], modelo=t["modelo"], nodo=req.nodo_id)
        return analisis_pb2.Trabajo(job_id=t["job_id"], modelo=t["modelo"],
                                    config_json=t["config"], plazo_s=t["plazo_s"],
                                    checkpoint=ckpt, checkpoint_nombre=nombre)

    def ReportarAvance(self, req, ctx):
        """Guarda el avance. Si el trabajo ya no es de este nodo (fue reasignado o ya lo
        termino otro), responde aceptado=False y el nodo detiene el entrenamiento."""
        if not self.cola.es_asignado(req.job_id, req.nodo_id):
            return analisis_pb2.Ack(aceptado=False, detalle="cancelar")
        if req.checkpoint and req.checkpoint_nombre in NOMBRES_CKPT:
            guardar_ckpt(req.job_id, req.checkpoint_nombre, req.checkpoint)
        with self.lock:
            self.progreso[req.job_id] = (req.nodo_id, req.epoca, req.epocas, req.perdida)
        self.bus.publicar("avance", job_id=req.job_id, nodo=req.nodo_id, epoca=req.epoca,
                          epocas=req.epocas, perdida=req.perdida)
        return analisis_pb2.Ack(aceptado=True)

    def ReportarResultado(self, req, ctx):
        metricas = json.loads(req.metricas_json) if req.metricas_json else None
        r = self.cola.reportar(req.job_id, req.nodo_id, req.ok, metricas,
                               req.error, req.tiempo_s)
        print(f"[resultado] {req.job_id} de {req.nodo_id}: {r}", flush=True)
        tipo = {"aceptado": "terminado", "descartado": "descartado",
                "reintento": "reintento", "fallido": "fallido"}[r]
        self.bus.publicar(tipo, job_id=req.job_id, nodo=req.nodo_id, tiempo_s=req.tiempo_s,
                          metricas=metricas, error=req.error[-300:])
        if r == "aceptado":
            with self.lock:
                self.progreso.pop(req.job_id, None)
            shutil.rmtree(os.path.join(DIR_CKPT, req.job_id), ignore_errors=True)
        return analisis_pb2.Ack(aceptado=(r == "aceptado"), detalle=r)

    def Eventos(self, req, ctx):
        sid, q = self.bus.suscribir()
        if sid is None:
            ctx.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "demasiados suscriptores")
        try:
            while ctx.is_active() and self.bus.activo(sid):
                try:
                    tipo, ts, datos = q.get(timeout=2.0)
                except queue.Empty:
                    yield analisis_pb2.Evento(tipo="ping", ts=time.time(), datos_json="{}")
                    continue
                yield analisis_pb2.Evento(tipo=tipo, ts=ts, datos_json=datos)
        finally:
            self.bus.desuscribir(sid)


def monitor(cola, bus):
    while True:
        time.sleep(2)
        try:
            for e in cola.revisar():
                print("[monitor]", e, flush=True)
                bus.publicar("monitor", texto=e)
        except Exception as ex:                       # el monitor no debe morir
            print("[monitor] error:", ex, flush=True)


def main():
    os.makedirs(os.path.dirname(DB) or ".", exist_ok=True)
    cola = Cola(DB,
                hb_tolerancia=int(os.getenv("HB_TOLERANCIA", "5")),   # latidos perdidos = caido
                timeouts={"lineal": int(os.getenv("TIMEOUT_LINEAL", "60")),
                          "mlp": int(os.getenv("TIMEOUT_MLP", "300")),
                          "cnn": int(os.getenv("TIMEOUT_CNN", "900"))})
    bus = BusEventos()
    threading.Thread(target=monitor, args=(cola, bus), daemon=True).start()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=32),
                         options=[("grpc.max_receive_message_length", MAX_MSG),
                                  ("grpc.max_send_message_length", MAX_MSG)])
    analisis_pb2_grpc.add_CoordinadorServicer_to_server(Servicio(cola, bus), server)
    server.add_insecure_port("[::]:50051")
    server.start()

    print("=" * 40)
    print("Coordinador listo en :50051")
    print("Base de datos:", DB)
    print("Version de datos:", version_datos())
    if es_sintetico():
        print("AVISO: los datos son SINTETICOS (solo para pruebas)")
    print("=" * 40, flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
