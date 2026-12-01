"""Nodo (worker): pide trabajo al coordinador, ejecuta el pipeline y reporta."""
import importlib
import json
import os
import socket
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import grpc

import analisis_pb2
import analisis_pb2_grpc
from pipelines.comun import (MODELOS_DIR, RUTA_CSV, RUTA_NPY,
                             guardar_json_atomico, version_datos)
from reintento import con_reintentos

COORDINADOR = os.getenv("COORDINADOR", "coordinador:50051")
# NODO_PREFIJO identifica la laptop (lap1, lap2...): el id queda "lap2-a1b2c3"
_PREFIJO = os.getenv("NODO_PREFIJO", "")
NODO_ID = os.getenv("NODO_ID") or (f"{_PREFIJO}-{socket.gethostname()[:6]}" if _PREFIJO
                                   else socket.gethostname())
NOMBRES_CKPT = ("checkpoint.pt", "checkpoint.joblib")
CKPT_CADA_S = float(os.getenv("CKPT_CADA_S", "5"))   # cada cuanto se manda el checkpoint
HB = float(os.getenv("HB_INTERVALO", "2"))
RETRASO_S = float(os.getenv("RETRASO_S", "0"))      # para demostrar un nodo lento

# Bulkhead: cuantos trabajos de cada modelo corre este nodo a la vez
LIMITES = {"lineal": int(os.getenv("LIMITE_LINEAL", "2")),
           "mlp": int(os.getenv("LIMITE_MLP", "1")),
           "cnn": int(os.getenv("LIMITE_CNN", "1"))}


class Cancelado(Exception):
    """El coordinador dice que el trabajo ya no es de este nodo (reasignado o terminado)."""


class Nodo:
    def __init__(self):
        self.stub = analisis_pb2_grpc.CoordinadorStub(
            grpc.insecure_channel(COORDINADOR, options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024)]))
        self.version = ""
        self.listo = False
        self.activos = {m: 0 for m in LIMITES}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=sum(LIMITES.values()))

    def log(self, *a):
        print(f"[{NODO_ID}]", *a, flush=True)

    # ------------------------------------------------------ preparacion
    def preparar(self):
        for ruta in (RUTA_CSV, RUTA_NPY):
            if not os.path.exists(ruta):
                raise FileNotFoundError(f"Falta {ruta}: corre prepare_data.py")
        import torch  # noqa: F401  (verifica que la imagen esta completa)
        os.makedirs(MODELOS_DIR, exist_ok=True)
        self.version = version_datos()
        self.log(f"version de datos {self.version}")
        self.listo = True
        open("/tmp/listo", "w").close()               # lo lee el health check
        self.log("listo para recibir trabajos")

    # -------------------------------------------------------- heartbeat
    def latidos(self):
        anterior = time.time()
        while True:
            ahora = time.time()
            if ahora - anterior > 2.5 * HB:
                self.log(f"AVISO: latido atrasado {ahora - anterior:.1f}s (nodo muy ocupado)")
            anterior = ahora
            try:
                # sin reintentos: si un latido falla, el siguiente llega en HB segundos
                # (reintentar atrasaba el siguiente y el coordinador lo daba por caido)
                self.stub.Heartbeat(
                    analisis_pb2.LatidoNodo(nodo_id=NODO_ID, listo=self.listo,
                                            version_datos=self.version),
                    timeout=min(3.0, HB))
            except grpc.RpcError:
                self.log("coordinador no responde al heartbeat")
            time.sleep(HB)

    # --------------------------------------------------------- trabajos
    def ejecutar(self, t):
        config = json.loads(t.config_json)
        carpeta = os.path.join(MODELOS_DIR, t.job_id)
        ruta_metricas = os.path.join(carpeta, "metricas.json")
        ok, metricas, error, tiempo = True, None, "", 0.0
        try:
            if os.path.exists(ruta_metricas):          # idempotencia en el nodo
                with open(ruta_metricas) as f:
                    guardado = json.load(f)
                metricas, tiempo = guardado["metricas"], guardado["tiempo_s"]
                self.log(f"{t.job_id} ya estaba calculado, se reutiliza")
            else:
                t0 = time.time()
                if t.checkpoint and t.checkpoint_nombre in NOMBRES_CKPT:
                    # el trabajo viene de otro nodo (quiza otra laptop): reanudar desde ahi
                    ruta = os.path.join(carpeta, t.checkpoint_nombre)
                    if not os.path.exists(ruta):
                        os.makedirs(carpeta, exist_ok=True)
                        tmp = ruta + ".tmp"
                        with open(tmp, "wb") as f:
                            f.write(t.checkpoint)
                        os.replace(tmp, ruta)
                        self.log(f"{t.job_id}: reanuda desde el checkpoint recibido")
                if RETRASO_S:
                    time.sleep(RETRASO_S)
                mod = importlib.import_module(f"pipelines.{t.modelo}")
                metricas = mod.ejecutar(config, carpeta, avance=self._avance(t))
                tiempo = time.time() - t0
                guardar_json_atomico(ruta_metricas, {"metricas": metricas,
                                                     "tiempo_s": tiempo,
                                                     "nodo": NODO_ID})
        except Cancelado:
            self.log(f"{t.job_id} cancelado: el trabajo ya es de otro nodo, se detiene")
            with self.lock:
                self.activos[t.modelo] -= 1
            return
        except Exception:
            ok, error = False, traceback.format_exc()[-800:]
            self.log(f"{t.job_id} fallo:\n{error}")

        try:
            r = con_reintentos(lambda: self.stub.ReportarResultado(
                analisis_pb2.ResultadoTrabajo(
                    job_id=t.job_id, nodo_id=NODO_ID, ok=ok,
                    metricas_json=json.dumps(metricas) if ok else "",
                    error=error, tiempo_s=tiempo), timeout=10), intentos=6)
            self.log(f"{t.job_id} ({t.modelo}) {r.detalle} en {tiempo:.1f}s")
        except grpc.RpcError:
            self.log(f"{t.job_id}: no se pudo reportar (el coordinador lo reasignara)")
        finally:
            with self.lock:
                self.activos[t.modelo] -= 1

    def _avance(self, t):
        """Callback para los pipelines: reporta epoca/perdida (max. 1 vez por segundo) y,
        cada CKPT_CADA_S, manda el ultimo checkpoint al coordinador para que otro nodo
        (aunque este en otra laptop) pueda reanudar si este se cae."""
        ultimo = [0.0]
        ckpt = {"mtime": 0.0, "enviado": 0.0}
        carpeta = os.path.join(MODELOS_DIR, t.job_id)

        def checkpoint_nuevo(ahora):
            if ahora - ckpt["enviado"] < CKPT_CADA_S:
                return "", b""
            for nombre in NOMBRES_CKPT:
                ruta = os.path.join(carpeta, nombre)
                try:
                    mtime = os.path.getmtime(ruta)
                    if mtime == ckpt["mtime"]:
                        return "", b""
                    with open(ruta, "rb") as f:     # escrito con os.replace: nunca a medias
                        datos = f.read()
                except OSError:
                    continue
                ckpt.update(mtime=mtime, enviado=ahora)
                return nombre, datos
            return "", b""

        def avance(epoca, epocas, perdida):
            ahora = time.time()
            if ahora - ultimo[0] < 1.0 and epoca < epocas:
                return
            ultimo[0] = ahora
            nombre, datos = checkpoint_nuevo(ahora)
            try:
                r = self.stub.ReportarAvance(analisis_pb2.Avance(
                    job_id=t.job_id, nodo_id=NODO_ID, epoca=epoca, epocas=epocas,
                    perdida=perdida, checkpoint=datos, checkpoint_nombre=nombre),
                    timeout=10)
            except grpc.RpcError:
                return                      # el avance no es critico; se sigue entrenando
            if not r.aceptado:
                raise Cancelado()
        return avance

    def bucle(self):
        while True:
            with self.lock:
                libres = [m for m, lim in LIMITES.items() if self.activos[m] < lim]
            if not libres:
                time.sleep(0.5)
                continue
            try:
                t = self.stub.PedirTrabajo(analisis_pb2.SolicitudTrabajo(
                    nodo_id=NODO_ID, modelos_libres=libres), timeout=5)
            except grpc.RpcError:
                time.sleep(2)
                continue
            if not t.job_id:
                time.sleep(1)
                continue
            with self.lock:
                self.activos[t.modelo] += 1
            self.log(f"recibi {t.job_id} ({t.modelo})")
            self.pool.submit(self.ejecutar, t)


if __name__ == "__main__":
    n = Nodo()
    n.preparar()
    threading.Thread(target=n.latidos, daemon=True).start()
    n.bucle()
