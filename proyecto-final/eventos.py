"""Bus de eventos para el dashboard (lo consume el RPC de streaming `Eventos`).

Bulkhead: cada suscriptor tiene una cola ACOTADA y se publica sin bloquear. Si el
dashboard es lento o se cuelga, se le desconecta; el coordinador nunca lo espera.
Además hay un máximo de suscriptores para que los flujos no se coman los hilos gRPC.
"""
import json
import queue
import threading
import time

MAX_SUSCRIPTORES = 4
TAM_COLA = 2000


class BusEventos:
    def __init__(self):
        self._lock = threading.Lock()
        self._subs = {}
        self._sig = 0

    def suscribir(self):
        with self._lock:
            if len(self._subs) >= MAX_SUSCRIPTORES:
                return None, None
            self._sig += 1
            q = queue.Queue(maxsize=TAM_COLA)
            self._subs[self._sig] = q
            return self._sig, q

    def activo(self, sid):
        with self._lock:
            return sid in self._subs

    def desuscribir(self, sid):
        with self._lock:
            self._subs.pop(sid, None)

    def publicar(self, tipo, **datos):
        ev = (tipo, time.time(), json.dumps(datos, default=str))
        with self._lock:
            subs = list(self._subs.items())
        for sid, q in subs:
            try:
                q.put_nowait(ev)
            except queue.Full:          # suscriptor lento: se le corta, el sistema sigue
                self.desuscribir(sid)
