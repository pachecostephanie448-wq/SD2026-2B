"""Logica del coordinador (sin gRPC, para poder probarla sola).

Patrones: cola de trabajos, heartbeat, timeout, retry con backoff,
idempotencia (job_id), circuit breaker. Todo el estado vive en SQLite
(resultados.db), asi que si el coordinador se cae se recupera al arrancar.
"""
import json
import sqlite3
import threading
import time
from itertools import product

from pipelines.comun import calcular_job_id, normalizar_config
from reintento import espera_backoff

MODELOS = ("lineal", "mlp", "cnn")
TABLAS = {"lineal": "resultados_RL", "mlp": "resultados_MLP", "cnn": "resultados_CNN"}
METRICAS = {
    "lineal": ("rmse", "r2", "val_rmse", "val_r2"),
    "mlp": ("rmse", "r2", "val_rmse", "val_r2"),
    "cnn": ("accuracy", "val_accuracy"),
}


class Cola:
    def __init__(self, ruta_db, timeouts=None, hb_intervalo=2.0, hb_tolerancia=3,
                 max_intentos=3, max_reasignaciones=10, cb_umbral=3,
                 cb_pausa=30.0, reloj=time.time):
        self.timeouts = timeouts or {"lineal": 60, "mlp": 300, "cnn": 900}
        self.hb_intervalo = hb_intervalo
        self.hb_tolerancia = hb_tolerancia
        self.max_intentos = max_intentos
        self.max_reasignaciones = max_reasignaciones
        self.cb_umbral = cb_umbral
        self.cb_pausa = cb_pausa
        self.reloj = reloj
        self.lock = threading.RLock()
        self.db = sqlite3.connect(ruta_db, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self._crear_tablas()
        self.recuperar()

    # ---------------------------------------------------------- esquema
    def _crear_tablas(self):
        with self.lock, self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                job_id TEXT PRIMARY KEY, modelo TEXT, config TEXT,
                estado TEXT, nodo TEXT, intentos INTEGER DEFAULT 0,
                reasignaciones INTEGER DEFAULT 0, no_antes REAL DEFAULT 0,
                deadline REAL, creado REAL, inicio REAL, fin REAL,
                resultado TEXT, error TEXT, tiempo_s REAL)""")
            self.db.execute("""CREATE TABLE IF NOT EXISTS nodos(
                nodo_id TEXT PRIMARY KEY, ultimo REAL, listo INTEGER,
                estado TEXT, fallos INTEGER DEFAULT 0,
                abierto_hasta REAL DEFAULT 0)""")
            for modelo, tabla in TABLAS.items():
                cols = ", ".join(f"{m} REAL" for m in METRICAS[modelo])
                self.db.execute(f"""CREATE TABLE IF NOT EXISTS {tabla}(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT,
                    modelo TEXT, {cols}, config TEXT, nodo TEXT,
                    tiempo_s REAL, fecha TEXT DEFAULT CURRENT_TIMESTAMP)""")
                # migracion: bases creadas con el esquema anterior
                existentes = {r["name"] for r in
                              self.db.execute(f"PRAGMA table_info({tabla})")}
                faltan = [("job_id", "TEXT"), ("config", "TEXT"), ("nodo", "TEXT"),
                          ("tiempo_s", "REAL"), ("fecha", "TEXT")]
                faltan += [(m, "REAL") for m in METRICAS[modelo]]
                for col, tipo in faltan:
                    if col not in existentes:
                        self.db.execute(f"ALTER TABLE {tabla} ADD COLUMN {col} {tipo}")
                self.db.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{tabla}_job "
                                f"ON {tabla}(job_id)")

    def recuperar(self):
        """Tras un reinicio: lo que estaba corriendo vuelve a la cola."""
        with self.lock, self.db:
            self.db.execute("UPDATE jobs SET estado='pendiente', nodo=NULL, "
                            "deadline=NULL, no_antes=0 WHERE estado='corriendo'")
            self.db.execute("UPDATE nodos SET estado='caido'")

    # ----------------------------------------------------------- envio
    @staticmethod
    def expandir(base, grid):
        """Grid search: todas las combinaciones de hiperparametros."""
        if not grid:
            return [dict(base)]
        claves = sorted(grid)
        salida = []
        for valores in product(*(grid[k] for k in claves)):
            c = dict(base)
            c.update(zip(claves, valores))
            salida.append(c)
        return salida

    def enviar(self, modelo, config):
        """-> (job_id, nuevo, estado). Mismo trabajo = mismo job_id."""
        if modelo not in MODELOS:
            raise ValueError(f"Modelo no soportado: {modelo}")
        cfg = normalizar_config(config)
        jid = calcular_job_id(modelo, cfg)
        with self.lock, self.db:
            f = self.db.execute("SELECT estado FROM jobs WHERE job_id=?",
                                (jid,)).fetchone()
            if f is None:
                self.db.execute(
                    "INSERT INTO jobs(job_id,modelo,config,estado,creado) "
                    "VALUES(?,?,?,'pendiente',?)",
                    (jid, modelo, json.dumps(cfg, sort_keys=True), self.reloj()))
                return jid, True, "pendiente"
            if f["estado"] == "fallido":                 # reenvio manual
                self.db.execute(
                    "UPDATE jobs SET estado='pendiente', intentos=0, "
                    "reasignaciones=0, no_antes=0, error=NULL WHERE job_id=?",
                    (jid,))
                return jid, True, "pendiente"
            return jid, False, f["estado"]

    # ----------------------------------------------------------- nodos
    def heartbeat(self, nodo_id, listo):
        """Registra el latido. -> True si el nodo es nuevo o vuelve de estar caido."""
        with self.lock, self.db:
            previo = self.db.execute("SELECT estado FROM nodos WHERE nodo_id=?",
                                     (nodo_id,)).fetchone()
            self.db.execute(
                "INSERT INTO nodos(nodo_id,ultimo,listo,estado) VALUES(?,?,?,'vivo') "
                "ON CONFLICT(nodo_id) DO UPDATE SET ultimo=excluded.ultimo, "
                "listo=excluded.listo, estado='vivo'",
                (nodo_id, self.reloj(), int(listo)))
            return previo is None or previo["estado"] != "vivo"

    def es_asignado(self, job_id, nodo_id):
        """True si el trabajo esta corriendo y asignado a ese nodo (para cancelar a los viejos)."""
        with self.lock:
            j = self.db.execute("SELECT estado, nodo FROM jobs WHERE job_id=?",
                                (job_id,)).fetchone()
        return j is not None and j["estado"] == "corriendo" and j["nodo"] == nodo_id

    def _fallo_nodo(self, nodo_id, ahora):
        """Circuit breaker: tras cb_umbral fallos seguidos se deja de enviar."""
        if not nodo_id:
            return
        n = self.db.execute("SELECT fallos FROM nodos WHERE nodo_id=?",
                            (nodo_id,)).fetchone()
        if n is None:
            return
        fallos = n["fallos"] + 1
        if fallos >= self.cb_umbral:
            self.db.execute("UPDATE nodos SET fallos=?, abierto_hasta=? WHERE nodo_id=?",
                            (self.cb_umbral - 1, ahora + self.cb_pausa, nodo_id))
        else:
            self.db.execute("UPDATE nodos SET fallos=? WHERE nodo_id=?",
                            (fallos, nodo_id))

    # ------------------------------------------- consumidores competidores
    def pedir(self, nodo_id, libres):
        """Un nodo libre pide trabajo. -> dict o None."""
        ahora = self.reloj()
        libres = [m for m in libres if m in MODELOS]
        if not libres:
            return None
        with self.lock, self.db:
            n = self.db.execute("SELECT * FROM nodos WHERE nodo_id=?",
                                (nodo_id,)).fetchone()
            if (n is None or n["estado"] != "vivo" or not n["listo"]
                    or ahora < n["abierto_hasta"]):
                return None
            marcas = ",".join("?" * len(libres))
            j = self.db.execute(
                f"SELECT * FROM jobs WHERE estado='pendiente' AND no_antes<=? "
                f"AND modelo IN ({marcas}) "
                # lo mas pesado primero (CNN > MLP > lineal): las CNN largas no quedan
                # al final con los demas nodos ociosos -> menor tiempo total
                f"ORDER BY CASE modelo WHEN 'cnn' THEN 0 WHEN 'mlp' THEN 1 ELSE 2 END, "
                f"rowid LIMIT 1",
                (ahora, *libres)).fetchone()
            if j is None:
                return None
            plazo = self.timeouts[j["modelo"]]
            self.db.execute(
                "UPDATE jobs SET estado='corriendo', nodo=?, inicio=?, deadline=? "
                "WHERE job_id=?", (nodo_id, ahora, ahora + plazo, j["job_id"]))
            return {"job_id": j["job_id"], "modelo": j["modelo"],
                    "config": j["config"], "plazo_s": plazo}

    # ------------------------------------------------------- resultados
    def reportar(self, job_id, nodo_id, ok, metricas=None, error="", tiempo_s=0.0):
        """-> 'aceptado' | 'descartado' | 'reintento' | 'fallido'."""
        ahora = self.reloj()
        with self.lock, self.db:
            j = self.db.execute("SELECT * FROM jobs WHERE job_id=?",
                                (job_id,)).fetchone()
            if j is None or j["estado"] == "terminado":
                return "descartado"          # duplicado: un solo resultado

            if ok:
                self.db.execute(
                    "UPDATE jobs SET estado='terminado', nodo=?, fin=?, deadline=NULL, "
                    "resultado=?, error=NULL, tiempo_s=? WHERE job_id=?",
                    (nodo_id, ahora, json.dumps(metricas), tiempo_s, job_id))
                tabla = TABLAS[j["modelo"]]
                cols = METRICAS[j["modelo"]]
                self.db.execute(
                    f"INSERT OR IGNORE INTO {tabla}(job_id,modelo,config,nodo,tiempo_s,"
                    f"{','.join(cols)}) VALUES(?,?,?,?,?,{','.join('?' * len(cols))})",
                    (job_id, j["modelo"], j["config"], nodo_id, tiempo_s,
                     *[metricas.get(c) for c in cols]))
                self.db.execute("UPDATE nodos SET fallos=0 WHERE nodo_id=?", (nodo_id,))
                return "aceptado"

            # fallo reportado: solo cuenta si viene del nodo que lo tiene asignado
            if j["estado"] != "corriendo" or j["nodo"] != nodo_id:
                return "descartado"
            self._fallo_nodo(nodo_id, ahora)
            intentos = j["intentos"] + 1
            if intentos >= self.max_intentos:
                self.db.execute("UPDATE jobs SET estado='fallido', intentos=?, error=?, "
                                "deadline=NULL WHERE job_id=?", (intentos, error, job_id))
                return "fallido"
            espera = espera_backoff(intentos, base=2.0, tope=60.0)   # retry + backoff
            self.db.execute(
                "UPDATE jobs SET estado='pendiente', nodo=NULL, deadline=NULL, "
                "intentos=?, no_antes=?, error=? WHERE job_id=?",
                (intentos, ahora + espera, error, job_id))
            return "reintento"

    # ---------------------------------------------------------- monitor
    def _reasignar(self, j, motivo, ahora):
        r = j["reasignaciones"] + 1
        if r >= self.max_reasignaciones:
            self.db.execute("UPDATE jobs SET estado='fallido', reasignaciones=?, "
                            "error=?, deadline=NULL WHERE job_id=?",
                            (r, f"demasiadas reasignaciones ({motivo})", j["job_id"]))
        else:
            self.db.execute("UPDATE jobs SET estado='pendiente', nodo=NULL, "
                            "deadline=NULL, reasignaciones=?, no_antes=? WHERE job_id=?",
                            (r, ahora, j["job_id"]))

    def revisar(self):
        """Heartbeat y timeout. Lo llama un hilo cada pocos segundos."""
        ahora = self.reloj()
        eventos = []
        with self.lock, self.db:
            limite = ahora - self.hb_intervalo * self.hb_tolerancia
            for n in self.db.execute("SELECT nodo_id FROM nodos WHERE estado='vivo' "
                                     "AND ultimo<?", (limite,)).fetchall():
                self.db.execute("UPDATE nodos SET estado='caido' WHERE nodo_id=?",
                                (n["nodo_id"],))
                eventos.append(f"nodo {n['nodo_id']} CAIDO (sin heartbeat)")

            for j in self.db.execute(
                    "SELECT j.* FROM jobs j JOIN nodos n ON n.nodo_id=j.nodo "
                    "WHERE j.estado='corriendo' AND n.estado='caido'").fetchall():
                self._reasignar(j, "nodo caido", ahora)
                eventos.append(f"job {j['job_id']} reasignado (nodo {j['nodo']} caido)")

            for j in self.db.execute("SELECT * FROM jobs WHERE estado='corriendo' "
                                     "AND deadline<?", (ahora,)).fetchall():
                self._fallo_nodo(j["nodo"], ahora)
                self._reasignar(j, "timeout", ahora)
                eventos.append(f"job {j['job_id']} reasignado (timeout en {j['nodo']})")
        return eventos

    # ---------------------------------------------------------- consulta
    def estado(self, job_ids=None):
        with self.lock:
            if job_ids:
                marcas = ",".join("?" * len(job_ids))
                filas = self.db.execute(
                    f"SELECT * FROM jobs WHERE job_id IN ({marcas}) ORDER BY rowid",
                    tuple(job_ids)).fetchall()
            else:
                filas = self.db.execute("SELECT * FROM jobs ORDER BY rowid").fetchall()
            return [dict(f) for f in filas]

    def nodos(self):
        ahora = self.reloj()
        with self.lock:
            return [{"nodo_id": n["nodo_id"], "estado": n["estado"],
                     "listo": bool(n["listo"]), "fallos": n["fallos"],
                     "segundos_sin_latido": ahora - (n["ultimo"] or ahora),
                     "circuito_abierto": ahora < n["abierto_hasta"]}
                    for n in self.db.execute("SELECT * FROM nodos").fetchall()]
