"""Pruebas de la logica del coordinador (cola.py), sin red ni Docker.

  python3 -m pytest -q tests/
"""
import os
import sys
import tempfile

# datos minimos para que version_datos() funcione (el job_id incluye la version de datos)
_DATOS = tempfile.mkdtemp()
open(os.path.join(_DATOS, "objetos.csv"), "w").write("object_id\n1\n")
open(os.path.join(_DATOS, "recortes.npy"), "wb").write(b"x")
os.environ["DATOS_DIR"] = _DATOS
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from cola import Cola  # noqa: E402


class Reloj:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def entorno():
    reloj = Reloj()
    cola = Cola(os.path.join(tempfile.mkdtemp(), "r.db"), reloj=reloj,
                timeouts={"lineal": 60, "mlp": 300, "cnn": 900})
    return cola, reloj


def test_modelo_invalido(entorno):
    cola, _ = entorno
    with pytest.raises(ValueError):
        cola.enviar("svm", {})


def test_envio_repetido_mismo_job_id(entorno):
    cola, _ = entorno
    j1, nuevo1, _ = cola.enviar("mlp", {"capas": [64], "tasa": 0.01})
    j2, nuevo2, _ = cola.enviar("mlp", {"tasa": 0.01, "capas": [64]})   # otro orden de claves
    assert j1 == j2 and nuevo1 and not nuevo2
    assert len(cola.estado()) == 1


def test_resultado_unico(entorno):
    cola, _ = entorno
    cola.heartbeat("n1", True)
    cola.heartbeat("n2", True)
    jid, _, _ = cola.enviar("lineal", {"alpha": 1})
    assert cola.pedir("n1", ["lineal"])["job_id"] == jid
    assert cola.reportar(jid, "n1", True, {"rmse": 1.0, "r2": 0.5}) == "aceptado"
    assert cola.reportar(jid, "n2", True, {"rmse": 9.0, "r2": 0.1}) == "descartado"
    filas = cola.db.execute("SELECT rmse FROM resultados_RL WHERE job_id=?", (jid,)).fetchall()
    assert len(filas) == 1 and filas[0]["rmse"] == 1.0


def test_nodo_caido_reasigna(entorno):
    cola, reloj = entorno
    cola.heartbeat("n1", True)
    cola.heartbeat("n2", True)
    jid, _, _ = cola.enviar("cnn", {"epocas": 5})
    cola.pedir("n1", ["cnn"])
    assert cola.es_asignado(jid, "n1")
    reloj.t += 7                       # n1 deja de latir (3 latidos de 2 s)
    cola.heartbeat("n2", True)
    eventos = cola.revisar()
    assert any("CAIDO" in e for e in eventos)
    j = cola.estado([jid])[0]
    assert j["estado"] == "pendiente" and j["reasignaciones"] == 1
    assert cola.pedir("n2", ["cnn"])["job_id"] == jid
    assert not cola.es_asignado(jid, "n1") and cola.es_asignado(jid, "n2")   # n1 debe cancelar


def test_timeout_y_circuit_breaker(entorno):
    cola, reloj = entorno
    cola.heartbeat("lento", True)
    for s in range(3):
        cola.enviar("lineal", {"alpha": 1, "seed": s})
    for _ in range(3):
        assert cola.pedir("lento", ["lineal"]) is not None
        reloj.t += 61                  # vence el plazo de 60 s
        cola.heartbeat("lento", True)
        cola.revisar()
    assert cola.nodos()[0]["circuito_abierto"]
    assert cola.pedir("lento", ["lineal"]) is None        # no recibe trabajo 30 s
    reloj.t += 31
    cola.heartbeat("lento", True)
    assert cola.pedir("lento", ["lineal"]) is not None


def test_nodo_no_listo_no_recibe(entorno):
    cola, _ = entorno
    cola.heartbeat("n1", False)
    cola.enviar("lineal", {})
    assert cola.pedir("n1", ["lineal"]) is None


def test_prioridad_cnn_primero(entorno):
    cola, _ = entorno
    cola.heartbeat("n1", True)
    cola.enviar("lineal", {})
    cola.enviar("mlp", {})
    cola.enviar("cnn", {})
    assert cola.pedir("n1", ["lineal", "mlp", "cnn"])["modelo"] == "cnn"
    assert cola.pedir("n1", ["lineal", "mlp"])["modelo"] == "mlp"


def test_recuperacion_tras_reinicio(entorno):
    cola, reloj = entorno
    cola.heartbeat("n1", True)
    jid, _, _ = cola.enviar("mlp", {})
    cola.pedir("n1", ["mlp"])
    nueva = Cola(cola.db.execute("PRAGMA database_list").fetchone()["file"], reloj=reloj)
    assert nueva.estado([jid])[0]["estado"] == "pendiente"   # vuelve a la cola


def test_fallo_reintenta_con_backoff(entorno):
    cola, reloj = entorno
    cola.heartbeat("n1", True)
    jid, _, _ = cola.enviar("lineal", {})
    cola.pedir("n1", ["lineal"])
    assert cola.reportar(jid, "n1", False, error="boom") == "reintento"
    assert cola.pedir("n1", ["lineal"]) is None             # todavia en espera (backoff)
    reloj.t += 120
    assert cola.pedir("n1", ["lineal"])["job_id"] == jid
