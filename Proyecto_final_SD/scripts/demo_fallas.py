"""Demostracion en vivo de tolerancia a fallos e idempotencia.

  1. envia una CNN DOS veces -> mismo job_id, el 2o dice "ya existia"
  2. envia un modelo invalido -> INVALID_ARGUMENT
  3. espera a que la CNN vaya a media ejecucion y DETIENE el nodo que la corre
  4. muestra la deteccion (heartbeat), la reasignacion y que el otro nodo sigue
     desde el checkpoint; al final hay un solo resultado

  python3 scripts/demo_fallas.py --modo docker     # docker kill del contenedor del nodo
  python3 scripts/demo_fallas.py --modo manual     # ustedes detienen el nodo (p.ej. en otra laptop)
  python3 scripts/demo_fallas.py --modo local      # con scripts/local.sh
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["docker", "manual", "local"], default="docker")
    ap.add_argument("--coordinador", default="localhost:50051")
    ap.add_argument("--config", default='{"epocas": 10, "filtros": 16, "tam_img": 64, "tasa": 0.001}')
    ap.add_argument("--seed", type=int, default=int(time.time()) % 10000,
                    help="cambia en cada corrida para que la demo no reutilice un resultado viejo")
    ap.add_argument("--matar_en_epoca", type=int, default=3)
    a = ap.parse_args()
    s = pb_grpc.CoordinadorStub(grpc.insecure_channel(a.coordinador))
    cfg = dict(json.loads(a.config), seed=a.seed)
    req = pb.Peticion(modelo="cnn", config_json=json.dumps(cfg))

    print("1) Envio repetido (idempotencia)")
    e1 = s.EnviarPeticion(req, timeout=10).envios[0]
    e2 = s.EnviarPeticion(req, timeout=10).envios[0]
    print(f"   envio 1: job_id={e1.job_id} nuevo={e1.nuevo}")
    print(f"   envio 2: job_id={e2.job_id} nuevo={e2.nuevo}  -> mismo job_id, no se encola dos veces")
    jid = e1.job_id

    print("2) Modelo no soportado")
    try:
        s.EnviarPeticion(pb.Peticion(modelo="svm"), timeout=5)
    except grpc.RpcError as e:
        print(f"   svm -> {e.code().name}: {e.details()}")

    print(f"3) Esperando a que la CNN llegue a la epoca {a.matar_en_epoca}...")
    while True:
        t = s.ConsultarEstado(pb.ConsultaEstado(job_ids=[jid]), timeout=5).trabajos[0]
        if t.estado == "terminado":
            print("   termino antes de inyectar la falla; usen mas epocas (--config)")
            return
        if t.estado == "corriendo" and t.epoca >= a.matar_en_epoca:
            break
        time.sleep(0.5)
    victima = t.nodo
    print(f"   corre en {victima}, epoca {t.epoca}/{t.epocas}")
    manual = a.modo == "manual"
    if a.modo == "docker":
        # en Docker el NODO_ID es "<prefijo>-<6 primeros caracteres del id del contenedor>"
        prefijo_id = victima.split("-")[-1]
        print(f"   DETENIENDO {victima}:  $ docker kill {prefijo_id}")
        r = subprocess.run(["docker", "kill", prefijo_id], check=False,
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("   (ese contenedor no esta en esta laptop)")
            manual = True
    elif a.modo == "local":
        subprocess.run(["bash", "scripts/local.sh", "matar-nodo", victima.split("-")[-1]], check=False)
    if manual:
        print(f"\n   >>> DETENGAN AHORA el nodo {victima}. En la laptop donde corre:")
        print("         docker compose -f docker-compose.remoto.yml kill nodo")
        print("       o desconecten esa laptop del WiFi.\n")
    t0 = time.time()

    print("4) Deteccion y reasignacion")
    visto = None
    while True:
        t = s.ConsultarEstado(pb.ConsultaEstado(job_ids=[jid]), timeout=5).trabajos[0]
        k = (t.estado, t.nodo, t.reasignaciones, t.epoca)
        if k[:3] != (visto or (None,) * 4)[:3]:
            print(f"   +{time.time() - t0:5.1f}s estado={t.estado:<10} nodo={(t.nodo or '-')[:14]:<14} "
                  f"reasignaciones={t.reasignaciones} epoca={t.epoca}/{t.epocas}")
            visto = k
        if t.estado in ("terminado", "fallido"):
            break
        time.sleep(0.5)

    m = json.loads(t.resultado_json or "{}")
    print(f"5) Resultado: {t.estado} en {t.nodo[:14]}, reanudado desde la epoca "
          f"{m.get('reanudado_desde_epoca')} (checkpoint), val_accuracy={m.get('val_accuracy')}, "
          f"accuracy(test)={m.get('accuracy')}")
    e3 = s.EnviarPeticion(req, timeout=10).envios[0]
    print(f"   re-envio tras terminar: nuevo={e3.nuevo} estado={e3.estado} (devuelve el existente)")


if __name__ == "__main__":
    main()
