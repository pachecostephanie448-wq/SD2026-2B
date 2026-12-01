"""Retry con backoff exponencial y jitter."""
import random
import time


def espera_backoff(intento, base=0.5, tope=30.0):
    """Espera creciente (base * 2^intento, con tope) con jitter."""
    t = min(tope, base * (2 ** intento))
    return t / 2 + random.uniform(0, t / 2)


def con_reintentos(fn, intentos=5, base=0.5, tope=8.0):
    """Ejecuta fn(); reintenta solo errores gRPC pasajeros."""
    import grpc

    pasajeros = {grpc.StatusCode.UNAVAILABLE,
                 grpc.StatusCode.DEADLINE_EXCEEDED}

    for n in range(intentos):
        try:
            return fn()
        except grpc.RpcError as e:
            if e.code() not in pasajeros or n == intentos - 1:
                raise
            time.sleep(espera_backoff(n, base, tope))
