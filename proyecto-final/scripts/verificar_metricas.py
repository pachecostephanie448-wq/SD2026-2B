"""Compara las metricas del sistema distribuido contra la ejecucion de referencia
(baseline.py), trabajo por trabajo (mismo job_id), dentro de una tolerancia.

  python3 scripts/verificar_metricas.py resultados/baseline.json resultados/sistema_N2_r1.json

El segundo archivo lo produce `client.py exportar` o `scripts/medir.py`.
Tolerancia relativa: 1e-6 lineal, 1e-3 MLP y CNN (con distinto numero de hilos de
PyTorch pueden aparecer diferencias de redondeo minimas).
"""
import argparse
import json
import sys

CLAVES = {"lineal": ["val_rmse", "val_r2", "rmse", "r2"],
          "mlp": ["val_rmse", "val_r2", "rmse", "r2"],
          "cnn": ["val_accuracy", "accuracy"]}
TOL = {"lineal": 1e-6, "mlp": 1e-3, "cnn": 1e-3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("sistema")
    ap.add_argument("--md", help="escribe la tabla en Markdown en este archivo")
    a = ap.parse_args()
    base = json.load(open(a.baseline))["jobs"]
    sis = json.load(open(a.sistema))
    sis = sis.get("resultados", sis)
    resumen, fallos = {}, []
    for jid, b in base.items():
        m = b["modelo"]
        r = resumen.setdefault(m, {"n": 0, "ok": 0, "max": 0.0})
        r["n"] += 1
        if jid not in sis:
            fallos.append(f"{jid} ({m}): no esta en el sistema")
            continue
        bien = True
        for k in CLAVES[m]:
            vb, vs = b["metricas"].get(k), sis[jid]["metricas"].get(k)
            if vb is None or vs is None:
                continue
            dif = abs(vb - vs) / max(abs(vb), 1e-12)
            r["max"] = max(r["max"], dif)
            if dif > TOL[m]:
                bien = False
                fallos.append(f"{jid} ({m}) {k}: base={vb} sistema={vs} dif={dif:.2e}")
        r["ok"] += bien
    lineas = ["| Modelo | Trabajos | Coinciden | Max. diferencia relativa | Tolerancia |",
              "|---|---|---|---|---|"]
    for m in ("lineal", "mlp", "cnn"):
        if m in resumen:
            r = resumen[m]
            lineas.append(f"| {m} | {r['n']} | {r['ok']}/{r['n']} | {r['max']:.2e} | {TOL[m]:.0e} |")
    tabla = "\n".join(lineas)
    print(tabla)
    for f in fallos[:20]:
        print("  X", f)
    if a.md:
        open(a.md, "w").write(tabla + "\n")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
