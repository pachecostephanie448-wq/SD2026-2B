"""Pipeline 3: CNN (PyTorch, solo CPU) sobre recortes de imagen.

Clasifica el recorte en vehiculo / peaton / otros. Las etiquetas salen de la
categoria real de objetos.csv (no aleatorias). Guarda checkpoint cada epoca.
"""
import os

import numpy as np

from pipelines.comun import (CLASES, ESCENAS, cargar_imagenes,
                             escribir_atomico, fijar_semilla)


def ejecutar(config, dir_salida, avance=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    os.makedirs(dir_salida, exist_ok=True)
    seed = int(config.get("seed", 42))
    fijar_semilla(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.getenv("TORCH_THREADS", "1")))

    filtros = int(config.get("filtros", 8))
    tasa = float(config.get("tasa", 0.001))
    epocas = int(config.get("epocas", 15))
    tam = int(config.get("tam_img", 32))
    lote = int(config.get("lote", 32))

    X, y, escena = cargar_imagenes()
    # Memoria: las imagenes se quedan en uint8 y se convierten a float POR LOTE.
    # Convertir todo de golpe (N x 3 x 64 x 64 float32) llegaba a ~3 GB con nuScenes y
    # Docker mataba al nodo por pasar su limite de memoria. Los valores son identicos.
    Xu8 = torch.from_numpy(np.ascontiguousarray(X)).permute(0, 3, 1, 2)
    Xf = None
    if tam != Xu8.shape[-1]:                           # reescalar por bloques (mismo resultado)
        Xf = torch.cat([F.interpolate(Xu8[i:i + 512].float() / 255.0, size=(tam, tam), mode="area")
                        for i in range(0, len(Xu8), 512)])

    def lote_x(ids):
        return Xf[ids] if Xf is not None else Xu8[ids].float() / 255.0

    yt = torch.from_numpy(y).long()

    idx = {k: torch.from_numpy(np.where(np.isin(escena, list(v)))[0]).long()
           for k, v in ESCENAS.items()}
    if len(idx["train"]) == 0:
        raise ValueError("No hay imagenes de entrenamiento (escenas 1-6)")

    modelo = nn.Sequential(
        nn.Conv2d(3, filtros, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(filtros, 2 * filtros, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        nn.Linear(2 * filtros * 16, 32), nn.ReLU(),
        nn.Linear(32, len(CLASES)),
    )
    opt = torch.optim.Adam(modelo.parameters(), lr=tasa)
    gen = torch.Generator().manual_seed(seed)

    ruta_ckpt = os.path.join(dir_salida, "checkpoint.pt")
    epoca0, perdida = 0, None
    if os.path.exists(ruta_ckpt):                      # reanudar
        est = torch.load(ruta_ckpt)
        modelo.load_state_dict(est["modelo"])
        opt.load_state_dict(est["opt"])
        gen.set_state(est["gen"])
        epoca0 = est["epoca"]

    tr = idx["train"]
    for e in range(epoca0, epocas):
        modelo.train()
        perm = tr[torch.randperm(len(tr), generator=gen)]
        total = 0.0
        for i in range(0, len(perm), lote):
            b = perm[i:i + lote]
            opt.zero_grad()
            loss = F.cross_entropy(modelo(lote_x(b)), yt[b])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        perdida = total / len(tr)
        if avance:
            avance(e + 1, epocas, perdida)
        est = {"modelo": modelo.state_dict(), "opt": opt.state_dict(),
               "gen": gen.get_state(), "epoca": e + 1}
        escribir_atomico(ruta_ckpt, lambda tmp: torch.save(est, tmp))

    modelo.eval()
    res = {"tam_img": tam, "filtros": filtros, "perdida_final": perdida,
           "reanudado_desde_epoca": epoca0}
    with torch.no_grad():
        for nombre in ("val", "test"):
            ids = idx[nombre]
            pref = "" if nombre == "test" else "val_"
            if len(ids) == 0:
                res[pref + "accuracy"] = None
                continue
            # evaluacion por lotes: pasar ~2700 imagenes de golpe tambien gastaba >1 GB
            pred = torch.cat([modelo(lote_x(ids[i:i + 256])).argmax(1)
                              for i in range(0, len(ids), 256)]).numpy()
            real = y[ids.numpy()]
            res[pref + "accuracy"] = float((pred == real).mean())
            if nombre == "test":
                m = np.zeros((len(CLASES), len(CLASES)), dtype=int)
                for r, p in zip(real, pred):
                    m[r, p] += 1
                res["matriz_confusion"] = m.tolist()
                res["clases"] = CLASES
            res["n_" + nombre] = int(len(ids))

    escribir_atomico(os.path.join(dir_salida, "modelo.pt"),
                     lambda tmp: torch.save(modelo.state_dict(), tmp))
    if os.path.exists(ruta_ckpt):
        os.remove(ruta_ckpt)
    return res
