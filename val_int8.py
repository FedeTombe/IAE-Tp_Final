"""Accuracy float vs int8 sobre VALIDACION, con el mismo cuantizador y la misma
configuracion que evaluar.py, pero sin tocar el test.

Sirve para decidir (regla 1: el test no se usa para elegir modelos):
  - cual de dos modelos o hiperparametros es mejor despues de cuantizar;
  - cuanto cuesta la cuantizacion: si int8 cae mas de 1-2 puntos respecto de float,
    probar QAT o ReLU6.

Calibra con las primeras 512 imagenes de val (como evaluar.py) y mide sobre las
otras 4 488, para no medir sobre las mismas imagenes con las que se calibro.

    uv run python val_int8.py salidas/plata.onnx salidas/oro.onnx
"""
import argparse
import tempfile
from pathlib import Path

import onnx

import evaluar as ev
from datos import cargar_splits, normalizar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", nargs="+", type=Path)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    d = cargar_splits()
    xv, yv = normalizar(d["val"][0]), d["val"][1]
    calib = [xv[i:i + 32] for i in range(0, ev.N_CALIB, 32)]
    xm, ym = xv[ev.N_CALIB:], yv[ev.N_CALIB:]

    print(f"\n{'modelo':28s} {'float':>8s} {'int8':>8s} {'caida':>8s}")
    for ruta in a.onnx:
        modelo = ev.simplificar(onnx.load(str(ruta)))
        with tempfile.TemporaryDirectory() as tmp:
            simpl = Path(tmp) / "simpl.onnx"
            onnx.save(modelo, str(simpl))
            with ev.silencio():
                graph = ev.cuantizar(simpl, Path(tmp) / "m.espdl", calib, a.device)
                acc_q = ev.accuracy_ppq(graph, xm, ym, a.device)
                acc_f = ev.accuracy_float(simpl, xm, ym)
        caida = 100 * (acc_f - acc_q)
        aviso = "  <- probar QAT / ReLU6" if caida > 2 else ""
        print(f"{ruta.name:28s} {100*acc_f:7.2f}% {100*acc_q:7.2f}% {caida:7.2f}{aviso}")


if __name__ == "__main__":
    main()
