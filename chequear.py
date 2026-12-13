"""Chequeo ANTES de entrenar: exporta cada arquitectura sin entrenar y mide con el
evaluar.py oficial MACs, pico, ops permitidos y el tamano REAL del .espdl (el tamano
no depende de los pesos entrenados, asi que se puede medir ya). La accuracy que
imprime es basura (modelo al azar): ignorarla.

    uv run python chequear.py                # todas las de configs_tp.py
    uv run python chequear.py oro plata      # algunas
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

from configs_tp import CONFIGS_TP
from modelos import construir, exportar_onnx

AQUI = Path(__file__).resolve().parent
TMP = AQUI / "salidas" / "chequeo"
NIVELES = json.loads((AQUI / "reglas.json").read_text())["niveles"]


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    nombres = sys.argv[1:] or list(CONFIGS_TP)
    filas = []
    for n in nombres:
        torch.manual_seed(0)
        ruta = TMP / f"{n}.onnx"
        exportar_onnx(construir(CONFIGS_TP[n]), ruta)
        js = TMP / f"{n}.json"
        subprocess.run([sys.executable, str(AQUI / "evaluar.py"), str(ruta), "--n-test", "50",
                        "--sin-float", "--json", str(js)], check=False,
                       stdout=subprocess.DEVNULL)
        r = json.loads(js.read_text())
        if "errores" in r:
            print(f"{n}: ERRORES {r['errores']}"); continue
        entra = [v["nombre"] for v in NIVELES if r["pesos_bytes"] <= v["pesos_max"]
                 and r["pico_activaciones_bytes"] <= v["activ_max"] and r["macs"] <= v["macs_max"]]
        filas.append((n, r, entra))
    print(f"\n{'modelo':9s} {'MACs':>9s} {'pico':>9s} {'.espdl':>10s} {'score':>7s}  entra (sin contar accuracy)")
    for n, r, entra in filas:
        print(f"{n:9s} {r['macs']/1e6:7.2f} M {r['pico_activaciones_bytes']/1024:6.1f} KB "
              f"{r['pesos_bytes']/1024:7.1f} KB {r['score']:7.4f}  {', '.join(entra) or '-'}")


if __name__ == "__main__":
    main()
