"""Corre el evaluar.py oficial (evaluacion completa, CPU) sobre varios .onnx y
acumula los resultados en resultados.csv para el informe y el grafico de Pareto.

    uv run python evaluar_todos.py salidas/oro.onnx salidas/plata.onnx
    uv run python evaluar_todos.py salidas/*.onnx --etiquetas "oro KD" "plata KD"
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CAMPOS = ["modelo", "etiqueta", "parametros", "macs", "pico_activaciones_bytes", "pico_en",
          "pesos_bytes", "acc_float", "acc_int8", "niveles", "compite", "score"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", nargs="+", type=Path)
    ap.add_argument("--etiquetas", nargs="*", default=[])
    ap.add_argument("--csv", type=Path, default=AQUI / "resultados.csv")
    ap.add_argument("--rehacer", action="store_true",
                    help="reevaluar aunque ya exista un .eval.json mas nuevo que el .onnx")
    a = ap.parse_args()
    nuevo = not a.csv.exists()
    with open(a.csv, "a", newline="") as f:
        w = csv.DictWriter(f, CAMPOS, extrasaction="ignore")
        if nuevo:
            w.writeheader()
        for i, ruta in enumerate(a.onnx):
            js = ruta.with_suffix(".eval.json")
            if a.rehacer or not js.exists() or js.stat().st_mtime < ruta.stat().st_mtime:
                subprocess.run([sys.executable, str(AQUI / "evaluar.py"), str(ruta), "--json", str(js)],
                               check=False)
            r = json.loads(js.read_text())
            if "errores" in r:
                print(f"[ERROR] {ruta}: {r['errores']}"); continue
            r["etiqueta"] = a.etiquetas[i] if i < len(a.etiquetas) else ruta.stem
            r["niveles"] = " ".join(r.get("niveles", []))
            w.writerow(r); f.flush()


if __name__ == "__main__":
    main()
