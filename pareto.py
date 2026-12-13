"""Grafico accuracy int8 (test) vs score: la frontera de Pareto del grupo.

Lee resultados.csv (generado por evaluar_todos.py). Resalta los modelos entregados,
deja en gris los experimentos y omite los que colapsan en int8 (se listan por pantalla).

    uv run --with matplotlib python pareto.py        -> pareto.png
"""
import csv
import json
import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"   # Colab define un backend que no existe fuera del notebook
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = Path(__file__).resolve().parent
ENTREGADOS = {"oro": "oro.onnx", "plata_b_cle": "plata.onnx (compite)", "bronce": "bronce.onnx"}
OMITIR = {"plata_b_qat"}            # identico a plata_b_cle (el QAT diverge y exporta la ep. 0)
ETIQUETAS = {"oro_sinkd": "oro sin KD", "plata": "plata", "plata_cle": "plata + CLE",
             "plata_b": "plata_b", "plata_b_s1": "plata_b (semilla 1)",
             "plata_b_s1_cle": "plata_b (sem. 1) + CLE", "plata_b_r6": "plata_b + ReLU6"}


def leer(ruta):
    filas = {}
    for f in csv.DictReader(open(ruta)):
        if f.get("score") and f.get("acc_int8"):
            filas[f["etiqueta"]] = (float(f["score"]), 100 * float(f["acc_int8"]))
    return filas


def dibujar(puntos, salida):
    """puntos: {nombre: (score, acc_int8 %)}"""
    fuera = [n for n, (_, a) in puntos.items() if a < 20]
    if fuera:
        print("no grafico (colapsan en int8):", ", ".join(fuera))
    puntos = {n: p for n, p in puntos.items() if p[1] >= 20 and n not in OMITIR}
    puntos["baseline"] = (1.0, 71.83)

    orden = sorted(puntos.values(), key=lambda p: (p[0], -p[1]))
    frontera, mejor = [], -1.0
    for s, a in orden:
        if a > mejor:
            frontera.append((s, a)); mejor = a

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    niveles = json.loads((AQUI / "reglas.json").read_text())["niveles"]
    colores = {"Bronce": "#a0522d", "Plata": "#708090", "Oro": "#b8860b"}
    for niv in niveles:
        y = 100 * niv["acc_min"]
        ax.axhline(y, ls="--", lw=0.8, color=colores[niv["nombre"]], alpha=0.8, zorder=1)
    ax.text(1.02, 63.0, "Bronce ≥ 63 %", transform=ax.get_yaxis_transform(), va="bottom",
            fontsize=8, color=colores["Bronce"])
    ax.text(1.02, 62.0, "Plata ≥ 62 %", transform=ax.get_yaxis_transform(), va="top",
            fontsize=8, color=colores["Plata"])
    ax.text(1.02, 52.0, "Oro ≥ 52 %", transform=ax.get_yaxis_transform(), va="center",
            fontsize=8, color=colores["Oro"])

    ax.step([p[0] for p in frontera] + [1.3], [p[1] for p in frontera] + [frontera[-1][1]],
            where="post", color="#dd8452", lw=1.6, zorder=2, label="frontera de Pareto")

    exp = {n: p for n, p in puntos.items() if n not in ENTREGADOS and n != "baseline"}
    ax.scatter([p[0] for p in exp.values()], [p[1] for p in exp.values()], s=28,
               color="#9aa5b1", zorder=3, label="experimentos")
    ent = {n: p for n, p in puntos.items() if n in ENTREGADOS}
    ax.scatter([p[0] for p in ent.values()], [p[1] for p in ent.values()], s=70,
               color="#2f6fb0", edgecolor="white", linewidth=1.2, zorder=4, label="entregados")
    ax.scatter([1.0], [71.83], s=50, marker="s", color="#444", zorder=4, label="baseline ResNet-56")

    # etiquetas a mano para que no se pisen
    desplaz = {"oro": (8, 4), "oro_sinkd": (8, -10), "plata": (-6, -13), "plata_cle": (-6, 7),
               "plata_b": (8, -2), "plata_b_s1": (8, -3), "plata_b_cle": (-8, 10),
               "plata_b_s1_cle": (8, -1), "plata_b_r6": (8, -11), "bronce": (8, 3),
               "baseline": (-10, -15)}
    alinear = {"plata": "right", "plata_cle": "right", "plata_b_cle": "right", "baseline": "right"}
    for n, (s, a) in puntos.items():
        txt = ENTREGADOS.get(n) or ETIQUETAS.get(n, n)
        if n == "baseline":
            txt = "baseline ResNet-56"
        ax.annotate(txt, (s, a), xytext=desplaz.get(n, (6, 3)), textcoords="offset points",
                    fontsize=7.5, ha=alinear.get(n, "left"),
                    fontweight="bold" if n in ENTREGADOS else "normal",
                    color="#1f3f66" if n in ENTREGADOS else "#555")

    ax.set_xscale("log")
    ax.set_xlim(0.026, 1.3)
    ax.set_ylim(48, 74)
    ax.set_xlabel("score = ½·pesos/pesos_base + ½·MACs/MACs_base   (escala log, menor es mejor)")
    ax.set_ylabel("accuracy int8 simulada en test (%)")
    ax.set_title("Accuracy vs. compresión de los modelos del grupo", fontsize=11)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(salida, dpi=160)
    print("guardado", salida)


if __name__ == "__main__":
    dibujar(leer(AQUI / "resultados.csv"), AQUI / "pareto.png")
