"""
qat.py — Quantization-Aware Training (ajuste fino corto) para que int8 pierda menos.

Parte de un modelo ya entrenado (salidas/<nombre>.pth) y:
  1. pliega el BatchNorm en las convs (como hace esp-ppq) y, opcional, aplica CLE;
  2. simula en el entrenamiento la cuantizacion int8 de ESP-DL: escalas potencia de 2,
     una por tensor, para pesos y activaciones ("fake quantization"); el redondeo usa
     el estimador straight-through para que el gradiente pase;
  3. reentrena pocas epocas con lr bajo y KD desde el baseline, eligiendo la mejor
     epoca por accuracy en val CON cuantizacion simulada;
  4. exporta el modelo float resultante (salidas/<nombre>_qat.onnx). evaluar.py lo
     cuantiza con su configuracion fija: los pesos ya "aprendieron" a tolerar el redondeo.

La simulacion es una aproximacion de esp-ppq (no su codigo): la medicion que vale es
siempre val_int8.py / evaluar.py.

    uv run python qat.py salidas/plata_b.pth --cle --epocas 30
    uv run python val_int8.py salidas/plata_b_cle.onnx salidas/plata_b_qat.onnx
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from datos import augment, batches, cargar_splits, normalizar
from ecualizar import ecualizar, plegar_bn
from modelos import InvRes, construir, exportar_onnx

MODO = {"calib": False}   # en calibracion el observador toma el maximo, no un promedio


def escala_pot2(maxabs):
    return 2.0 ** torch.ceil(torch.log2(maxabs.clamp_min(1e-8) / 127.0))


def fake_q(x, s):
    xc = torch.clamp(x, -128 * s, 127 * s)
    return xc + (torch.round(xc / s) * s - xc).detach()     # straight-through


class Observador:
    """Rango (max |x|) de un tensor de activacion, para su escala int8."""

    def __init__(self):
        self.m = None

    def __call__(self, x, entrenando):
        cur = x.detach().abs().amax()
        if MODO["calib"]:
            self.m = cur if self.m is None else torch.maximum(self.m, cur)
        elif entrenando:
            self.m = 0.99 * self.m + 0.01 * cur
        return fake_q(x, escala_pot2(self.m))


def conv_forward_q(conv):
    def f(x):
        w = fake_q(conv.weight, escala_pot2(conv.weight.detach().abs().amax()))
        return F.conv2d(x, w, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
    return f


def linear_forward_q(lin):
    def f(x):
        w = fake_q(lin.weight, escala_pot2(lin.weight.detach().abs().amax()))
        return F.linear(x, w, lin.bias)
    return f


def instrumentar(modelo):
    """Agrega cuantizacion simulada a pesos y activaciones. Devuelve una funcion que
    la saca (para exportar el modelo float limpio)."""
    hooks, parcheados = [], []
    for m in modelo.modules():
        if isinstance(m, nn.Conv2d):
            m.forward = conv_forward_q(m); parcheados.append(m)
        elif isinstance(m, nn.Linear):
            m.forward = linear_forward_q(m); parcheados.append(m)

    def hook_salida(obs):
        return lambda mod, inp, out: obs(out, mod.training)

    # salida de cada Conv(+ReLU), de cada suma residual y del pooling
    for m in modelo.modules():
        es_conv_bn = isinstance(m, nn.Sequential) and len(m) > 0 and isinstance(m[0], nn.Conv2d)
        es_suma = isinstance(m, InvRes) and m.res
        if es_conv_bn or es_suma or m is modelo.pool:
            hooks.append(m.register_forward_hook(hook_salida(Observador())))
    obs_in = Observador()
    hooks.append(modelo.features.register_forward_pre_hook(
        lambda mod, inp: (obs_in(inp[0], mod.training),)))

    def quitar():
        for h in hooks:
            h.remove()
        for m in parcheados:
            del m.forward          # vuelve al forward normal de la clase
    return quitar


@torch.no_grad()
def acc(modelo, x, y, bs=1000):
    modelo.eval(); ok = 0
    for xb, yb in batches(x, y, bs, shuffle=False):
        ok += (modelo(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pth", type=Path)
    ap.add_argument("--cle", action="store_true", help="aplicar CLE antes del QAT")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--teacher", type=Path, default=Path("baseline_resnet56.pth"))
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.pth, map_location="cpu")
    if ck.get("relu6"):
        raise SystemExit("modelo con ReLU6: usar uno entrenado con ReLU")
    modelo = construir(ck["cfg"]); modelo.load_state_dict(ck["state_dict"]); modelo.eval()
    plegar_bn(modelo)
    if a.cle:
        ecualizar(modelo)
    modelo = modelo.to(dev)

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)
    acc_float = acc(modelo, xva, yva)

    tk = torch.load(a.teacher, map_location=dev)
    teacher = construir(tk["cfg"]).to(dev); teacher.load_state_dict(tk["state_dict"]); teacher.eval()

    quitar = instrumentar(modelo)
    MODO["calib"] = True                      # calibrar rangos de activacion
    with torch.no_grad():
        modelo.eval()
        for i, (xb, _) in enumerate(batches(xtr, ytr, 256, shuffle=True)):
            modelo(xb)
            if i == 19:
                break
    MODO["calib"] = False
    acc_q0 = acc(modelo, xva, yva)
    print(f"val float {acc_float:.4f} | val con int8 simulado ANTES del QAT {acc_q0:.4f}")

    opt = torch.optim.SGD(modelo.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=5e-5)
    pasos = a.epocas * ((len(xtr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, pasos)
    mejor, mejor_sd, hist, t0 = acc_q0, copy.deepcopy(modelo.state_dict()), [], time.time()
    for ep in range(1, a.epocas + 1):
        modelo.train()
        for xb, yb in batches(xtr, ytr, a.bs, shuffle=True):
            xb = augment(xb)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                t = teacher(xb).float()
            s = modelo(xb)
            kd = F.kl_div(F.log_softmax(s / a.T, 1), F.softmax(t / a.T, 1),
                          reduction="batchmean") * a.T ** 2
            loss = a.alpha * kd + (1 - a.alpha) * F.cross_entropy(s, yb)
            if not torch.isfinite(loss):
                raise SystemExit("[ERROR] la perdida dio NaN/inf: probar con --lr mas bajo")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)   # sin BN el modelo es mas fragil
            opt.step(); sched.step()
        aq = acc(modelo, xva, yva)
        hist.append({"epoca": ep, "val_q": aq})
        if aq > mejor:
            mejor, mejor_sd = aq, copy.deepcopy(modelo.state_dict())
        print(f"[qat] ep {ep:3d}  val (int8 simulado) {aq:.4f}  mejor {mejor:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    modelo.load_state_dict(mejor_sd)
    quitar()
    nombre = a.pth.stem + "_qat"
    salida = a.pth.with_name(nombre + ".onnx")
    exportar_onnx(modelo, salida)
    torch.save(modelo.cpu(), a.pth.with_name(nombre + ".modelo.pt"))   # modelo plegado completo
    a.pth.with_name(nombre + ".log.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(a).items()}, "val_float_inicial": acc_float,
         "val_q_inicial": acc_q0, "val_q_mejor": mejor, "historia": hist}, indent=2))
    print(f"exportado {salida} | val int8 simulado: {acc_q0:.4f} -> {mejor:.4f}")
    print(f"siguiente: uv run python val_int8.py {a.pth.with_suffix('.onnx')} {salida}")


if __name__ == "__main__":
    main()
