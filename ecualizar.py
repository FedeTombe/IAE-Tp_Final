"""
ecualizar.py — Cross-Layer Equalization (CLE) para que la cuantizacion int8 pierda menos.

Problema: esp-ppq cuantiza los pesos de cada capa con UNA sola escala (por tensor).
Al plegar el BatchNorm dentro de una depthwise, cada canal queda con una magnitud muy
distinta: si un canal tiene pesos de +-8 y otro de +-0,05, la escala la fija el de +-8
y el chico queda con 1 o 2 niveles enteros -> se pierde casi toda su informacion.
Es el problema clasico de MobileNet en int8 (Nagel et al., 2019, "Data-Free Quantization
Through Weight Equalization and Bias Correction").

Solucion (sin reentrenar): ReLU(x/s) = ReLU(x)/s para s > 0. Entonces en un par
conv_a -> ReLU -> conv_b se puede dividir el canal i de la salida de conv_a por s_i y
multiplicar la entrada i de conv_b por s_i: la red calcula EXACTAMENTE lo mismo en float,
pero los rangos de pesos quedan parejos entre canales. Con s_i = sqrt(r_a,i / r_b,i)
los dos rangos quedan iguales.

Uso (CPU, segundos; no hace falta GPU):
    uv run python ecualizar.py salidas/plata.pth          # -> salidas/plata_cle.onnx
    uv run python val_int8.py salidas/plata.onnx salidas/plata_cle.onnx   # comparar
    uv run python evaluar.py salidas/plata_cle.onnx                       # oficial

Requiere un modelo con ReLU (no ReLU6: ReLU6 no cumple ReLU(x/s) = ReLU(x)/s).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

from datos import cargar_splits, normalizar
from modelos import DWS, InvRes, construir, exportar_onnx


@torch.no_grad()
def plegar_bn(modelo: nn.Module) -> nn.Module:
    """Pliega cada BN en la Conv que lo precede (Sequential(Conv, BN, ...)) y deja Identity."""
    for m in modelo.modules():
        if not isinstance(m, nn.Sequential):
            continue
        hijos = list(m.children())
        for i in range(len(hijos) - 1):
            conv, bn = hijos[i], hijos[i + 1]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                f = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                conv.weight.mul_(f.view(-1, 1, 1, 1))
                b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                nuevo_b = (b - bn.running_mean) * f + bn.bias
                conv.bias = nn.Parameter(nuevo_b)
                m[i + 1] = nn.Identity()
    return modelo


def convs_de(bloque):
    """(lista de convs en orden, la entrada del bloque se usa en una suma residual?)."""
    if isinstance(bloque, nn.Sequential):                   # stem: Conv, BN/Identity, ReLU
        return [bloque[0]], False
    if isinstance(bloque, DWS):
        return [bloque.f[0][0], bloque.f[1][0]], False
    if isinstance(bloque, InvRes):
        return [s[0] for s in bloque.f], bloque.res
    return None, True                                       # otro tipo: no tocar


def pares_cle(modelo):
    """Pares (productora, consumidora) donde la salida de la productora va SOLO a la
    consumidora (pasando por ReLU o nada), y por lo tanto se puede reescalar."""
    pares = []
    bloques = list(modelo.features)
    info = [convs_de(b) for b in bloques]
    for i, (convs, res) in enumerate(info):
        if convs is None:
            continue
        pares += list(zip(convs[:-1], convs[1:]))           # dentro del bloque
        if i + 1 < len(info):
            sig, sig_res = info[i + 1]
            # la salida de este bloque es la de su ultima conv sólo si no hay suma residual,
            # y la entrada del siguiente va sólo a su primera conv si él no tiene residual
            if not res and sig is not None and not sig_res:
                pares.append((convs[-1], sig[0]))
    return pares


def rango_salida(conv):                                     # por canal de salida
    return conv.weight.abs().amax(dim=(1, 2, 3))


def rango_entrada(conv):                                    # por canal de entrada
    if conv.groups == 1:
        return conv.weight.abs().amax(dim=(0, 2, 3))
    assert conv.groups == conv.in_channels == conv.out_channels, "sólo depthwise o normal"
    return conv.weight.abs().amax(dim=(1, 2, 3))


@torch.no_grad()
def ecualizar(modelo, iteraciones=20):
    pares = pares_cle(modelo)
    for _ in range(iteraciones):
        for a, b in pares:
            r1, r2 = rango_salida(a), rango_entrada(b)
            s = torch.sqrt(r1 / r2.clamp_min(1e-12))
            s = torch.where((r1 > 1e-8) & (r2 > 1e-8), s, torch.ones_like(s)).clamp(1e-3, 1e3)
            a.weight.div_(s.view(-1, 1, 1, 1))
            if a.bias is not None:
                a.bias.div_(s)
            if b.groups == 1:
                b.weight.mul_(s.view(1, -1, 1, 1))
            else:
                b.weight.mul_(s.view(-1, 1, 1, 1))
    return pares


def dispersion(pares):
    """Promedio, sobre las convs involucradas, de max(rango canal)/mediana(rango canal):
    mide cuan desparejos estan los canales (1 = parejo)."""
    vals = []
    for conv in {c for p in pares for c in p}:
        r = rango_salida(conv)
        vals.append((r.max() / r.median().clamp_min(1e-12)).item())
    return sum(vals) / max(len(vals), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pth", type=Path, help="checkpoint de entrenar_tp.py (salidas/<nombre>.pth)")
    a = ap.parse_args()

    ck = torch.load(a.pth, map_location="cpu")
    if ck.get("relu6"):
        sys.exit("Este modelo usa ReLU6: CLE no es valido (ReLU6 no es homogenea). "
                 "Usar un modelo entrenado sin --relu6.")
    modelo = construir(ck["cfg"])
    modelo.load_state_dict(ck["state_dict"])
    modelo.eval()

    x = normalizar(cargar_splits()["val"][0][:256])
    with torch.no_grad():
        ref = modelo(x)
    plegar_bn(modelo)
    pares = pares_cle(modelo)
    antes = dispersion(pares)
    ecualizar(modelo)
    despues = dispersion(pares)
    with torch.no_grad():
        out = modelo(x)
    dif = (out - ref).abs().max().item()
    mismas = (out.argmax(1) == ref.argmax(1)).float().mean().item()
    print(f"pares ecualizados: {len(pares)}")
    print(f"dispersion de rangos entre canales (max/mediana): {antes:.1f} -> {despues:.1f}")
    print(f"chequeo de equivalencia en float: dif. max de logits {dif:.2e}, "
          f"mismas predicciones {100*mismas:.1f} %")
    if mismas < 0.99:
        sys.exit("[ERROR] el modelo ecualizado no es equivalente al original: no exporto.")

    salida = a.pth.with_name(a.pth.stem + "_cle.onnx")
    exportar_onnx(modelo, salida)
    print(f"exportado: {salida}")
    print(f"siguiente: uv run python val_int8.py {a.pth.with_suffix('.onnx')} {salida}")


if __name__ == "__main__":
    main()
