"""
entrenar_tp.py — entrena una arquitectura de configs_tp.py (o de modelos.CONFIGS)
con knowledge distillation desde el baseline, usando datos.py y modelos.py de la materia.

Uso (desde evaluaciones/tp_cifar100/):
    uv run python entrenar_tp.py plata --teacher baseline_resnet56.pth --alpha 0.9 --T 4
    uv run python entrenar_tp.py oro   --teacher baseline_resnet56.pth --alpha 0.5 --T 2
    uv run python entrenar_tp.py oro   --nombre oro_sinkd --ls 0.1       # sin KD (ablacion)
    ... agregar --evaluar para correr evaluar.py al terminar
    ... agregar --relu6 para acotar activaciones (menos perdida al cuantizar a int8)
    ... agregar --reanudar para seguir un entrenamiento cortado (Colab desconectado)

Cambios respecto del entrenar.py de la materia:
  - Evalua val en TODAS las epocas y se queda con el mejor checkpoint (no el ultimo).
  - EMA de los pesos (suele sumar 0,5-1 punto en redes chicas).
  - Sin weight decay en BN, bias y depthwise (las depthwise tienen pocos pesos y el
    decay las aplasta).
  - Label smoothing y Cutout opcionales (en GPU, como el augment de datos.py).
  - Guarda {"cfg", "state_dict"} igual que el original, el .onnx y un log .json.

Reglas: split y normalizacion de datos.py; el test no se toca (seleccion por val).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs_tp import CONFIGS_TP
from datos import augment, batches, cargar_splits, normalizar
from modelos import CONFIGS, construir, exportar_onnx

AQUI = Path(__file__).resolve().parent
TODAS = {**CONFIGS, **CONFIGS_TP}


@torch.no_grad()
def evaluar(modelo, x, y, bs=1000):
    modelo.eval()
    ok = 0
    for xb, yb in batches(x, y, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb.is_cuda):
            ok += (modelo(xb).argmax(1) == yb).sum().item()
    return ok / len(x)


def cutout(x, lado):
    """Tapa un cuadrado de lado x lado en una posicion al azar de cada imagen (en GPU)."""
    if lado <= 0:
        return x
    n, _, h, w = x.shape
    cy = torch.randint(0, h, (n, 1, 1), device=x.device)
    cx = torch.randint(0, w, (n, 1, 1), device=x.device)
    ys = torch.arange(h, device=x.device).view(1, h, 1)
    xs = torch.arange(w, device=x.device).view(1, 1, w)
    tapa = ((ys - cy).abs() <= lado // 2) & ((xs - cx).abs() <= lado // 2)
    return x.masked_fill(tapa[:, None], 0.0)


def a_relu6(modelo):
    """Reemplaza todas las ReLU por ReLU6 (se exporta como Clip(0, 6), op permitido y
    "en el lugar"). Acotar las activaciones achica el rango que tiene que cubrir la escala
    int8 y suele bajar la perdida por cuantizacion."""
    for nombre, m in list(modelo.named_modules()):
        for hijo_nombre, hijo in list(m.named_children()):
            if isinstance(hijo, nn.ReLU):
                setattr(m, hijo_nombre, nn.ReLU6(inplace=True))
    return modelo


def armar(cfg, relu6):
    m = construir(cfg)
    return a_relu6(m) if relu6 else m


def grupos_wd(modelo, wd):
    decay, sin = [], []
    for m in modelo.modules():
        for p in m.parameters(recurse=False):
            es_dw = isinstance(m, nn.Conv2d) and m.groups > 1
            (sin if p.dim() <= 1 or es_dw else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": sin, "weight_decay": 0.0}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", choices=sorted(TODAS))
    ap.add_argument("--epocas", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--teacher", type=Path, default=None, help="baseline_resnet56.pth para KD")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--ls", type=float, default=0.0, help="label smoothing (sugerido 0.1 sin KD)")
    ap.add_argument("--cutout", type=int, default=0, help="lado del Cutout en px (0 = no)")
    ap.add_argument("--relu6", action="store_true",
                    help="usar ReLU6 en vez de ReLU (ayuda a que int8 pierda menos)")
    ap.add_argument("--ema", type=float, default=0.999, help="decaimiento del EMA (0 = no)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nombre", default=None)
    ap.add_argument("--salidas", type=Path, default=AQUI / "salidas")
    ap.add_argument("--evaluar", action="store_true", help="correr evaluar.py al terminar")
    ap.add_argument("--reanudar", action="store_true",
                    help="si existe salidas/<nombre>.estado.pth, seguir desde esa epoca "
                         "(para cuando Colab se desconecta)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("[AVISO] sin GPU: va a ser muy lento. Usar Colab/Kaggle con GPU.")
    args.salidas.mkdir(parents=True, exist_ok=True)
    nombre = args.nombre or args.modelo
    cfg = TODAS[args.modelo]

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    modelo = armar(cfg, args.relu6).to(dev).to(memory_format=torch.channels_last)
    print(f"[{nombre}] parametros: {sum(p.numel() for p in modelo.parameters()):,}")
    ema = None
    if args.ema > 0:
        ema = torch.optim.swa_utils.AveragedModel(
            modelo, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema),
            use_buffers=True)

    teacher = None
    if args.teacher:
        ck = torch.load(args.teacher, map_location=dev)
        teacher = construir(ck["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        print(f"[{nombre}] KD desde {args.teacher.name} (val {evaluar(teacher, xva, yva):.4f}), "
              f"alpha {args.alpha}, T {args.T}")

    opt = torch.optim.SGD(grupos_wd(modelo, args.wd), lr=args.lr, momentum=0.9, nesterov=True)
    pasos = args.epocas * ((len(xtr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=pasos,
                                                pct_start=0.05, anneal_strategy="cos",
                                                div_factor=10, final_div_factor=1000)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    hist, mejor, t0 = [], {"val": -1.0}, time.time()
    ruta_pth = args.salidas / f"{nombre}.pth"
    ruta_estado = args.salidas / f"{nombre}.estado.pth"
    inicio = 1
    if args.reanudar and ruta_estado.exists():
        # archivo propio: weights_only=False para poder leer el estado del scheduler
        e = torch.load(ruta_estado, map_location=dev, weights_only=False)
        if e["epocas"] != args.epocas:
            raise SystemExit(f"el estado guardado es de {e['epocas']} epocas y pediste {args.epocas}: "
                             "usar el mismo --epocas o borrar " + ruta_estado.name)
        modelo.load_state_dict(e["modelo"])
        if ema is not None and e["ema"] is not None:
            ema.load_state_dict(e["ema"])
        opt.load_state_dict(e["opt"]); sched.load_state_dict(e["sched"])
        scaler.load_state_dict(e["scaler"])
        torch.set_rng_state(e["rng"].cpu())
        if dev == "cuda" and e["rng_cuda"] is not None:
            torch.cuda.set_rng_state(e["rng_cuda"].cpu())
        hist, mejor, inicio = e["hist"], e["mejor"], e["ep"] + 1
        print(f"[{nombre}] reanudando desde la epoca {inicio} (mejor val hasta ahora "
              f"{mejor['val']:.4f})")
    for ep in range(inicio, args.epocas + 1):
        modelo.train()
        for xb, yb in batches(xtr, ytr, args.bs, shuffle=True):
            xb = cutout(augment(xb), args.cutout).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                s = modelo(xb)
                loss = F.cross_entropy(s.float(), yb, label_smoothing=args.ls)
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(F.log_softmax(s.float() / args.T, 1),
                                  F.softmax(t.float() / args.T, 1),
                                  reduction="batchmean") * args.T ** 2
                    loss = args.alpha * kd + (1 - args.alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(modelo)

        acc = evaluar(modelo, xva, yva)
        acc_ema = evaluar(ema.module, xva, yva) if ema is not None else -1.0
        cand, acc_c, cual = (ema.module, acc_ema, "ema") if acc_ema > acc else (modelo, acc, "modelo")
        if acc_c > mejor["val"]:
            mejor = {"val": acc_c, "epoca": ep, "de": cual}
            sd = {k: v.detach().float().cpu() for k, v in cand.state_dict().items()}
            torch.save({"cfg": cfg, "relu6": args.relu6, "state_dict": sd}, ruta_pth)
        hist.append({"epoca": ep, "val": acc, "val_ema": acc_ema, "seg": round(time.time() - t0)})
        # estado completo para --reanudar (se escribe a un temporal y se renombra, asi un
        # corte a mitad de la escritura no deja el archivo roto)
        tmp = ruta_estado.with_suffix(".tmp")
        torch.save({"ep": ep, "epocas": args.epocas, "modelo": modelo.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if dev == "cuda" else None,
                    "hist": hist, "mejor": mejor}, tmp)
        tmp.replace(ruta_estado)
        print(f"[{nombre}] ep {ep:3d}  val {acc:.4f}  ema {acc_ema:.4f}  "
              f"mejor {mejor['val']:.4f} (ep {mejor['epoca']})  ({time.time() - t0:.0f}s)", flush=True)

    # export del mejor checkpoint
    ck = torch.load(ruta_pth, map_location="cpu")
    final = armar(ck["cfg"], ck.get("relu6", False))
    final.load_state_dict(ck["state_dict"])
    ruta_onnx = args.salidas / f"{nombre}.onnx"
    exportar_onnx(final, ruta_onnx)
    (args.salidas / f"{nombre}.log.json").write_text(json.dumps(
        {"modelo": args.modelo, "cfg": cfg, "args": {k: str(v) for k, v in vars(args).items()},
         "mejor": mejor, "historia": hist}, indent=2))
    print(f"[{nombre}] listo: mejor val {mejor['val']:.4f} (ep {mejor['epoca']}, {mejor['de']}) "
          f"-> {ruta_onnx.name}, {time.time() - t0:.0f}s")

    if args.evaluar:
        subprocess.run([sys.executable, str(AQUI / "evaluar.py"), str(ruta_onnx),
                        "--json", str(args.salidas / f"{nombre}.eval.json")], check=False)


if __name__ == "__main__":
    main()
