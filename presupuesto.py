"""Estimacion SIN torch ni onnx de MACs, pico de activaciones y pesos de una cfg
de modelos.construir(). El pico usa el mismo algoritmo que evaluar.py (tensores
vivos por nodo; ReLU/BN/Flatten en el lugar). Los pesos del .espdl son una
ESTIMACION: el overhead por nodo esta calibrado con el baseline (971 760 B para
859 492 parametros). La medicion oficial es siempre evaluar.py.

  python presupuesto.py            -> tabla de todas las CONFIGS_TP
"""
from configs_tp import CONFIGS_TP

BASE_BYTES, BASE_MACS = 971760, 125753600
OVERHEAD_NODO = 1228  # bytes por Conv/Gemm/Add/GAP: (971760 - pesos - 4*bias) / 86 nodos del baseline
NIVELES = [("Bronce", 163840, 32768, 30_000_000), ("Plata", 131072, 24576, 8_000_000),
           ("Oro", 65536, 16384, 2_000_000)]


class Grafo:
    def __init__(self):
        self.nodos = []          # (op, [entradas], salida, tamano_salida)
        self.tam = {"x": 3 * 32 * 32}
        self.macs = self.pesos = self.bias = 0
        self.n = 0

    def nuevo(self, op, ins, size):
        self.n += 1; t = f"t{self.n}"
        self.nodos.append((op, ins, t)); self.tam[t] = size
        return t

    def conv(self, x, hw, cin, cout, k, s, g=1):
        ho = hw // s
        w = cout * (cin // g) * k * k
        self.macs += ho * ho * w; self.pesos += w; self.bias += cout
        return self.nuevo("Conv", [x], ho * ho * cout), ho

    def add(self, a, b):
        return self.nuevo("Add", [a, b], self.tam[a])

    def pico(self):
        ultimo = {}
        for i, (_, ins, _) in enumerate(self.nodos):
            for t in ins: ultimo[t] = i
        ultimo[self.nodos[-1][2]] = len(self.nodos)
        definido = {"x": -1}
        definido.update({o: i for i, (_, _, o) in enumerate(self.nodos)})
        pico, donde = 0, ""
        for i, (op, _, o) in enumerate(self.nodos):
            vivos = sum(self.tam[b] for b, d in definido.items() if d < i and ultimo.get(b, -1) >= i)
            if vivos + self.tam[o] > pico:
                pico, donde = vivos + self.tam[o], f"{op} #{i} ({self.tam[o]} B de salida)"
        return pico, donde


def analizar(cfg):
    g = Grafo(); x, hw = "x", 32
    c, s = cfg["stem"]
    x, hw = g.conv(x, hw, 3, c, 3, s)
    for tipo, cout, n, stride, exp in cfg["stages"]:
        for i in range(n):
            st = stride if i == 0 else 1
            if tipo == "dws":
                y, h2 = g.conv(x, hw, c, c, 3, st, g=c)
                x, hw = g.conv(y, h2, c, cout, 1, 1)
            elif tipo == "ir":
                mid = c * exp; y, h2 = x, hw
                if exp != 1:
                    y, h2 = g.conv(y, h2, c, mid, 1, 1)
                y, h2 = g.conv(y, h2, mid, mid, 3, st, g=mid)
                y, h2 = g.conv(y, h2, mid, cout, 1, 1)
                x, hw = (g.add(x, y), h2) if (st == 1 and c == cout) else (y, h2)
            elif tipo == "basic":
                y, h2 = g.conv(x, hw, c, cout, 3, st)
                y, h2 = g.conv(y, h2, cout, cout, 3, 1)
                r = x if (st == 1 and c == cout) else g.conv(x, hw, c, cout, 1, st)[0]
                x, hw = g.add(y, r), h2
            c = cout
    if cfg.get("head"):
        x, hw = g.conv(x, hw, c, cfg["head"], 1, 1); c = cfg["head"]
    x = g.nuevo("GlobalAveragePool", [x], c)
    g.macs += c * 100; g.pesos += c * 100; g.bias += 100
    g.nuevo("Gemm", [x], 100)
    pico, donde = g.pico()
    nodos = sum(1 for op, _, _ in g.nodos)
    espdl = g.pesos + 4 * g.bias + OVERHEAD_NODO * nodos
    score = 0.5 * espdl / BASE_BYTES + 0.5 * g.macs / BASE_MACS
    return dict(macs=g.macs, params=g.pesos + g.bias, pico=pico, donde=donde,
                nodos=nodos, espdl=espdl, score=score)


def reporte(nombre, cfg):
    r = analizar(cfg)
    ok = [n for n, p, a, m in NIVELES if r["espdl"] <= p and r["pico"] <= a and r["macs"] <= m]
    print(f"{nombre:9s} MACs {r['macs']/1e6:6.2f} M | params {r['params']:8,d} | "
          f".espdl~ {r['espdl']/1024:6.1f} KB | pico {r['pico']/1024:5.1f} KB | "
          f"nodos {r['nodos']:3d} | score~ {r['score']:.4f} | entra en: {', '.join(ok) or '-'}")
    return r


if __name__ == "__main__":
    def resnet(n, a=(16, 32, 64)):
        return {"stem": (a[0], 1), "stages": [("basic", a[0], n, 1, 1), ("basic", a[1], n, 2, 1),
                                               ("basic", a[2], n, 2, 1)]}
    reporte("resnet56", resnet(9))   # control: debe dar 125.75 M, 859 492 params, 48 KB
    for k, v in CONFIGS_TP.items():
        reporte(k, v)
