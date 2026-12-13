"""Arquitecturas del grupo, en el formato de modelos.construir(cfg).

    cfg = {"stem": (canales, stride),
           "stages": [(tipo, canales, n_bloques, stride, expansion), ...],
           "head": None}

Tipos usados (definidos en modelos.py):
  "dws"           depthwise 3x3 -> 1x1, sin atajo. Se usa a 16x16 porque la suma
                  residual obliga a tener viva la entrada y ahi es donde sobra RAM.
  "ir" con exp=1  depthwise 3x3 -> 1x1 lineal, con atajo si stride 1 y cin == cout
                  (bloque de MobileNetV2 sin expansion). Se usa a 8x8 y 4x4.

Este archivo no importa torch: presupuesto.py lo usa para estimar sin entrenar.
"""

CONFIGS_TP = {
    # Oro: <= 64 KB, <= 16 KB de pico, <= 2 M MACs, >= 52 %
    "oro": {"stem": (24, 2),
            "stages": [("dws", 32, 1, 1, 1),
                       ("ir", 64, 3, 2, 1),
                       ("ir", 128, 1, 2, 1)]},
    # Oro mas ancho (usa el margen de pesos medido: ~58-59 KB estimado). Mismas 15 capas,
    # 72/144 canales en vez de 64/128: mas capacidad para pasar el 52 % con margen.
    "oro_c": {"stem": (24, 2),
              "stages": [("dws", 32, 1, 1, 1),
                         ("ir", 72, 3, 2, 1),
                         ("ir", 144, 1, 2, 1)]},
    # Plata: <= 128 KB, <= 24 KB, <= 8 M, >= 62 %. Con >= 63 % tambien es Bronce y compite.
    "plata": {"stem": (16, 1),
              "stages": [("dws", 32, 1, 2, 1), ("dws", 48, 1, 1, 1),
                         ("ir", 96, 4, 2, 1),
                         ("ir", 160, 1, 2, 1)]},
    # Plata mas ancha: si "plata" queda corta de accuracy y el .espdl deja margen
    "plata_b": {"stem": (16, 1),
                "stages": [("dws", 32, 1, 2, 1), ("dws", 48, 1, 1, 1),
                           ("ir", 112, 4, 2, 1),
                           ("ir", 160, 1, 2, 1)]},
    # Bronce: <= 160 KB, <= 32 KB, <= 30 M, >= 63 %. Respaldo por si plata no llega a 63 %.
    "bronce": {"stem": (24, 1),
               "stages": [("dws", 32, 1, 2, 1), ("ir", 32, 1, 1, 1), ("dws", 64, 1, 1, 1),
                          ("ir", 112, 5, 2, 1),
                          ("ir", 192, 1, 2, 1)]},
}
