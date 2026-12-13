# TP final — Competencia de compresión (CIFAR-100 → ESP32-S3)

IA Embebida — CEIA / CESE — edición a25 — _Integrantes: Gorosito Pablo y Tombesi Federico

> Todas las métricas salen de `evaluar.py` (ver `resultados.csv` y `salidas/*.eval.json`).
> Las marcadas como *estimadas* vienen de `presupuesto.py` y sólo se usaron para diseñar.

## Entrega

| Archivo | Modelo | Niveles | Pesos (.espdl) | Pico | MACs | Acc. float | Acc. int8 | Score |
|---|---|---|---|---|---|---|---|---|
| `oro.onnx` | oro | **Oro** | 53,7 KB | 14,0 KB | 1,32 M | 57,04 % | 54,77 % | 0,0335 |
| `plata.onnx` | plata_b + CLE | **Bronce, Plata** | 109,6 KB | 21,0 KB | 4,37 M | 65,38 % | 63,65 % | 0,0751 |
| `bronce.onnx` | bronce | Bronce | 142,0 KB | 30,0 KB | 6,19 M | 68,20 % | 64,59 % | 0,0995 |

**Niveles alcanzados: Bronce, Plata y Oro.** Modelo que compite: `plata.onnx` (plata_b + CLE), score **0,0751**.

### Cómo reproducir

Desde `evaluaciones/tp_cifar100/` (con GPU para entrenar):

```bash
uv sync
./correr_todo.sh chequeo    # mide MACs, pico y .espdl de las arquitecturas sin entrenar
./correr_todo.sh entrenar   # entrena con KD (semilla 0), exporta y evalúa cada modelo
./correr_todo.sh evaluar    # junta todo en resultados.csv
./correr_todo.sh entrega    # copia oro/plata/bronce.onnx y genera pareto.png
```

Un modelo suelto: `uv run python entrenar_tp.py plata --teacher baseline_resnet56.pth --alpha 0.9 --T 4 --evaluar`

### Archivos

| Archivo | Qué hace |
|---|---|
| `configs_tp.py` | Arquitecturas del grupo en el formato de `modelos.construir(cfg)` |
| `presupuesto.py` | Estimación sin torch de MACs, pico (mismo algoritmo que `evaluar.py`) y `.espdl` |
| `chequear.py` | Exporta las arquitecturas sin entrenar y las mide con `evaluar.py` |
| `entrenar_tp.py` | Entrenamiento con KD, EMA, mejor checkpoint por val, reanudación, export y evaluación |
| `ecualizar.py` | Cross-Layer Equalization: pliega BN y empareja rangos entre capas para que int8 pierda menos |
| `qat.py` | Ajuste fino con cuantización simulada (pesos y activaciones int8, escalas potencia de 2) |
| `val_int8.py` | Accuracy float vs int8 sobre val (mismo cuantizador que `evaluar.py`, sin usar test) |
| `evaluar_todos.py` | Corre `evaluar.py` sobre varios `.onnx` → `resultados.csv` |
| `pareto.py` | Gráfico accuracy int8 vs score → `pareto.png` |
| `correr_todo.sh` | Pipeline completo |
| `salidas/` | Checkpoints (`.pth`), logs de entrenamiento (`.log.json`), resultados de `evaluar.py` (`.eval.json`) y configuración de cuantización de esp-ppq (`.json`) de cada experimento |

`datos.py`, `modelos.py`, `evaluar.py` y `reglas.json` son los de la materia, sin cambios.

## 1. Diagnóstico del baseline

ResNet-56: 125,75 M MACs, 949 KB, 48 KB de pico (bloque residual a 32×32×16: entrada +
2 convs vivas = 3 × 16 KB). Nada cumple: ni siquiera el primer stage entra en la RAM de Oro.

1. **La RAM la dominan las capas a 32×32.** Un tensor 32×32×C ocupa C KB. Hay que bajar la
   resolución en las primeras capas: stem con stride 2 (Oro) o stem de 16–24 canales a
   32×32 seguido de una depthwise con stride 2 (Plata/Bronce).
2. **Lo que más aprieta son los pesos, no los MACs.** Un 1×1 C→C cuesta C² pesos y
   H·W·C² MACs: a 8×8 cada peso "compra" 64 MACs y a 4×4 sólo 16. Plata permite ~84 MACs
   por peso: hay que gastar cómputo a 16×16 y 8×8 y poner pocos parámetros a 4×4.
3. **Cada nodo cuesta ~1,2 KB fijos en el `.espdl`.** Del baseline: 971 760 B − 857 264
   pesos − 4·2 228 bias = 105 584 B en 86 nodos (Conv/Add/Gemm). Conviene tener menos capas
   pero más anchas. El clasificador (C×100) es un costo fijo: con C = 128 son 12,8 k pesos.

## 2. Arquitecturas

Familia MobileNet sin expansión, armada con los bloques de `modelos.py`:

- `dws` (depthwise 3×3 → 1×1, sin atajo) a 16×16: la suma residual obliga a tener viva la
  entrada del bloque, y a esa resolución no hay RAM para eso.
- `ir` con expansión 1 (depthwise → 1×1 lineal + atajo) a 8×8 y 4×4, donde los tensores
  son chicos (8×8×96 = 6 KB).
- Conv → BN → ReLU en todas partes, para que esp-ppq pliegue el BN.

| Modelo | Estructura | MACs | Pico | .espdl* | Score* |
|---|---|---|---|---|---|
| oro | stem 24/s2 · dws32 · 3×ir64 (s2) · ir128 (s2) · fc | 1,32 M | 14 KB | ~55 KB | ~0,034 |
| plata | stem 16 · dws32/s2 · dws48 · 4×ir96 (s2) · ir160 (s2) · fc | 3,61 M | 20 KB | ~98 KB | ~0,066 |
| plata_b | como plata con 4×ir112 | 4,37 M | 21 KB | ~112 KB | ~0,076 |
| bronce | stem 24 · dws32/s2 · ir32 · dws64 · 5×ir112 (s2) · ir192 (s2) · fc | 6,19 M | 30 KB | ~144 KB | ~0,10 |

\* estimado con `presupuesto.py`. Medido con `chequear.py` (modelos sin entrenar; el tamaño no
depende de los pesos entrenados):

| Modelo | MACs | Pico | .espdl medido | Entra en (sin contar accuracy) |
|---|---|---|---|---|
| oro | 1,32 M | 14,0 KB | 52,4 KB | Bronce, Plata, Oro |
| plata | 3,61 M | 20,0 KB | 93,8 KB | Bronce, Plata |
| plata_b | 4,37 M | 21,0 KB | 107,8 KB | Bronce, Plata |
| bronce | 6,19 M | 30,0 KB | 138,8 KB | Bronce |

Los MACs y el pico coinciden exactamente con la estimación; el `.espdl` real salió ~4 % más
chico que el estimado.

## 3. Entrenamiento

`entrenar_tp.py` parte de la receta del `entrenar.py` de la materia (SGD Nesterov, lr 0,1
OneCycle coseno, wd 5e-4, batch 128, crop + flip en GPU, AMP), con estos cambios:

- 300 épocas, evaluación de val en cada época y **mejor checkpoint** (por val, nunca test).
- **EMA** de los pesos (decay 0,999).
- Sin weight decay en BN, bias ni depthwise.
- **Knowledge distillation** desde el baseline: `α·T²·KL + (1−α)·CE`. El enunciado avisa que
  la KD puede restar en modelos muy chicos, así que se ajusta por separado: plata/bronce con
  α = 0,9 y T = 4, oro con α = 0,5 y T = 2, y una corrida sin KD (label smoothing 0,1)
  para comparar.

## 4. Camino seguido

### 4.1 Primera exploración: técnicas aplicadas sobre ResNets

Antes de diseñar una arquitectura propia probamos las técnicas de la materia por separado,
con métricas estáticas de `evaluar.py --rapido`. Ninguna llegó a un nivel, y cada una dejó
una lección que guió el diseño final.

| # | Experimento | Parámetros | MACs | Pico | .espdl | Resultado |
|---|---|---|---|---|---|---|
| 0 | Baseline ResNet-56 | 859 492 | 125,75 M | 48,0 KB | 949,0 KB | 71,83 % int8; ningún nivel |
| 1 | Factorización SVD de las conv 3×3 (rango 0,55), sin reentrenar | 515 072 | 72,83 M | 48,0 KB | ~700 KB* | Ningún nivel |
| 2 | ResNet 4+4+4 (12/24/48) + pruning de filtros por máscara (30 %) | 211 434 | 31,01 M | 36,0 KB | ~259 KB* | Ningún nivel: MACs, pico y pesos fuera de Bronce |
| 3 | ResNet 4+4+4 (10/20/40) como alumno de KD | 144 514 | 21,58 M | 30,0 KB | ~196 KB* | Ningún nivel: los pesos superan los 160 KB de Bronce |

\* estimado: parámetros + ~1,2 KB de overhead por nodo (calibrado con el baseline). Para los
modelos 2 y 3, `presupuesto.py` reproduce exactamente los MACs y el pico que da `evaluar.py`.

**Factorización.** Partir cada conv 3×3 en una 3×3 de rango reducido + una 1×1 baja 40 %
los pesos y los MACs, pero **no mueve el pico**: sigue en 48 KB porque lo dominan los bloques
residuales a 32×32×16 (entrada + dos convs vivas). Además duplica la cantidad de capas, y
cada capa suma overhead fijo al `.espdl`. Para llegar a Bronce hacía falta reducir ~6× los
pesos y ~4× los MACs, y bajar la resolución temprano para la RAM: la factorización sola no
alcanza.

**Pruning por máscara.** `torch.nn.utils.prune` pone en cero los filtros pero no los saca:
la cantidad de parámetros quedó igual (212 944 antes y después) y `evaluar.py` mide lo mismo,
porque el `.espdl` guarda los ceros. Para que el pruning sirva hay que **eliminar** los canales
(reconstruir las capas con menos filtros) o, más simple, diseñar desde el principio una red
angosta, que es lo que hicimos. Además, podar un modelo sin entrenar no tiene sentido: el
criterio de importancia (activación media) sólo significa algo con pesos entrenados.

**KD con un alumno ResNet.** Los MACs y el pico entraban en Bronce, pero la red tiene 41 nodos
(Conv + Add + Gemm) y a ~1,2 KB de overhead por nodo el `.espdl` estimado da ~196 KB, por
encima de los 160 KB. Lección: **conviene tener pocas capas anchas**, y por eso pasamos a la
familia MobileNet con menos bloques. En esta etapa también encontramos errores que corregimos
en el pipeline final:
- el teacher era una ResNet sin entrenar, en lugar de `baseline_resnet56.pth`;
- se entrenaba con las 50 000 imágenes de train, incluidas las de val (viola la regla 1), en
  lugar del split de `datos.py`;
- exportar con `torch.onnx.export` directo generaba `ReduceMean` (op no permitido) y avisos
  de opset 18; `modelos.exportar_onnx()` exporta `GlobalAveragePool` con opset 13.

### 4.2 Arquitecturas propias (pipeline final)

| # | Experimento | Pesos | Pico | MACs | Acc. float | Acc. int8 | Score | Niveles | Conclusión |
|---|---|---|---|---|---|---|---|---|---|
| 4 | oro sin KD (label smoothing 0,1, 200 ép.) | 53,7 KB | 14,0 KB | 1,32 M | 52,99 | 51,63 | 0,0335 | ninguno | Sin KD no llega a Oro: la KD suma +4,0 float / +3,1 int8 (ver fila 11) |
| 5 | oro + KD (α 0,5, T 2) | | | | | | | | ver fila 11 |
| 6 | plata sin KD (label smoothing 0,1, 200 ép.) | 95,8 KB | 20,0 KB | 3,61 M | 61,09 | **1,05** | 0,0648 | ninguno | KD suma +2,2 pts float. En int8 colapsa (ver abajo) |
| 7 | plata + KD (α 0,9, T 4) | | | | | | | | ver fila 9 |
| 8 | bronce + KD | | | | | | | | ver fila 12 |

| 9 | plata (ReLU, KD α 0,9 T 4, 300 ép.) | 95,8 KB | 20,0 KB | 3,61 M | 63,28 | 61,35 | 0,0648 | ninguno | Falta capacidad (val estancado desde ép. 140) y la cuantización cuesta 1,9 pts |
| 10 | plata_b + ReLU6 | 120,8 KB | 21,0 KB | 4,37 M | 64,12 | 59,86 | 0,0810 | ninguno | Más ancho: +0,8 pts float. ReLU6: int8 pierde 4,3 pts y el .espdl crece 13 KB |
| 11 | **oro** (ReLU, KD α 0,5 T 2, 300 ép.) | 53,7 KB | 14,0 KB | 1,32 M | 57,04 | **54,77** | 0,0335 | **Oro** | Cumple con 2,8 pts de margen; la cuantización cuesta 2,3 pts |
| 12 | **bronce** (ReLU, KD α 0,9 T 4, 300 ép.) | 142,0 KB | 30,0 KB | 6,19 M | 68,20 | **64,59** | **0,0995** | **Bronce** (compite) | Cumple con 1,6 pts de margen; la cuantización cuesta 3,6 pts |
| 13 | plata + CLE (sin reentrenar) | 96,2 KB | 20,0 KB | 3,61 M | 63,28 | 61,76 | 0,0650 | ninguno | CLE baja la pérdida por cuantización de 1,93 a 1,52 pts (+0,41); faltan 0,24 para Plata |
| 14 | plata_b (ReLU, semilla 0) | 109,2 KB | 21,0 KB | 4,37 M | 65,38 | 61,78 | 0,0749 | ninguno | +2,1 pts float sobre plata, pero la cuantización cuesta 3,6 pts |
| 15 | plata_b (ReLU, semilla 1) | 109,2 KB | 21,0 KB | 4,37 M | 64,72 | 60,82 | 0,0749 | ninguno | Variación por semilla: ~0,7 pts en float |
| 16 | **plata_b + CLE** | 109,6 KB | 21,0 KB | 4,37 M | 65,38 | **63,65** | **0,0751** | **Bronce, Plata** (compite) | CLE baja la caída de 3,6 a 1,7 pts (en val: 3,94 → 1,63) |
| 17 | plata_b + CLE + QAT (lr 0,005) | — | — | — | — | — | — | — | Divergió en la 1.ª época (val 0,88 % = azar): sin BN y con lr 0,005 el ajuste explota. Se corrigió a lr 5e-4 + recorte de gradiente |

**ReLU6 fue contraproducente.** La idea era acotar las activaciones para que int8 pierda menos,
pero la caída pasó de 1,9 a 4,3 puntos y el `.espdl` creció 13 KB respecto del mismo modelo con
ReLU (107,8 KB medido sin entrenar). La explicación más probable: ESP-DL fusiona Conv + ReLU en
una sola capa, pero `Clip` (lo que exporta ReLU6) queda como capa aparte. Cada una agrega
metadatos al archivo y un punto más de re-cuantización por el que pasa el error.

**Cross-Layer Equalization.** esp-ppq usa una escala por tensor para los pesos. Al plegar el BN
en las depthwise, los canales quedan con magnitudes muy distintas y la escala la fija el más
grande. CLE (Nagel et al., 2019) aprovecha que ReLU(x/s) = ReLU(x)/s para reescalar canal por
canal pares de capas consecutivas: la red es matemáticamente la misma en float, pero con rangos
parejos. No requiere reentrenar.

Nota: las corridas sin KD se hicieron con 200 épocas y las con KD con 300; los modelos sin
KD ya estaban estancados desde ~la época 160, así que la mayor parte de la diferencia es atribuible
a la KD.

**Caída por cuantización medida en val** (`val_int8.py`: calibra con las primeras 512 imágenes
de val y mide sobre las otras 4 488; no usa test):

| Modelo | Float | Int8 sin CLE | Caída | Int8 con CLE | Caída |
|---|---|---|---|---|---|
| plata | 63,97 | 61,68 | 2,30 | 62,05 | 1,92 |
| plata_b (semilla 0) | 66,53 | 62,59 | 3,94 | **64,91** | **1,63** |
| plata_b (semilla 1) | 65,31 | 61,10 | 4,21 | 64,24 | 1,07 |
| plata_b + ReLU6 | 65,80 | 61,41 | 4,39 | — | — |
| oro | 57,58 | 54,92 | 2,65 | | |
| oro sin KD | 53,61 | 51,38 | 2,23 | | |
| bronce | 68,52 | 64,48 | 4,03 | | |
| plata sin KD | 62,83 | **0,87** | 61,97 | | |

CLE reduce la caída en los tres modelos donde se aplicó, y más cuanto más ancho es el modelo
(la red más ancha tiene canales más desparejos). El modelo entregado como `plata.onnx` se eligió
por esta tabla (mejor int8 en val), no por el test.

**Qué funcionó y qué no**

- **Funcionó: diseñar la red para el hardware.** Bajar la resolución enseguida, sacar los
  atajos residuales a 16×16 y usar pocas capas anchas con depthwise separables dejó a los
  tres modelos dentro de los límites de pesos, pico y MACs desde el primer intento, medido con
  `chequear.py` antes de entrenar.
- **Funcionó: knowledge distillation.** Sumó +4,0 puntos en float a oro y +2,2 a plata. Sin
  KD, oro queda en 51,6 % int8 y no llega a Oro. A diferencia de la pista del enunciado, la KD
  no le restó al modelo chico. Una explicación posible es que para oro usamos KD suave (α 0,5,
  T 2) y no la fuerte (α 0,9, T 4); no lo verificamos entrenando oro con KD fuerte.
- **Funcionó: ensanchar plata** (plata → plata_b): +2,1 puntos en float por +13 KB.
- **Lo que más costó fue la cuantización int8:** perdió entre 1,9 y 4,4 puntos, más en los
  modelos más anchos. La causa es que esp-ppq usa una escala por tensor y, con el BN plegado,
  los canales de las depthwise quedan con magnitudes muy distintas. La configuración que exporta
  esp-ppq (`salidas/*.json`) lo confirma: pesos y activaciones usan `PER_TENSOR`, `SYMMETRICAL`
  y `POWER_OF_2`.
- **Funcionó: Cross-Layer Equalization.** Sin reentrenar ni cambiar el tamaño, bajó la caída
  de plata_b de 3,94 a 1,63 puntos (en val) y le dio Plata y Bronce.
- **No funcionó: ReLU6.** Duplicó la caída por cuantización y agrandó el `.espdl` en 13 KB.
  Lo más probable es que `Clip` no se fusione con la Conv en ESP-DL y quede como capa aparte.
- **No funcionó (todavía): QAT.** Con el BN plegado y lr 0,005, el ajuste divergió en la
  primera época. Se corrigió (lr 5e-4 y recorte de gradiente), pero no hizo falta volver a
  probarlo porque CLE alcanzó.
- **Anomalía sin explicar: plata sin KD colapsa en int8** (61 % float → 1 % int8, en val y en
  test). Nuestra hipótesis es una capa con un rango extremo que se come la escala de 8 bits, el
  mismo fenómeno que corrige CLE pero llevado al extremo. No la verificamos.
- **Variación por semilla:** el mismo modelo con otra semilla cambió ~0,7 puntos en float.
  Elegimos entre semillas por val, nunca por test.

## 5. Frontera de Pareto

![Frontera de Pareto](pareto.png)

Accuracy int8 en test contra score (escala logarítmica) de todos los modelos evaluados. En azul,
los entregados; en gris, los experimentos. Se omite `plata sin KD` (colapsa a 1 % en int8) y
`plata_b + QAT` (idéntico a `plata_b + CLE`). Los tres entregados están sobre la frontera: cada uno
es el mejor punto del grupo para su nivel de compresión.
