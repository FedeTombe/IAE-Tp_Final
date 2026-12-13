#!/usr/bin/env bash
# Pipeline completo del TP. Correr desde evaluaciones/tp_cifar100/ con estos
# archivos copiados al lado de datos.py, modelos.py y evaluar.py.
#   ./correr_todo.sh chequeo    # 1) segundos/minutos, sin GPU
#   ./correr_todo.sh entrenar   # 2) GPU, ~1 h por modelo
#   ./correr_todo.sh evaluar    # 3) CPU, ~2-3 min por modelo
#   ./correr_todo.sh entrega    # 4) copia los .onnx finales y arma el grafico
set -euo pipefail
cd "$(dirname "$0")"
T=baseline_resnet56.pth
EP=${EPOCAS:-300}

case "${1:-}" in
  chequeo)
    python3 presupuesto.py                     # estimacion sin dependencias
    uv run python chequear.py                  # medicion real (MACs, pico, ops, .espdl)
    ;;
  entrenar)
    # Prioridad: plata (si llega a 63 % da Bronce + Plata + competencia), despues oro.
    uv run python entrenar_tp.py plata  --epocas $EP --teacher $T --alpha 0.9 --T 4 --evaluar --reanudar
    uv run python entrenar_tp.py oro    --epocas $EP --teacher $T --alpha 0.5 --T 2 --evaluar --reanudar
    uv run python entrenar_tp.py plata_b --epocas $EP --teacher $T --alpha 0.9 --T 4 --evaluar --reanudar
    uv run python ecualizar.py salidas/plata_b.pth      # CLE -> salidas/plata_b_cle.onnx
    # Ablaciones para el informe (sin KD) y respaldo de Bronce
    uv run python entrenar_tp.py oro    --epocas $EP --nombre oro_sinkd   --ls 0.1 --evaluar --reanudar
    uv run python entrenar_tp.py plata  --epocas $EP --nombre plata_sinkd --ls 0.1 --evaluar --reanudar
    uv run python entrenar_tp.py bronce --epocas $EP --teacher $T --alpha 0.9 --T 4 --evaluar --reanudar
    ;;
  evaluar)
    uv run python val_int8.py salidas/*.onnx       # caida por cuantizacion, en val
    uv run python evaluar_todos.py salidas/*.onnx
    ;;
  entrega)
    cp salidas/oro.onnx oro.onnx
    cp salidas/plata_b_cle.onnx plata.onnx
    [ -f salidas/bronce.onnx ] && cp salidas/bronce.onnx bronce.onnx
    for m in oro plata bronce; do [ -f $m.onnx ] && uv run python evaluar.py $m.onnx; done
    uv run --with matplotlib python pareto.py
    ;;
  *) echo "uso: $0 {chequeo|entrenar|evaluar|entrega}"; exit 1 ;;
esac
