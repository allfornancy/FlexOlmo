#!/bin/bash
set -e

MODEL="/gscratch/zlab/swj0419/MinhengWang/olmo-1b-math-FINAL-hf"
OUTPUT_DIR="./eval_results"

echo "======================================"
echo "评估模型2: FSDP训练版"
echo "======================================"

echo ""
echo "[1/3] 开始 BBH 评估..."
bash src/scripts/eval/run_eval.sh \
  $MODEL \
  bbh \
  $OUTPUT_DIR \
  1

echo ""
echo "[2/3] 开始 Math2 评估..."
bash src/scripts/eval/run_eval.sh \
  $MODEL \
  math2 \
  $OUTPUT_DIR \
  1

echo ""
echo "[3/3] 开始 Code4 评估..."
bash src/scripts/eval/run_eval.sh \
  $MODEL \
  code4 \
  $OUTPUT_DIR \
  1

echo ""
echo "======================================"
echo "✅ 模型2评估完成！"
echo "======================================"
