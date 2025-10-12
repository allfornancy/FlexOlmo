#!/bin/bash
set -e

MODELS=(
  "/gscratch/zlab/swj0419/MinhengWang/olmo-1b-core-hf"
  "/gscratch/zlab/swj0419/MinhengWang/olmo-1b-math-FINAL-hf"
  "/gscratch/zlab/swj0419/MinhengWang/olmo-1b-math-dp-FINAL-hf"
)

TASKS=("bbh" "math2" "code4")

echo "======================================"
echo "完整评估：3个模型 × 3个任务套件"
echo "======================================"

echo ""
echo "Step 1: 设置评估环境"
bash src/scripts/eval/setup_eval_env.sh

for MODEL in "${MODELS[@]}"; do
  MODEL_NAME=$(basename $MODEL)
  echo ""
  echo "======================================"
  echo "评估模型: $MODEL_NAME"
  echo "======================================"
  
  for TASK in "${TASKS[@]}"; do
    echo ""
    echo "--- 任务: $TASK ---"
    bash src/scripts/eval/run_eval.sh \
      $MODEL \
      $TASK \
      ./eval_results \
      1
  done
done

echo ""
echo "======================================"
echo "生成结果报告"
echo "======================================"

# BBH结果
echo "📊 BBH (推理能力):"
python src/scripts/eval/print_evals.py \
  --base-dir ./eval_results \
  --show-tasks bbh \
  --avg-bbh \
  --transpose \
  --export-csv results_bbh.csv

# Math2结果
echo ""
echo "📊 Math2 (数学能力):"
python src/scripts/eval/print_evals.py \
  --base-dir ./eval_results \
  --show-tasks gsm8k,minerva \
  --transpose \
  --export-csv results_math2.csv

# Code4结果
echo ""
echo "📊 Code4 (编程能力):"
python src/scripts/eval/print_evals.py \
  --base-dir ./eval_results \
  --show-tasks humaneval,mbpp \
  --avg-code \
  --transpose \
  --export-csv results_code4.csv

# 所有结果
echo ""
echo "📊 全部结果:"
python src/scripts/eval/print_evals.py \
  --base-dir ./eval_results \
  --avg-bbh \
  --avg-code \
  --transpose \
  --export-csv results_all.csv

echo ""
echo "======================================"
echo "✅ 评估完成！"
echo "======================================"
echo ""
echo "结果文件："
echo "  - results_bbh.csv (推理)"
echo "  - results_math2.csv (数学)"
echo "  - results_code4.csv (编程)"
echo "  - results_all.csv (全部)"
