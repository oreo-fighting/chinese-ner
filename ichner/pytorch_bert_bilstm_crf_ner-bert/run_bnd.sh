#!/usr/bin/env bash
# 边界长度头 —— 一键实验
#
#   bash run_bnd.sh <repo_dir> <seed> [apply|noapply]
#
#   apply   （默认）训练 + 推理时真的修正终点
#   noapply 训练 + 只加辅助损失，推理不修正（消融，用来分离「辅助损失」和「修正」的贡献）
set -e
REPO=${1:-.}
SEED=${2:-123}
MODE=${3:-apply}

cd "$REPO"
export PYTHONIOENCODING=utf-8

echo "=== [0] 模块自检（纯 Python） ==="
python selftest_bnd.py

if [ "$MODE" = "noapply" ]; then
  BND_APPLY=False
  TAG=_noapply
else
  BND_APPLY=True
  TAG=
fi

echo
echo "=== 训练 + 评估：seed=$SEED mode=$MODE ==="
python main.py --seed $SEED \
    --use_bnd True --bnd_apply $BND_APPLY \
    --bnd_max_len 16 --bnd_weight 0.5 \
    --bnd_thresh 0.6 --bnd_max_delta 4 \
    --output_dir ./checkpoints/bnd_seed_${SEED}${TAG} --model_name bert_crf \
    --log_dir ./logs/bnd_seed_${SEED}${TAG}

echo
echo "=== 结果 ==="
grep -E "TEST RESULT" -A1 "logs/bnd_seed_${SEED}${TAG}/"*.log 2>/dev/null || \
  grep -E "TEST RESULT" -A1 train_bnd.log 2>/dev/null || \
  echo "（去 checkpoints/bnd_seed_${SEED}${TAG}/metrics_test.json 看）"

echo
echo "=== 错误分解（对比用） ==="
python analyze_errors.py \
  "checkpoints/bnd_seed_${SEED}${TAG}/bert_crf/predictions_test.json" \
  "data/ich_ner/mid_data/train.json" 2>/dev/null || true