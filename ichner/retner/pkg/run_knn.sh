#!/usr/bin/env bash
# KNN 检索类型先验 —— 一键实验
# 用法：
#   bash run_knn.sh <repo_dir> train  [seed]    从头训练（默认，~25 分钟一轮）
#   bash run_knn.sh <repo_dir> reuse  [seed]    复用已有 checkpoint，只做检索评估（~5 分钟）
set -e
REPO=${1:-.}
MODE=${2:-train}
SEED=${3:-123}

cd "$REPO"
export PYTHONIOENCODING=utf-8

echo "=== [0] 模块自检 ==="
python selftest_knn.py

if [ "$MODE" = "reuse" ]; then
  echo
  echo "=== 复用模式：只用已有 checkpoint 做检索评估，不训练 ==="
  python main.py --seed $SEED --only_eval True \
      --use_knn True --knn_k 32 --knn_tau 1.0 \
      --knn_lambdas "0.1,0.2,0.3,0.4,0.5" \
      --knn_save "knn_store_seed${SEED}.pt" \
      --log_dir "runs/knn/seed${SEED}"
else
  echo
  echo "=== 训练模式：训练结束后自动建库 + 扫 lambda ==="
  python main.py --seed $SEED \
      --use_knn True --knn_k 32 --knn_tau 1.0 \
      --knn_lambdas "0.1,0.2,0.3,0.4,0.5" \
      --knn_save "knn_store_seed${SEED}.pt" \
      --log_dir "runs/knn/seed${SEED}"
fi

echo
echo "=== 日志里的关键行 ==="
grep -E "kNN OFF|kNN k=|最佳 lam" "runs/knn/seed${SEED}/"*.log 2>/dev/null || \
  echo "（没找到日志，去 runs/knn/seed${SEED}/ 下看）"