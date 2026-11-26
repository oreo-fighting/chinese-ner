#!/usr/bin/env bash
# ============================================================================
# concat 消融（ICH）：直接拼接 vs 归一化后拼接 vs 归一化+门控
#
# 目录约定：消融产物全部落在 ~/new_model/_ablation/ 下，和主实验完全隔离。
#
#   ~/new_model/
#   ├── pytorch_bert_bilstm_crf_ner-pinyin-radical/
#   │   └── checkpoints/seed_123/bert_pinyin_radical_crf/   ← 主实验，只读不动
#   └── _ablation/
#       ├── checkpoints/seed_123/bert_ln_concat_crf/
#       ├── checkpoints/seed_123/bert_concat_crf/
#       ├── logs/seed_123/                     tensorboard
#       ├── logs_text/<模型>_seed<种子>.txt     每个 run 的完整 stdout
#       └── run.txt                            进度汇总
#
#   想清掉重来：rm -rf ~/new_model/_ablation
#
# 指标链： BERT-CRF                        80.56
#          → +拼音+部首（直接拼接）        bert_concat_crf
#          → +拼音+部首（先归一化再拼接）   bert_ln_concat_crf
#          → +拼音+部首（归一化+门控，本文）81.53   ← 已有，在 pinyin-radical 目录里
#
# 为什么必须跑归一化那组：
#   实测三路范数 BERT 20.6 / 拼音 0.16 / 部首 0.11，
#   拼音只占 0.79%，直接拼接等于「BERT + 一点噪声」，会退化成纯 BERT。
#   拿它和门控比，赢的是 LayerNorm 而不是门控。加上 ln_concat 才是公平对照。
#
# 用法：
#   bash run_concat_ablation.sh                     # 3 seeds × 2 组（约 3 小时）
#   SEEDS="123" bash run_concat_ablation.sh         # 只跑 seed 123（约 1 小时）
#   SEEDS="123" ONLY=ln bash run_concat_ablation.sh # 只跑「归一化+拼接」（约 30 分钟）
#   看进度： tail -f ~/new_model/_ablation/run.txt
# ============================================================================
set -u

MODEL_DIR="$(cd "$(dirname "$0")" && pwd)/pytorch_bert_bilstm_crf_ner-pinyin-radical"
OUT_ROOT="$(cd "$(dirname "$0")" && pwd)/_ablation"
cd "$MODEL_DIR" || exit 1

PY=${PYTHON:-python}
mkdir -p "$OUT_ROOT/checkpoints" "$OUT_ROOT/logs" "$OUT_ROOT/logs_text"
LOG="$OUT_ROOT/run.txt"

say() { echo "$@" | tee -a "$LOG"; }

run_one() {
  local name="$1"; shift
  local seed="$1"; shift
  local out="$OUT_ROOT/checkpoints/seed_${seed}/${name}/metrics_test.json"
  local txt="$OUT_ROOT/logs_text/${name}_seed${seed}.txt"

  if [ -f "$out" ]; then
    say "[skip] ${name} seed=${seed} 已有结果，跳过"
    return 0
  fi

  say ""
  say ">>> ${name} seed=${seed}   开始 $(date '+%F %T')"
  say "    args: --use_gate False --model_name ${name} $*"
  "$PY" -u main.py \
      --variant_file variant.json \
      --seed "$seed" \
      --output_dir "$OUT_ROOT/checkpoints/seed_${seed}" \
      --log_dir "$OUT_ROOT/logs/seed_${seed}" \
      --use_gate False \
      --model_name "$name" \
      "$@" > "$txt" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "    [ok] ${name} seed=${seed}   结束 $(date '+%F %T')"
  else
    say "    [fail] ${name} seed=${seed} rc=${rc}，看 $txt"
  fi
  return 0
}

say "=========================================================="
say " concat 消融开始 $(date '+%F %T')"
say " 产物目录：$OUT_ROOT"
say " seeds：${SEEDS:-123 456 789}"
say "=========================================================="

for seed in ${SEEDS:-123 456 789}; do
  # 先跑「有归一化」的那组：它是决定性对照，中途被打断也先有它
  if [ "${ONLY:-both}" != "concat" ]; then
    run_one bert_ln_concat_crf "$seed" --concat_norm True
  fi
  if [ "${ONLY:-both}" != "ln" ]; then
    run_one bert_concat_crf    "$seed" --concat_norm False
  fi
done

say ""
say "=================== 结果汇总 ==================="
ABL_ROOT="$OUT_ROOT" MAIN_DIR="$MODEL_DIR" "$PY" - <<'PYEOF' | tee -a "$LOG"
import json
import os

abl = os.environ['ABL_ROOT']
main = os.environ['MAIN_DIR']

# (显示名, 模型名, 根目录)：门控模型仍从主实验目录读，只读不动
CASES = [
    ('直接拼接（无归一化）', 'bert_concat_crf', abl),
    ('归一化 + 拼接', 'bert_ln_concat_crf', abl),
    ('归一化 + 门控（本文）', 'bert_pinyin_radical_crf', main),
]
SEEDS = tuple(int(x) for x in os.environ.get('SEEDS', '123 456 789').split())

rows = []
for seed in SEEDS:
    for label, name, root in CASES:
        path = os.path.join(root, 'checkpoints', 'seed_%d' % seed, name, 'metrics_test.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                d = json.load(f)
            rows.append((seed, label, d.get('precision'), d.get('recall'), d.get('f1')))
        else:
            rows.append((seed, label, None, None, None))

print('| seed | 融合方式 | P | R | F1 |')
print('|---|---|---|---|---|')
for seed, label, p, r, f1 in rows:
    if f1 is None:
        print('| %d | %s | — | — | **缺失** |' % (seed, label))
    else:
        print('| %d | %s | %.4f | %.4f | **%.4f** |' % (seed, label, p, r, f1))

print()
print('跨 seed 均值：')
by_label = {}
for seed, label, p, r, f1 in rows:
    if f1 is not None:
        by_label.setdefault(label, []).append(f1)
for label, _name, _root in CASES:
    vals = by_label.get(label, [])
    if len(vals) > 1:
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        print('  %-24s %.2f ± %.2f  (n=%d)' % (label, mean * 100, var ** 0.5 * 100, len(vals)))
    elif len(vals) == 1:
        print('  %-24s %.2f  (n=1，还差 %d 个 seed)'
              % (label, vals[0] * 100, len(SEEDS) - len(vals)))
    else:
        print('  %-24s 缺失' % label)

print()
print('判读：')
print('  1) 直接拼接 ≈ 80.5（和 BERT-CRF 一样）→ 不归一化时特征被淹没，符合预期')
print('  2) 归一化+拼接 ≈ 81.5（和门控一样）→ 门控没有独立价值，创新点要改成"多流归一化融合"')
print('  3) 归一化+拼接 明显低于 81.5（如 ≤81.0）→ 门控立住了，这是论文的核心证据')
PYEOF

say ""
say "concat 消融结束 $(date '+%F %T')"