#!/usr/bin/env bash
# ============================================================================
# GP + 融合探路（ICH）：把同一套门控融合接进 span 指针解码器
#
# 目的：回答「融合的 +1.00 是不是只对 BIOES+CRF 有效」。
#   纯 GlobalPointer 82.10（三 seed 均值）在正常字符上领先、在稀有字符上落后；
#   若把融合接进 GP 后稀有字劣势被抹平，说明增益来自融合本身；
#   若没有变化，说明增益依赖 CRF 的序列约束。
#
# 产物：GlobalPointer_pytorch-main/GlobalPointer_pytorch-main/outputs/ich_ner/seed_<seed>_fused/
#   每个目录有 metrics_test.json + predictions_test.json + best_model_state_dict.pt
#
# 用法：
#   bash run_gp_fused.sh                          # 3 seeds（约 2 小时）
#   SEEDS="123" bash run_gp_fused.sh              # 先跑 1 个（约 35 分钟）
#   bash run_gp_fused.sh --no_gate                # 对照：只归一化不门控
#   看进度： tail -f <项目>/gp_fused_logs/seed_123.txt
# ============================================================================
set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"
GP_DIR="$ROOT/GlobalPointer_pytorch-main/GlobalPointer_pytorch-main"
LOG_DIR="$ROOT/gp_fused_logs"
cd "$GP_DIR" || exit 1

PY=${PYTHON:-python}
EPOCHS=${EPOCHS:-15}
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run.txt"

say() { echo "$@" | tee -a "$LOG"; }

EXTRA=""
if [ "${1:-}" = "--no_gate" ]; then
  EXTRA="--no_gate"
fi

run_one() {
  local seed="$1"
  local out="$GP_DIR/outputs/ich_ner/seed_${seed}_fused/metrics_test.json"
  local txt="$LOG_DIR/seed_${seed}.txt"

  if [ -f "$out" ]; then
    say "[skip] seed=${seed} 已有结果，跳过"
    return 0
  fi

  say ""
  say ">>> GP+fused seed=${seed} 开始 $(date '+%F %T')  extra='${EXTRA}'"
  "$PY" -u train_fused.py \
      --seed "$seed" \
      --exp_name ich_ner \
      --output_suffix "seed_${seed}_fused" \
      --epochs "$EPOCHS" \
      --log_every 10 \
      $EXTRA > "$txt" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    say "    [ok] seed=${seed} 结束 $(date '+%F %T')"
  else
    say "    [fail] seed=${seed} rc=${rc}，看 $txt"
  fi
  return 0
}

say "=========================================================="
say " GP + 融合 开始 $(date '+%F %T')"
say " 项目目录：$GP_DIR"
say " seeds：${SEEDS:-123 456 789}   epochs=${EPOCHS}"
say "=========================================================="

for seed in ${SEEDS:-123 456 789}; do
  run_one "$seed"
done

say ""
say "=================== 结果汇总 ==================="
GP="$GP_DIR" EPOCHS="$EPOCHS" "$PY" - <<'PYEOF' | tee -a "$LOG"
import json
import os

gp = os.environ['GP']
SEEDS = tuple(int(x) for x in os.environ.get('SEEDS', '123 456 789').split())


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


print('| seed | 模型 | P | R | F1 | 门控均值 |')
print('|---|---|---|---|---|---|')
rows = []
for seed in SEEDS:
    for label, sub in (('纯 GlobalPointer', 'seed_%d' % seed),
                       ('GlobalPointer + 融合', 'seed_%d_fused' % seed)):
        d = read(os.path.join(gp, 'outputs', 'ich_ner', sub, 'metrics_test.json'))
        gate = d.get('gate_mean') if d else None
        if d is None:
            print('| %d | %s | — | — | **缺失** | — |' % (seed, label))
            rows.append((label, None))
        else:
            print('| %d | %s | %.4f | %.4f | **%.4f** | %s |'
                  % (seed, label, d.get('precision', 0), d.get('recall', 0),
                     d.get('f1', 0), ('%.3f' % gate) if gate else '—'))
            rows.append((label, d.get('f1')))

print()
by_label = {}
for label, f1 in rows:
    if f1 is not None:
        by_label.setdefault(label, []).append(f1)

for label in ('纯 GlobalPointer', 'GlobalPointer + 融合'):
    vals = by_label.get(label, [])
    if len(vals) > 1:
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        print('  %-24s %.2f ± %.2f (n=%d)' % (label, mean * 100, var ** 0.5 * 100, len(vals)))
    elif len(vals) == 1:
        print('  %-24s %.2f (n=1)' % (label, vals[0] * 100))
    else:
        print('  %-24s 缺失' % label)

plain = by_label.get('纯 GlobalPointer', [])
fused = by_label.get('GlobalPointer + 融合', [])
if plain and fused and len(plain) == len(fused):
    diffs = [f * 100 - p * 100 for p, f in zip(plain, fused)]
    same = sum(1 for d in diffs if d > 0) == len(diffs) or \
        sum(1 for d in diffs if d < 0) == len(diffs)
    print('\n  逐 seed 差值（融合 − 纯GP）：%s' % ' / '.join('%+.2f' % d for d in diffs))
    print('  均值 %+.2f，符号一致：%s' % (sum(diffs) / len(diffs), '是' if same else '否'))
    print()
    print('  判读：')
    print('   * 融合后 ≈ 82.1 或更低 → 融合增益依赖 CRF 的顺序约束，论文可写「耦合」')
    print('   * 融合后明显 > 82.1（如 ≥83）→ 融合增益与解码器无关，结论更强')
    print('   * 再看 [gate] 均值：若又饱和到 0.95+，说明和 CRF 版是同一个现象')
PYEOF

say ""
say "GP + 融合 结束 $(date '+%F %T')"