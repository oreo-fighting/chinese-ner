# coding=utf-8
"""错误分解：把漏掉的实体分成「边界错 / 类型错 / 没找到」。

    python analyze_errors.py <predictions_test.json> [train.json]

输出：
  ① 完全正确
  ② 边界对、类型错
  ③ 类型对、边界错      ← 本次工作的主攻方向
  ④ 边界和类型都错
  ⑤ 完全没找到

同时给出「见过 / 没见过」的分布，以及边界偏移量的统计
（正数表示预测得比金标长，负数表示短）。
"""
import io
import json
import sys
from collections import Counter


def spans(es):
    return set((int(e[2]), int(e[2]) + len(e[1]), e[0]) for e in es)


def classify(gold, pred):
    if gold in pred:
        return '1 正确'
    s, e, t = gold
    if any(x[0] == s and x[1] == e for x in pred):
        return '2 边界对类型错'
    ov = [x for x in pred if not (x[1] <= s or x[0] >= e)]
    if not ov:
        return '5 完全没找到'
    if any(x[2] == t for x in ov):
        return '3 类型对边界错'
    return '4 边界和类型都错'


def main():
    if len(sys.argv) < 2:
        raise SystemExit('用法: python analyze_errors.py <predictions.json> [train.json]')
    pred_path = sys.argv[1]
    train_path = sys.argv[2] if len(sys.argv) > 2 else None

    with io.open(pred_path, encoding='utf-8') as f:
        recs = json.load(f)

    seen = set()
    if train_path:
        with io.open(train_path, encoding='utf-8') as f:
            for it in json.load(f):
                for e in it['labels']:
                    w = e[4].strip()
                    if w:
                        seen.add(w)

    cat = Counter()
    by_group = {'见过': Counter(), '没见过': Counter()}
    ds, de = Counter(), Counter()

    for r in recs:
        g, p = spans(r['gold']), spans(r['pred'])
        for gold in g:
            c = classify(gold, p)
            cat[c] += 1
            if seen:
                grp = '见过' if r['text'][gold[0]:gold[1]] in seen else '没见过'
                by_group[grp][c] += 1
            if c.startswith(('3', '4')):
                ov = [x for x in p if not (x[1] <= gold[0] or x[0] >= gold[1])]
                best = max(ov, key=lambda x: min(x[1], gold[1]) - max(x[0], gold[0]))
                ds[best[0] - gold[0]] += 1
                de[best[1] - gold[1]] += 1

    tot = sum(cat.values())
    err = tot - cat['1 正确']
    print('实体总数 %d，漏检 %d' % (tot, err))
    print()
    print('%-18s %7s %8s' % ('类别', '数量', '占漏检'))
    for k in sorted(cat):
        share = '' if k == '1 正确' else '%6.1f%%' % (100.0 * cat[k] / err)
        print('%-18s %7d %8s' % (k, cat[k], share))
    print()

    if seen:
        print('%-18s %8s %8s' % ('类别', '见过', '没见过'))
        for k in sorted(cat):
            print('%-18s %8d %8d' % (k, by_group['见过'][k], by_group['没见过'][k]))
        print()

    if ds:
        n = sum(ds.values())
        within1 = sum(v for k, v in de.items() if abs(k) <= 1)
        within2 = sum(v for k, v in de.items() if abs(k) <= 2)
        print('边界错 %d 例，终点偏移：' % n)
        print('  ±1 字内 %.1f%%，±2 字内 %.1f%%' % (100.0 * within1 / n, 100.0 * within2 / n))
        print('  终点偏短 %d，偏长 %d' % (sum(v for k, v in de.items() if k < 0),
                                          sum(v for k, v in de.items() if k > 0)))


if __name__ == '__main__':
    main()