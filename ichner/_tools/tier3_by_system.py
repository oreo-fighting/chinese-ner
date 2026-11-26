# coding=utf-8
"""按最小字符频次把 gold 实体分三档（≥5 / 1-4 / 0），跨系统比较。

与 stratified_eval.py 的二分口径不同，这里复现论文表 5 的三档划分：
  正常      实体中所有字符的训练集频次 >= 5
  仅含低频字  最小频次在 1..4
  含未登录字  最小频次 == 0
"""
import collections
import io
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(BASE, 'pytorch_bert_bilstm_crf_ner-bert', 'data', 'ich_ner', 'mid_data', 'train.json')

SYSTEMS = [
    ('CRF',     r'pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_{s}/bert_crf/predictions_test.json'),
    ('BiLSTM',  r'pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_{s}/bert_bilstm_crf/predictions_test.json'),
    ('拼音',    r'pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_{s}/bert_pinyin_crf/predictions_test.json'),
    ('部首',    r'pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_{s}/bert_radical_crf/predictions_test.json'),
    ('本文',    r'pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_{s}/bert_pinyin_radical_crf/predictions_test.json'),
    ('GP', r'GlobalPointer_pytorch-main/GlobalPointer_pytorch-main/outputs/ich_ner/seed_{s}/predictions_test.json'),
]
SEEDS = [int(x) for x in os.environ.get('SEEDS', '123 456 789').split()]

TIERS = ['正常', '仅含低频字', '含未登录字']
ORDER = {t: i for i, t in enumerate(TIERS)}


def span_of(e):
    t, txt, s = e[0], e[1], int(e[2])
    return (t, s, s + len(txt))


def tier_of(ent, cf):
    s, e = ent[1], ent[2]
    mn = min(cf.get(c, 0) for c in TEXT[s:e])
    if mn >= 5:
        return '正常'
    if mn == 0:
        return '含未登录字'
    return '仅含低频字'


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def eval_seed(path, cf, rows_out):
    with io.open(path, encoding='utf-8') as f:
        data = json.load(f)
    gold_n = collections.Counter()
    tp = collections.Counter()
    fp = collections.Counter()
    fn = collections.Counter()
    for row in data:
        global TEXT
        TEXT = row['text']
        gold = [span_of(x) for x in row['gold']]
        pred = [span_of(x) for x in row['pred']]
        gs, ps = set(gold), set(pred)
        for g in gold:
            t = tier_of(g, cf)
            gold_n[t] += 1
            if g in ps:
                tp[t] += 1
            else:
                fn[t] += 1
        for p in pred:
            if p not in gs:
                fp[tier_of(p, cf)] += 1
    res = {}
    for t in TIERS:
        res[t] = prf(tp[t], fp[t], fn[t])
    res['总体'] = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    rows_out.append(res)
    return gold_n


def main():
    with io.open(TRAIN, encoding='utf-8') as f:
        items = json.load(f)
    cf = collections.Counter(c for it in items for c in it['text'])

    table = {}
    counts = None
    for name, pat in SYSTEMS:
        per_seed = []
        for s in SEEDS:
            path = os.path.join(BASE, pat.format(s=s))
            if not os.path.exists(path):
                print('[skip] 缺文件：%s' % path)
                continue
            counts = eval_seed(path, cf, per_seed)
        table[name] = per_seed

    N = len(next(iter(table.values())))

    def ms(vals):
        m = sum(vals) / len(vals)
        sd = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5
        return m, sd

    for tier in TIERS + ['总体']:
        print('\n### %s（%d 个 gold 实体）' % (tier, counts[tier] if tier != '总体' else sum(counts.values())))
        print('| 系统 | F1（均值±标准差） | 逐 seed |')
        print('|---|---|---|')
        for name, _ in SYSTEMS:
            f = [table[name][i][tier][2] * 100 for i in range(N)]
            m, sd = ms(f)
            star = ' **←**' if name == '本文' else ''
            print('| %s%s | %.2f±%.2f | %s |' % (name, star, m, sd, ' / '.join('%.2f' % x for x in f)))

    print('\n### 本文相对各系统的差值（百分点）')
    print('| 档 | ' + ' | '.join('vs %s' % n for n,_ in SYSTEMS if n!='本文') + ' | 本文排名 |')
    print('|' + '---|'*(len(SYSTEMS))) 
    for tier in TIERS:
        cells = []
        for name, _ in SYSTEMS:
            if name == '本文':
                continue
            d = [table['本文'][i][tier][2] * 100 - table[name][i][tier][2] * 100
                 for i in range(N)]
            m, _ = ms(d)
            same = all(x > 0 for x in d) or all(x < 0 for x in d)
            cells.append('%+.2f%s' % (m, '' if same else '(异号)'))
        means = {name: ms([table[name][i][tier][2] * 100 for i in range(N)])[0]
                 for name, _ in SYSTEMS}
        rank = sorted(means, key=lambda k: -means[k]).index('本文') + 1
        print('| %s | %s | %d/%d |' % (tier, ' | '.join(cells), rank, len(SYSTEMS)))


if __name__ == '__main__':
    main()