# coding=utf-8
"""核对结构型分层：五个序列标注模型 + GP 在重叠/嵌套档上的 F1。"""
import collections
import io
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEMS = [
    ('CRF',    r'pytorch_bert_bilstm_crf_ner-bert\checkpoints\seed_{s}\bert_crf\predictions_test.json'),
    ('BiLSTM', r'pytorch_bert_bilstm_crf_ner-main\checkpoints\seed_{s}\bert_bilstm_crf\predictions_test.json'),
    ('拼音',   r'pytorch_bert_bilstm_crf_ner-pinyin\checkpoints\seed_{s}\bert_pinyin_crf\predictions_test.json'),
    ('部首',   r'pytorch_bert_bilstm_crf_ner-radical\checkpoints\seed_{s}\bert_radical_crf\predictions_test.json'),
    ('本文',   r'pytorch_bert_bilstm_crf_ner-pinyin-radical\checkpoints\seed_{s}\bert_pinyin_radical_crf\predictions_test.json'),
    ('GP',     r'GlobalPointer_pytorch-main\GlobalPointer_pytorch-main\outputs\ich_ner\seed_{s}\predictions_test.json'),
]
SEEDS = [123, 456, 789]


def span_of(e):
    return (e[0], int(e[2]), int(e[2]) + len(e[1]))


def tags(spans):
    out = []
    for ent in spans:
        s, e = ent[1], ent[2]
        ov = any(o != ent and not (e <= o[1] or s >= o[2]) for o in spans)
        ne = any(o != ent and o[1] <= s and o[2] >= e and (o[1] < s or o[2] > e) for o in spans)
        out.append((ov, ne))
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def run(path):
    data = json.load(io.open(path, encoding='utf-8'))
    st = {k: [0, 0, 0] for k in ('overlap', 'no_overlap', 'nested', 'no_nested')}
    for row in data:
        gold = [span_of(x) for x in row['gold']]
        pred = [span_of(x) for x in row['pred']]
        gt, pt = tags(gold), tags(pred)
        gs, ps = set(gold), set(pred)
        for g, (ov, ne) in zip(gold, gt):
            for key, hit in (('overlap', ov), ('no_overlap', not ov),
                             ('nested', ne), ('no_nested', not ne)):
                if hit:
                    if g in ps:
                        st[key][0] += 1
                    else:
                        st[key][2] += 1
        for p_, (ov, ne) in zip(pred, pt):
            if p_ in gs:
                continue
            for key, hit in (('overlap', ov), ('no_overlap', not ov),
                             ('nested', ne), ('no_nested', not ne)):
                if hit:
                    st[key][1] += 1
    return {k: prf(*v) * 100 for k, v in st.items()}


res = collections.defaultdict(list)
for name, pat in SYSTEMS:
    for s in SEEDS:
        res[name].append(run(os.path.join(BASE, pat.format(s=s))))

keys = ['overlap', 'no_overlap', 'nested', 'no_nested']
print('| 系统 | ' + ' | '.join(keys) + ' |')
print('|---|' + '---|' * len(keys))
for name, _ in SYSTEMS:
    cells = []
    for k in keys:
        v = [r[k] for r in res[name]]
        cells.append('%.2f' % (sum(v) / len(v)))
    print('| %s | %s |' % (name, ' | '.join(cells)))