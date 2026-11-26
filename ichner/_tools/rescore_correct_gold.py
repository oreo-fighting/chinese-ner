# coding=utf-8
"""用原始 BIO 重建正确 gold，重算各系统在测试集上的真实 F1。

背景：mid_data/*.json 由 process_ich.py 生成，其中用 re.finditer 把实体串
重新匹配到句内所有出现位置，导致
  (1) 同一实体被重复标注；
  (2) 短实体被强行嵌进长实体，产生虚假重叠与嵌套。
BIO 文件每个字符只有一个标签，不可能有重叠/嵌套（实测确为 0）。

本脚本按字符位置从 BIO 精确还原 span，与 predictions_test.json 的 pred 对比。
"""
import collections
import io
import json
import os

BASE = r'pytorch_bert_bilstm_crf_ner-bert\data\ich_ner'

SYSTEMS = [
    ('BERT-CRF',   r'pytorch_bert_bilstm_crf_ner-bert\checkpoints\seed_{s}\bert_crf\predictions_test.json'),
    ('BiLSTM',     r'pytorch_bert_bilstm_crf_ner-main\checkpoints\seed_{s}\bert_bilstm_crf\predictions_test.json'),
    ('拼音',       r'pytorch_bert_bilstm_crf_ner-pinyin\checkpoints\seed_{s}\bert_pinyin_crf\predictions_test.json'),
    ('部首',       r'pytorch_bert_bilstm_crf_ner-radical\checkpoints\seed_{s}\bert_radical_crf\predictions_test.json'),
    ('本文',       r'pytorch_bert_bilstm_crf_ner-pinyin-radical\checkpoints\seed_{s}\bert_pinyin_radical_crf\predictions_test.json'),
    ('GP',         r'GlobalPointer_pytorch-main\GlobalPointer_pytorch-main\outputs\ich_ner\seed_{s}\predictions_test.json'),
]
SEEDS = [123, 456, 789]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def read_bio(path):
    sents, cur = [], []
    for line in io.open(path, encoding='utf-8'):
        l = line.rstrip('\n')
        if not l.strip():
            if cur:
                sents.append(cur)
                cur = []
            continue
        p = l.replace('\t', ' ').split()
        if len(p) >= 2:
            cur.append((p[0], p[-1]))
    if cur:
        sents.append(cur)
    return sents


def bio_to_spans(sent):
    spans, start, cure = [], None, None
    for i, (_, tag) in enumerate(sent):
        if tag.startswith('B-'):
            if start is not None:
                spans.append((cure, start, i))
            start, cure = i, tag[2:]
        elif tag.startswith('I-'):
            if start is None or tag[2:] != cure:
                if start is not None:
                    spans.append((cure, start, i))
                start, cure = i, tag[2:]
        else:
            if start is not None:
                spans.append((cure, start, i))
                start, cure = None, None
    if start is not None:
        spans.append((cure, start, len(sent)))
    return spans


# 建立 text -> gold spans 映射
gold_map = collections.defaultdict(list)
dup = collections.Counter()
text_ambig = 0
for split in ['train', 'dev', 'test']:
    for sent in read_bio(os.path.join(BASE, 'raw_data', split + '.txt')):
        t = ''.join(c for c, _ in sent)
        sp = tuple(sorted(bio_to_spans(sent)))
        dup[t] += 1
        gold_map[t].append(sp)

multi = sum(1 for t, c in dup.items() if c > 1)
conflict = 0
clean = {}
for t, lst in gold_map.items():
    if len(set(lst)) > 1:
        conflict += 1
    clean[t] = lst[0]
print('BIO 句子总数 %d（含重复文本 %d），其中文本重复但标注不一致 %d'
      % (len(dup), multi, conflict))
print()


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def overlap_nested(spans):
    ov = ne = 0
    for i, a in enumerate(spans):
        if any(j != i and not (a[2] <= b[1] or a[1] >= b[2]) for j, b in enumerate(spans)):
            ov += 1
        if any(j != i and b[1] <= a[1] and b[2] >= a[2] and (b[1] < a[1] or b[2] > a[2])
               for j, b in enumerate(spans)):
            ne += 1
    return ov, ne


miss_text = collections.Counter()
print('| 系统 | seed | 原 F1 | 校正后 F1 | 差值 | gold重叠 | gold嵌套 |')
print('|---|---|---|---|---|---|---|')

summary = collections.defaultdict(list)
for name, pat in SYSTEMS:
    for s in SEEDS:
        path = os.path.join(ROOT, pat.format(s=s))
        rows = json.load(io.open(path, encoding='utf-8'))
        tp = fp = fn = 0
        gov = gne = 0
        for row in rows:
            t = row['text']
            if t not in clean:
                miss_text[name] += 1
                continue
            g = set(clean[t])
            p = set((e[0], int(e[2]), int(e[2]) + len(e[1])) for e in row['pred'])
            gov += overlap_nested(sorted(g))[0]
            gne += overlap_nested(sorted(g))[1]
            tp += len(g & p)
            fn += len(g - p)
            fp += len(p - g)
        P, R, F = prf(tp, fp, fn)
        summary[name].append(F * 100)
        print('| %s | %d | — | **%.2f** | — | %d | %d |' % (name, s, F * 100, gov, gne))

print('\n| 系统 | 校正后 F1（三个种子均值） |')
print('|---|---|')
for name, _ in SYSTEMS:
    v = summary[name]
    print('| %s | %.2f |' % (name, sum(v) / len(v)))

if miss_text:
    print('\n未匹配到 BIO 文本的条数:', dict(miss_text))