# coding=utf-8
"""在正确 gold（由 BIO 精确还原）上重跑稀有度分层。

要点：
  1. gold 一律来自 raw_data/*.txt 的字符级标注，不使用 mid_data/*.json；
  2. 预测文本若与 BIO 句子不完全一致（长句被切分），用子串匹配回父句并平移偏移；
  3. 字符频次用 BIO train 的全部字符统计。
"""
import collections
import io
import json
import os

BASE = r'pytorch_bert_bilstm_crf_ner-bert\data\ich_ner'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEMS = [
    ('BERT-CRF', r'pytorch_bert_bilstm_crf_ner-bert\checkpoints\seed_{s}\bert_crf\predictions_test.json'),
    ('BiLSTM',   r'pytorch_bert_bilstm_crf_ner-main\checkpoints\seed_{s}\bert_bilstm_crf\predictions_test.json'),
    ('拼音',     r'pytorch_bert_bilstm_crf_ner-pinyin\checkpoints\seed_{s}\bert_pinyin_crf\predictions_test.json'),
    ('部首',     r'pytorch_bert_bilstm_crf_ner-radical\checkpoints\seed_{s}\bert_radical_crf\predictions_test.json'),
    ('本文',     r'pytorch_bert_bilstm_crf_ner-pinyin-radical\checkpoints\seed_{s}\bert_pinyin_radical_crf\predictions_test.json'),
    ('GP',       r'GlobalPointer_pytorch-main\GlobalPointer_pytorch-main\outputs\ich_ner\seed_{s}\predictions_test.json'),
]
SEEDS = [123, 456, 789]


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


# ---- 建立 gold 索引 ----
sent_index = []          # [(text, spans)]
by_text = {}
for split in ['train', 'dev', 'test']:
    for sent in read_bio(os.path.join(BASE, 'raw_data', split + '.txt')):
        t = ''.join(c for c, _ in sent)
        sp = bio_to_spans(sent)
        sent_index.append((t, sp))
        by_text.setdefault(t, sp)

# 字符频次（BIO train）
cf = collections.Counter()
for sent in read_bio(os.path.join(BASE, 'raw_data', 'train.txt')):
    for c, _ in sent:
        cf[c] += 1


def resolve(text):
    """返回该文本对应的 gold spans（父句包含时平移）。"""
    if text in by_text:
        return by_text[text], 0.0
    # 子串匹配：找包含它的父句
    for t, sp in sent_index:
        k = t.find(text)
        if k >= 0:
            out = [(ty, a - k, b - k) for ty, a, b in sp if a >= k and b <= k + len(text)]
            return out, 1.0
    return None, 0.0


def tier_of(text, span, thr):
    mn = min(cf.get(c, 0) for c in text[span[1]:span[2]])
    if mn >= thr:
        return '正常'
    if mn == 0:
        return '含未登录字'
    return '仅含低频字'


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


res = collections.defaultdict(lambda: collections.defaultdict(list))
coverage = None
for name, pat in SYSTEMS:
    for s in SEEDS:
        rows = json.load(io.open(os.path.join(ROOT, pat.format(s=s)), encoding='utf-8'))
        st = collections.defaultdict(lambda: [0, 0, 0])   # tp, fp, fn
        n_ok = n_frag = n_miss = 0
        for row in rows:
            t = row['text']
            g, flag = resolve(t)
            if g is None:
                n_miss += 1
                continue
            n_frag += int(flag > 0)
            n_ok += 1
            gs = set(g)
            ps = set((e[0], int(e[2]), int(e[2]) + len(e[1])) for e in row['pred'])
            for gg in gs:
                k = tier_of(t, gg, 5)
                st[k][0 if gg in ps else 2] += 1
                st['总体'][0 if gg in ps else 2] += 1
            for pp in ps - gs:
                st[tier_of(t, pp, 5)][1] += 1
                st['总体'][1] += 1
        coverage = (n_ok, n_frag, n_miss, len(rows))
        for k in ['正常', '仅含低频字', '含未登录字', '总体']:
            res[name][k].append(prf(*st[k]) * 100)

print('覆盖：参与评分 %d 句（其中 %d 句为长句片段），未匹配 %d，总 %d'
      % coverage)
print()
for k in ['总体', '正常', '仅含低频字', '含未登录字']:
    print('### %s' % k)
    print('| 系统 | 三 seed 均值 | 逐 seed |')
    print('|---|---|---|')
    for name, _ in SYSTEMS:
        v = res[name][k]
        print('| %s | **%.2f** | %s |' % (name, sum(v) / len(v), ' / '.join('%.2f' % x for x in v)))
    print()