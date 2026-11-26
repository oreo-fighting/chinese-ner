# coding=utf-8
"""BIOES 标签 <-> 跨度 的转换，以及「按预测长度修正终点」。

纯 Python，不依赖 torch，可以单独测试。
"""
import json


def load_tag_map(path):
    with open(path, encoding='utf-8') as f:
        tag2id = json.load(f)
    id2tag = {int(v): k for k, v in tag2id.items()}
    return tag2id, id2tag


def spans_from_tags(tags, id2tag):
    """BIOES 标签序列 -> [(start, end_exclusive, type)]"""
    spans = []
    cur_s, cur_t = None, None
    for i, t in enumerate(tags):
        tag = id2tag.get(int(t), 'O')
        if tag == 'O' or '-' not in tag:
            if cur_s is not None:
                spans.append((cur_s, i, cur_t))
                cur_s = None
            continue
        pre, typ = tag.split('-', 1)
        if pre == 'S':
            if cur_s is not None:
                spans.append((cur_s, i, cur_t))
                cur_s = None
            spans.append((i, i + 1, typ))
        elif pre == 'B':
            if cur_s is not None:
                spans.append((cur_s, i, cur_t))
            cur_s, cur_t = i, typ
        elif pre == 'I':
            if cur_s is None:
                cur_s, cur_t = i, typ
        elif pre == 'E':
            if cur_s is None:
                cur_s, cur_t = i, typ
            spans.append((cur_s, i + 1, cur_t))
            cur_s = None
    if cur_s is not None:
        spans.append((cur_s, len(tags), cur_t))
    return spans


def tags_from_spans(spans, n, tag2id):
    tags = [tag2id['O']] * n
    for (s, e, typ) in sorted(spans):
        s, e = max(0, int(s)), min(n, int(e))
        L = e - s
        if L <= 0:
            continue
        if L == 1:
            k = 'S-' + typ
            if k in tag2id:
                tags[s] = tag2id[k]
            continue
        kb, ki, ke = 'B-' + typ, 'I-' + typ, 'E-' + typ
        if kb not in tag2id or ke not in tag2id:
            continue
        tags[s] = tag2id[kb]
        for p in range(s + 1, e - 1):
            tags[p] = tag2id.get(ki, tag2id[kb])
        tags[e - 1] = tag2id[ke]
    return tags


def apply_length_correction(tags, lengths, probs, tag2id, id2tag,
                            thresh=0.6, max_delta=4, max_len=None):
    """对每个实体，用「起点位置预测的长度」改写终点。

    只在同时满足下列条件时改（保守，避免把对的改坏）：
      1. 预测长度合法且与当前长度不同
      2. 该位置长度预测的置信度 >= thresh
      3. 长度变化幅度 <= max_delta
      4. 改完不和别的跨度重叠
    返回 (新标签序列, 修正个数)
    """
    n = len(tags)
    span_list = spans_from_tags(tags, id2tag)
    occupied = [(s, e) for (s, e, _) in span_list]
    new_spans, fixed = [], 0

    for (s, e, typ) in span_list:
        cur = e - s
        L = int(lengths[s]) if s < len(lengths) else cur
        p = float(probs[s]) if s < len(probs) else 0.0
        cand = s + L
        ok = (L > 0 and L != cur and p >= thresh
              and abs(L - cur) <= max_delta and cand <= n
              and (max_len is None or L <= max_len))
        if ok:
            for (os_, oe) in occupied:
                if (os_, oe) == (s, e):
                    continue
                if not (cand <= os_ or s >= oe):
                    ok = False
                    break
        if ok:
            new_spans.append((s, cand, typ))
            fixed += 1
        else:
            new_spans.append((s, e, typ))

    return tags_from_spans(new_spans, n, tag2id), fixed