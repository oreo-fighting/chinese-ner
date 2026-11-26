# coding=utf-8
"""用原始 BIO 文件重建 gold span（按字符位置精确还原），与 mid_data JSON 对比。

用途：检查 process_ich.py 用 re.finditer 重匹配实体串所引入的
      重复实体与虚假重叠/嵌套。
"""
import collections
import io
import json
import os

BASE = r'pytorch_bert_bilstm_crf_ner-bert\data\ich_ner'


def read_bio(path):
    """返回 [[(char, tag), ...], ...]，空行为句界。"""
    sents, cur = [], []
    for line in io.open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if not line.strip():
            if cur:
                sents.append(cur)
                cur = []
            continue
        parts = line.replace('\t', ' ').split()
        if len(parts) < 2:
            continue
        cur.append((parts[0], parts[-1]))
    if cur:
        sents.append(cur)
    return sents


def bio_to_spans(sent):
    """BIO -> [(type, start, end)]，start/end 为句内字符下标。"""
    spans = []
    start, cur_type = None, None
    for i, (_, tag) in enumerate(sent):
        if tag.startswith('B-'):
            if start is not None:
                spans.append((cur_type, start, i))
            start, cur_type = i, tag[2:]
        elif tag.startswith('I-'):
            if start is None or tag[2:] != cur_type:
                if start is not None:
                    spans.append((cur_type, start, i))
                start, cur_type = i, tag[2:]
        else:
            if start is not None:
                spans.append((cur_type, start, i))
                start, cur_type = None, None
    if start is not None:
        spans.append((cur_type, start, len(sent)))
    return spans


def count_overlap_nested(spans):
    ov = ne = 0
    for i, a in enumerate(spans):
        for j, b in enumerate(spans):
            if i == j:
                continue
            if not (a[2] <= b[1] or a[1] >= b[2]):
                ov += 1
                break
        for j, b in enumerate(spans):
            if i == j:
                continue
            if b[1] <= a[1] and b[2] >= a[2] and (b[1] < a[1] or b[2] > a[2]):
                ne += 1
                break
    return ov, ne


rows = []
for split in ['train', 'dev', 'test']:
    bio = read_bio(os.path.join(BASE, 'raw_data', split + '.txt'))
    n_ent = ov_sum = ne_sum = 0
    for s in bio:
        sp = bio_to_spans(s)
        n_ent += len(sp)
        o, n = count_overlap_nested(sp)
        ov_sum += o
        ne_sum += n

    js = json.load(io.open(os.path.join(BASE, 'mid_data', split + '.json'), encoding='utf-8'))
    n_json = sum(len(x['labels']) for x in js)

    # JSON 侧的重叠/嵌套
    jov = jne = 0
    for x in js:
        sp = [(l[1], int(l[2]), int(l[3])) for l in x['labels']]
        o, n = count_overlap_nested(sp)
        jov += o
        jne += n

    rows.append((split, len(bio), n_ent, ov_sum, ne_sum, len(js), n_json, jov, jne))

print('| 划分 | BIO句 | BIO实体 | BIO重叠 | BIO嵌套 | JSON句 | JSON实体 | JSON重叠 | JSON嵌套 |')
print('|---|---|---|---|---|---|---|---|---|')
tot = [0] * 8
for r in rows:
    print('| %s | %d | %d | %d | %d | %d | %d | %d | %d |' % r)
    for k in range(8):
        tot[k] += r[k + 1]
print('| **合计** | %d | %d | %d | %d | %d | %d | %d | %d |' % tuple(tot))