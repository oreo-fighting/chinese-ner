# coding=utf-8
"""把 CLUENER 2020 原始数据转成本项目的 mid_data 格式。

原始格式（CLUENER 官方 cluener_public/*.json，一行一条）：
    {"text": "...", "label": {"name": {"叶老桂": [[9, 11]]}, "company": {"浙商银行": [[0, 3]]}}}
    注意 end 是闭区间（text[9:12] == "叶老桂"）。

本项目格式（data/<name>/mid_data/train.json）：
    {"id": 0, "text": "...", "labels": [["T0", "Name", 9, 12, "叶老桂"], ...]}
    注意 end 是开区间（text[9:12] == "叶老桂"）。

划分策略（默认 holdout，避免"用 dev 调参又在 dev 上报结果"）：
    train = 官方 train.json 的 90%
    dev   = 官方 train.json 的 10%（只用于选模型 / 早停）
    test  = 官方 dev.json（1343 条，有标注；官方 test.json 是盲测集，无标注）

用法：
    python _tools/prepare_cluener.py --raw ./_data/cluener --out ./data/cluener
"""
import argparse
import json
import os
import random
import sys

# CLUENER 的 10 个类型，转成首字母大写，方便和论文里的表对上
TYPE_MAP = {
    'address': 'Address',
    'book': 'Book',
    'company': 'Company',
    'game': 'Game',
    'government': 'Government',
    'movie': 'Movie',
    'name': 'Name',
    'organization': 'Organization',
    'position': 'Position',
    'scene': 'Scene',
}


def read_jsonl(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def convert(raw_item, idx):
    """CLUENER 一条 → 本项目一条。返回 (item, 错误说明 or None)。"""
    text = raw_item['text']
    labels = []
    problems = []
    for raw_type, ents in (raw_item.get('label') or {}).items():
        if raw_type not in TYPE_MAP:
            problems.append('未知类型 %s' % raw_type)
            continue
        for ent_text, spans in ents.items():
            for span in spans:
                start, end = int(span[0]), int(span[1]) + 1     # 闭区间 → 开区间
                if text[start:end] != ent_text:
                    problems.append('边界对不上: %r vs %r' % (text[start:end], ent_text))
                    continue
                labels.append(['T0', TYPE_MAP[raw_type], start, end, ent_text])
    labels.sort(key=lambda x: (x[2], x[3]))
    item = {'id': idx, 'text': text, 'labels': labels}
    return item, problems


def stats(items, name):
    n_ent = sum(len(it['labels']) for it in items)
    counter = {}
    for it in items:
        for lab in it['labels']:
            counter[lab[1]] = counter.get(lab[1], 0) + 1
    lens = [len(it['text']) for it in items]
    # 重叠实体（同一 token 只能有一个标签，重叠的在 BIOES 下表示不了）
    overlap = 0
    for it in items:
        occ = []
        for lab in it['labels']:
            s, e = lab[2], lab[3]
            if any(not (e <= s2 or s >= e2) for s2, e2 in occ):
                overlap += 1
            occ.append((s, e))
    print('%-6s 句数 %5d  实体 %5d  重叠 %3d  长度 max %3d / 平均 %.1f'
          % (name, len(items), n_ent, overlap, max(lens), sum(lens) / len(lens)))
    for t in sorted(counter, key=lambda x: -counter[x]):
        print('        %-13s %5d' % (t, counter[t]))
    return counter


def build_ent2id(types):
    """和 ICH 那边一致：{O:0, B-X:1, I-X:2, E-X:3, S-X:4, ...}，顺序跟 labels.json 一致。"""
    ent2id = {'O': 0}
    for t in types:
        ent2id['B-%s' % t] = len(ent2id)
        ent2id['I-%s' % t] = len(ent2id)
        ent2id['E-%s' % t] = len(ent2id)
        ent2id['S-%s' % t] = len(ent2id)
    return ent2id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', default='./_data/cluener', help='cluener_public 解压目录')
    parser.add_argument('--out', default='./data/cluener', help='输出目录')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--dev_ratio', type=float, default=0.1)
    parser.add_argument('--char2radical', default='',
                        help='字→部首字典；默认从 ich_ner 的 mid_data 复制')
    parser.add_argument('--official', action='store_true',
                        help='用官方划分：train=10748, dev=官方 dev, test 也用官方 dev（社区常见做法，'
                             '但 dev 同时用于调参和报结果，不如默认严格）')
    args = parser.parse_args()

    train_raw = read_jsonl(os.path.join(args.raw, 'train.json'))
    dev_raw = read_jsonl(os.path.join(args.raw, 'dev.json'))
    print('原始：train %d 条，dev %d 条' % (len(train_raw), len(dev_raw)))

    mid = os.path.join(args.out, 'mid_data')
    os.makedirs(mid, exist_ok=True)

    bad = 0
    for src, name in ((train_raw, 'train'), (dev_raw, 'dev')):
        for i, it in enumerate(src):
            _, probs = convert(it, i)
            bad += len(probs)
    if bad:
        print('!! 有 %d 处边界/类型问题（已跳过这些实体）' % bad)

    if args.official:
        train_items = [convert(it, i)[0] for i, it in enumerate(train_raw)]
        dev_items = [convert(it, i)[0] for i, it in enumerate(dev_raw)]
        test_items = dev_items          # 官方 test 无标注，只能拿 dev 当 test
        print('!! official 模式：dev 和 test 是同一份，报出来的数偏乐观')
    else:
        rng = random.Random(args.seed)
        order = list(range(len(train_raw)))
        rng.shuffle(order)
        n_dev = int(round(len(order) * args.dev_ratio))
        dev_idx = set(order[:n_dev])
        train_items = [convert(train_raw[i], k)[0]
                       for k, i in enumerate(sorted(set(order[n_dev:])))]
        dev_items = [convert(train_raw[i], k)[0]
                     for k, i in enumerate(sorted(dev_idx))]
        test_items = [convert(it, i)[0] for i, it in enumerate(dev_raw)]

    types = sorted({lab[1] for it in train_items for lab in it['labels']})
    # labels.json 的顺序要稳定：按实体数从多到少，报告里好看一点
    counter = {}
    for it in train_items:
        for lab in it['labels']:
            counter[lab[1]] = counter.get(lab[1], 0) + 1
    types = sorted(types, key=lambda t: -counter.get(t, 0))

    for items, name in ((train_items, 'train'), (dev_items, 'dev'), (test_items, 'test')):
        with open(os.path.join(mid, '%s.json' % name), 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False)

    ent2id = build_ent2id(types)
    with open(os.path.join(mid, 'labels.json'), 'w', encoding='utf-8') as f:
        json.dump(types, f, ensure_ascii=False, indent=2)
    with open(os.path.join(mid, 'nor_ent2id.json'), 'w', encoding='utf-8') as f:
        json.dump(ent2id, f, ensure_ascii=False, indent=2)

    # 字→部首字典（跟数据集无关，直接复用）
    src_c2r = args.char2radical
    if not src_c2r:
        guess = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'pytorch_bert_bilstm_crf_ner-pinyin-radical',
                             'data', 'ich_ner', 'mid_data', 'char2radical.json')
        src_c2r = guess
    if os.path.exists(src_c2r):
        with open(src_c2r, 'r', encoding='utf-8') as f:
            c2r = json.load(f)
        c2r = {k: v for k, v in c2r.items() if k != '_meta'}
        with open(os.path.join(mid, 'char2radical.json'), 'w', encoding='utf-8') as f:
            json.dump(c2r, f, ensure_ascii=False)
        chars = {c for it in train_items + dev_items + test_items for c in it['text']}
        covered = sum(1 for c in chars if c in c2r)
        print('部首字典 %d 字，数据里 %d 字，覆盖 %.2f%%'
              % (len(c2r), len(chars), 100.0 * covered / max(len(chars), 1)))
    else:
        print('!! 没找到 char2radical.json（%s），部首特征会全成 <UNK>' % src_c2r)

    print()
    for items, name in ((train_items, 'train'), (dev_items, 'dev'), (test_items, 'test')):
        stats(items, name)
    print()
    print('类型 %d 个：%s' % (len(types), types))
    print('标签 %d 个（4×%d + O）' % (len(ent2id), len(types)))
    print('输出目录：%s' % os.path.abspath(mid))


if __name__ == '__main__':
    main()