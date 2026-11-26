# coding=utf-8
"""把字符级 BIO 文件转成 mid_data/*.json（修正版）。

修复的 bug
----------
原 process_ich.py 第 74 行：

    for span in re.finditer(re.escape(ent), text):

它不按标注位置建实体，而是把实体串在句内**所有**出现位置都标一遍。后果：

  1. 同一实体被重复标注（train 多出 427 个实体）；
  2. 短实体被强行塞进长实体内部，产生**不存在的嵌套**；
  3. 短实体与长实体共享起始位置，产生**不存在的重叠**。

实测：原始 BIO 中重叠 = 0、嵌套 = 0（单标签格式下不可能有），
而旧 JSON 中有 2,058 个重叠、1,041 个嵌套，全部是上式造成的。

本例：
    自宋代起，宋锦便取代了……
    BIO   : 宋代[5,7)  宋锦[9,11)  ……
    旧JSON: 宋[5,6) ⊂ 宋代  → 假嵌套
            宋[9,10) ∩ 宋锦 → 假重叠
    （因为句尾另有一个「宋」被标为 Time，finditer 把整句的「宋」全匹配了）

本脚本按字符下标累积 span，位置就是标注位置，不做任何字符串重匹配。

用法
----
    python process_ich_fixed.py --raw <raw_data目录> --out <mid_data目录>
"""
import argparse
import collections
import io
import json
import os


def read_bio(path):
    """读取字符级 BIO，空行为句界。返回 [[(char, tag), ...], ...]。"""
    sents, cur = [], []
    for line in io.open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if not line.strip():
            if cur:
                sents.append(cur)
                cur = []
            continue
        parts = line.replace('\t', ' ').split()
        if len(parts) >= 2:
            cur.append((parts[0], parts[-1]))
    if cur:
        sents.append(cur)
    return sents


def spans_of(sent):
    """BIO -> [(type, start, end, text)]，end 为开区间。位置即字符下标。"""
    out, start, cur_type = [], None, None
    for i, (_, tag) in enumerate(sent):
        if tag.startswith('B-'):
            if start is not None:
                out.append((cur_type, start, i))
            start, cur_type = i, tag[2:]
        elif tag.startswith('I-'):
            if start is None or tag[2:] != cur_type:
                if start is not None:
                    out.append((cur_type, start, i))
                start, cur_type = i, tag[2:]
        else:
            if start is not None:
                out.append((cur_type, start, i))
                start, cur_type = None, None
    if start is not None:
        out.append((cur_type, start, len(sent)))
    return out


def convert(raw_dir, out_dir, splits=('train', 'dev', 'test')):
    os.makedirs(out_dir, exist_ok=True)
    labels = set()
    report = {}
    for split in splits:
        src = os.path.join(raw_dir, split + '.txt')
        if not os.path.exists(src):
            continue
        sents = read_bio(src)
        items = []
        n_ent = 0
        for idx, sent in enumerate(sents):
            text = ''.join(c for c, _ in sent)
            labs = []
            for k, (ty, a, b) in enumerate(spans_of(sent)):
                labels.add(ty)
                labs.append(['T%d' % k, ty, a, b, text[a:b]])
                n_ent += 1
            items.append({'id': idx, 'text': text, 'labels': labs})
        with io.open(os.path.join(out_dir, split + '.json'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(items, ensure_ascii=False))
        report[split] = (len(items), n_ent)

    with io.open(os.path.join(out_dir, 'labels.json'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(sorted(labels), ensure_ascii=False))

    # 与旧版一致的 BIOES 标签表：O + 每类 B/I/E/S
    tmp = ['O']
    for lab in sorted(labels):
        tmp += ['B-' + lab, 'I-' + lab, 'E-' + lab, 'S-' + lab]
    ent2id = {k: v for v, k in enumerate(tmp)}
    with io.open(os.path.join(out_dir, 'nor_ent2id.json'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(ent2id, ensure_ascii=False))

    return report, sorted(labels)


def verify(out_dir, splits=('train', 'dev', 'test')):
    """统计 JSON 里的重叠与嵌套，正常应恒为 0。"""
    lines = ['| 划分 | 句数 | 实体 | 重叠 | 嵌套 | 位置自洽 |', '|---|---|---|---|---|---|']
    for split in splits:
        p = os.path.join(out_dir, split + '.json')
        if not os.path.exists(p):
            continue
        items = json.load(io.open(p, encoding='utf-8'))
        n_ov = n_ne = bad = 0
        for it in items:
            sp = [(l[1], int(l[2]), int(l[3])) for l in it['labels']]
            for l in it['labels']:
                if it['text'][int(l[2]):int(l[3])] != l[4]:
                    bad += 1
            for i, a in enumerate(sp):
                if any(j != i and not (a[2] <= b[1] or a[1] >= b[2])
                       for j, b in enumerate(sp)):
                    n_ov += 1
                if any(j != i and b[1] <= a[1] and b[2] >= a[2]
                       and (b[1] < a[1] or b[2] > a[2]) for j, b in enumerate(sp)):
                    n_ne += 1
        lines.append('| %s | %d | %d | **%d** | **%d** | %d 处错误 |'
                     % (split, len(items), sum(len(x['labels']) for x in items),
                        n_ov, n_ne, bad))
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=r'pytorch_bert_bilstm_crf_ner-bert\data\ich_ner\raw_data')
    ap.add_argument('--out', default=r'_fixed_mid_data')
    args = ap.parse_args()
    rep, labs = convert(args.raw, args.out)
    print('已写入', args.out)
    for k, (n, m) in rep.items():
        print('  %-6s 句 %5d  实体 %6d' % (k, n, m))
    print('  标签 %d 类: %s' % (len(labs), labs))
    print()
    print(verify(args.out))