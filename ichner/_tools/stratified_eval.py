# coding=utf-8
"""按"实体复杂度"分层评测，并给出模型间的配对 bootstrap 置信区间。

输入是 main.py 跑测试时落盘的 predictions_test.json：
    [{"index": 0, "text": "...", "gold": [["HeriName","辑里湖丝",0], ...],
      "pred": [["HeriName","辑里湖丝",0], ...]}, ...]
（`--save_predictions` 默认就是 True，正常跑完就有。）

分层口径（四类全报，不挑）：
    1. 长度        1-2 / 3-4 / 5 / >=6 字
    2. 含生僻字     实体文本里有训练集字频 < 阈值的字
    3. 与其他实体重叠 span 相交（BIOES 表示不了，只能强行取一个）
    4. 被更长实体包含 严格嵌套，如"景德镇"⊂"景德镇手工制瓷技艺"
    5. 实体类型     每类单独

指标口径（写进输出表头，避免歧义）：
    对某个分层 S，分别在 gold 侧和 pred 侧用**各自的 span 几何**判定属于 S：
      gold_S = 属于 S 的 gold 实体；pred_S = 属于 S 的预测实体
      tp = |gold_S ∩ pred|（类型 + 起止都相同）
      fn = |gold_S| - tp
      fp = |pred_S \ gold|
    P = tp/(tp+fp)，R = tp/(tp+fn)，F1 = 2PR/(P+R)
    "各自几何"意味着：模型自己产出多少复杂实体，就用它自己的产出算精确率，
    不会把 gold 的复杂度硬套到预测上。

用法：
    python _tools/stratified_eval.py \
        --pred 基线=../.../checkpoints/bert_crf/predictions_test.json \
        --pred 我们的=../.../checkpoints/bert_pinyin_radical_crf/predictions_test.json \
        --train ../.../data/ich_ner/mid_data/train.json \
        --out ./stratified.md
"""
import argparse
import collections
import json
import os
import random

LEN_BUCKETS = [(1, 2), (3, 4), (5, 5), (6, 999)]


def span_of(ent):
    """[type, text, start] -> (type, start, end)"""
    t, txt, s = ent[0], ent[1], int(ent[2])
    return (t, s, s + len(txt))


def load_pred(path):
    with open(path, 'r', encoding='utf-8') as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise SystemExit('%s 不像 predictions_test.json' % path)
    return rows


def train_char_freq(train_path):
    if not train_path or not os.path.exists(train_path):
        return None
    with open(train_path, 'r', encoding='utf-8') as f:
        items = json.load(f)
    return collections.Counter(c for it in items for c in it['text'])


def tag_spans(spans, cf, rare_thr, text):
    """给一组 span 打复杂度标签（只用自己的几何关系）。"""
    tags = []
    for ent in spans:
        t, s, e = ent
        overlap = any(o != ent and not (e <= o[1] or s >= o[2]) for o in spans)
        nested = any(o != ent and o[1] <= s and o[2] >= e and
                     (o[1] < s or o[2] > e) for o in spans)
        rare = bool(cf) and any(cf.get(c, 0) < rare_thr for c in text[s:e])
        tags.append({'len': e - s, 'overlap': overlap, 'nested': nested, 'rare': rare})
    return tags


def annotate(rows, cf, rare_thr):
    out = []
    for row in rows:
        gold = [span_of(e) for e in row['gold']]
        pred = [span_of(e) for e in row['pred']]
        out.append({
            'index': row['index'],
            'text': row['text'],
            'gold': gold,
            'pred': pred,
            'gold_tags': tag_spans(gold, cf, rare_thr, row['text']),
            'pred_tags': tag_spans(pred, cf, rare_thr, row['text']),
        })
    return out


def bucket_name(L):
    for lo, hi in LEN_BUCKETS:
        if lo <= L <= hi:
            if lo == hi:
                return '%d字' % lo
            return '%d-%d字' % (lo, hi) if hi < 999 else '>=6字'
    return 'unknown'


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def select_by(key_fn, key_value):
    def select(tags, ent):
        if key_fn == 'len':
            v = bucket_name(tags['len'])
        elif key_fn == 'rare':
            v = 'has' if tags['rare'] else 'none'
        elif key_fn == 'overlap':
            v = 'yes' if tags['overlap'] else 'no'
        elif key_fn == 'nested':
            v = 'yes' if tags['nested'] else 'no'
        elif key_fn == 'type':
            v = ent[0]
        else:
            v = 'all'
        return v if v == key_value else None
    return select


def stratum_counts(data, key_fn, key_value, select=None):
    select = select or select_by(key_fn, key_value)
    tp = fp = fn = n_gold = 0
    for row in data:
        gold, pred = row['gold'], row['pred']
        gold_set = set(gold)
        pred_set = set(pred)
        for g, tags in zip(gold, row['gold_tags']):
            if select(tags, g) is not None:
                n_gold += 1
                if g in gold_set and g in pred_set:
                    tp += 1
                else:
                    fn += 1
        for p, ptags in zip(pred, row['pred_tags']):
            if p not in gold_set and select(ptags, p) is not None:
                fp += 1
    return tp, fp, fn, n_gold


def bootstrap_delta(a, b, key_fn, key_value, n_iter, rng):
    """配对 bootstrap（句子级重采样）：F1(最后一个模型) - F1(第一个模型)。"""
    sel = select_by(key_fn, key_value)
    n = len(a)
    deltas = []
    for _ in range(n_iter):
        idx = [rng.randrange(n) for _ in range(n)]
        ca = [a[i] for i in idx]
        cb = [b[i] for i in idx]
        _, _, fa = prf(*stratum_counts(ca, key_fn, key_value, sel)[:3])
        _, _, fb = prf(*stratum_counts(cb, key_fn, key_value, sel)[:3])
        deltas.append(fb - fa)
    deltas.sort()
    return deltas[int(0.025 * n_iter)], deltas[int(0.975 * n_iter) - 1], sum(deltas) / len(deltas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', action='append', required=True,
                        help='名字=路径，可给多个；第一个是基线，最后一个是主模型。'
                             '路径里可以写 {seed}，配合 --seeds 使用')
    parser.add_argument('--seeds', nargs='+', type=int, default=None,
                        help='多个 seed 时路径里的 {seed} 会被替换；不给就按单次跑')
    parser.add_argument('--train', default=None, help='mid_data/train.json，算字频用')
    parser.add_argument('--rare_thr', type=int, default=5)
    parser.add_argument('--boot', type=int, default=1000,
                        help='单 seed 模式的 bootstrap 次数；多 seed 模式用 seed 间波动代替')
    parser.add_argument('--seed', type=int, default=2026, help='bootstrap 的随机种子')
    parser.add_argument('--out', default='stratified.md')
    args = parser.parse_args()

    cf = train_char_freq(args.train)
    if cf is None:
        print('!! 没读到训练集，生僻字这一层会跳过')

    seed_list = args.seeds if args.seeds else [None]
    specs = []
    for spec in args.pred:
        if '=' not in spec:
            raise SystemExit('--pred 要写成 名字=路径')
        specs.append(tuple(spec.split('=', 1)))
    names = [n for n, _ in specs]

    # models[seed][name] = 带分层标签的样本列表
    models = {}
    for s in seed_list:
        models[s] = {}
        for name, path in specs:
            real = path.replace('{seed}', str(s)) if s is not None else path
            models[s][name] = annotate(load_pred(real), cf, args.rare_thr)

    # 对齐检查（每个 seed 内部）
    for s in seed_list:
        base = models[s][names[0]]
        for nm in names[1:]:
            if len(models[s][nm]) != len(base):
                raise SystemExit('[seed %s] 条数不一致：%s %d vs %s %d'
                                 % (s, names[0], len(base), nm, len(models[s][nm])))
            for x, y in zip(base, models[s][nm]):
                if x['index'] != y['index'] or x['text'] != y['text']:
                    raise SystemExit('[seed %s] 样本没对齐：index=%s' % (s, x['index']))

    multi = len(seed_list) > 1
    if multi:
        head = ('| 分层 | gold | ' + ' | '.join('%s F1' % n for n in names) + ' | ' +
                ' | '.join('Δ s%s' % s for s in seed_list) + ' | Δ 均值 | 同号 |')
        ncol = 2 + len(names) + len(seed_list) + 2
    else:
        head = '| 分层 | gold | ' + ' | '.join('%s P/R/F1' % n for n in names) + ' |'
        if len(names) > 1:
            head += ' ΔF1(%s-%s) 95%%CI |' % (names[-1], names[0])
            ncol = 2 + len(names) + 1
        else:
            ncol = 2 + len(names)
    sep = '|' + '---|' * ncol
    rng = random.Random(args.seed)

    def f1_of(seed, name, key_fn, value):
        tp, fp, fn, n = stratum_counts(models[seed][name], key_fn, value)
        return prf(tp, fp, fn)[2], n

    def table(title, key_fn, values):
        lines = ['\n### %s\n' % title, head, sep]
        for v in values:
            cells, n_gold = [], 0
            if multi:
                for nm in names:
                    fs = [f1_of(s, nm, key_fn, v)[0] for s in seed_list]
                    n_gold = f1_of(seed_list[0], nm, key_fn, v)[1]
                    m = sum(fs) / len(fs)
                    sd = (sum((x - m) ** 2 for x in fs) / len(fs)) ** 0.5
                    cells.append('%.1f±%.1f%%' % (100 * m, 100 * sd))
                deltas = []
                for s in seed_list:
                    d = (f1_of(s, names[-1], key_fn, v)[0] -
                         f1_of(s, names[0], key_fn, v)[0])
                    deltas.append(d)
                    cells.append('%+.1f' % (100 * d))
                mean_d = sum(deltas) / len(deltas)
                same = all(d > 0 for d in deltas) or all(d < 0 for d in deltas)
                cells.append('%+.2f' % (100 * mean_d))
                cells.append('是' if same else '否')
            else:
                s = seed_list[0]
                for nm in names:
                    tp, fp, fn, n_gold = stratum_counts(models[s][nm], key_fn, v)
                    p, r, f = prf(tp, fp, fn)
                    cells.append('%.1f%% / %.1f%% / **%.1f%%**' % (100 * p, 100 * r, 100 * f))
                if len(names) > 1:
                    lo, hi, mean = bootstrap_delta(models[s][names[0]], models[s][names[-1]],
                                                   key_fn, v, args.boot, rng)
                    cells.append('%+.2f [%+.2f, %+.2f]%s'
                                 % (100 * mean, 100 * lo, 100 * hi,
                                    '*' if (lo > 0 or hi < 0) else ''))
            lines.append('| %s | %d | %s |' % (v, n_gold, ' | '.join(cells)))
        return '\n'.join(lines)

    md = ['# 复杂实体分层评测', '', '模型：%s' % '、'.join(names), '']
    if multi:
        md += ['seed：%s（%d 个）；每格是 mean±std。'
               % ('、'.join(str(s) for s in seed_list), len(seed_list)),
               '`同号` = 三个 seed 的 Δ 方向一致；不一致说明是噪声，别当结论写。',
               '多 seed 模式下不跑 bootstrap，用 seed 间波动当不确定度。']
    else:
        md += ['生僻字 = 训练集字频 < %d；bootstrap %d 次，句子级重采样；CI 不含 0 标 `*`。'
               % (args.rare_thr, args.boot)]
    md += ['指标为实体级 micro P/R/F1，分层判定在 gold 侧和 pred 侧各用各自 span 几何。']

    for nm in names:
        if multi:
            fs = []
            for s in seed_list:
                tp, fp, fn, _ = stratum_counts(models[s][nm], 'all', 'all')
                fs.append(prf(tp, fp, fn)[2])
            m = sum(fs) / len(fs)
            sd = (sum((x - m) ** 2 for x in fs) / len(fs)) ** 0.5
            md.append('\n**%s 整体**：F1 = %.2f ± %.2f%%（%d 个 seed）'
                      % (nm, 100 * m, 100 * sd, len(fs)))
        else:
            tp, fp, fn, n_gold = stratum_counts(models[seed_list[0]][nm], 'all', 'all')
            p, r, f = prf(tp, fp, fn)
            md.append('\n**%s 整体**：P=%.2f%%  R=%.2f%%  F1=%.2f%%（%d 个实体）'
                      % (nm, 100 * p, 100 * r, 100 * f, n_gold))

    md.append(table('按长度', 'len', [bucket_name(lo) for lo, _ in LEN_BUCKETS]))
    if cf:
        md.append(table('按是否含生僻字', 'rare', ['has', 'none']))
    md.append(table('按是否与其他实体重叠', 'overlap', ['yes', 'no']))
    md.append(table('按是否被更长实体包含', 'nested', ['yes', 'no']))
    types = sorted({g[0] for s in seed_list for row in models[s][names[0]] for g in row['gold']})
    md.append(table('按实体类型', 'type', types))

    text = '\n'.join(md) + '\n'
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    print('已写入 %s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()