# coding=utf-8
"""生僻字 / 未登录字的类型分布与分层 F1。

口径与 _tools/stratified_eval.py 一致：
    字频  = 训练集（mid_data/train.json）全文字符频次
    生僻字 = 字频 < --rare_thr（默认 5）
    未登录字 = 字频 == 0（训练集里从未出现）

实体格式与 predictions_test.json 一致：[type, text, start]，end = start + len(text)。

输出五块：
    ① 按实体类型的生僻字 / 未登录字分布
    ② 生僻字符明细（含未登录标记）
    ③ 三档分层：含未登录字 / 仅低频字 / 正常，各模型 F1
    ④ 各类型内「含生僻字 / 不含」的 F1
    ⑤ 数据驱动的结论（不含任何预设判断）

用法（在 ~/new_model 下执行）：
    python _tools/rare_char_stats.py \
      --pred 门控=pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_123/bert_pinyin_radical_crf/predictions_test.json \
      --pred GP=GlobalPointer_pytorch-main/GlobalPointer_pytorch-main/outputs/ich_ner/seed_123/predictions_test.json \
      --pred 基线=pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_123/bert_crf/predictions_test.json \
      --train pytorch_bert_bilstm_crf_ner-pinyin-radical/data/ich_ner/mid_data/train.json \
      --out rare_char_types.md
"""
import argparse
import collections
import json
import os
import sys

# 密度排名时，实体数太少的类型会被一两个样本带偏，低于这个数不参与排名
MIN_N_FOR_DENSITY = 30


def load_json(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


def train_char_freq(path):
    items = load_json(path)
    counter = collections.Counter()
    for it in items:
        counter.update(it['text'])
    return counter


def entity_text(ent):
    """[type, text, start] -> text"""
    return ent[1]


def span_key(ent):
    t, txt, s = ent[0], ent[1], int(ent[2])
    return (t, s, s + len(txt))


def span_set(ents):
    return set(span_key(e) for e in ents)


def level_of(name, cf, rare_thr):
    """三档：unseen（含未登录字）> low（含低频字）> normal"""
    freqs = [cf.get(c, 0) for c in name]
    if any(f == 0 for f in freqs):
        return 'unseen'
    if any(f < rare_thr for f in freqs):
        return 'low'
    return 'normal'


def f1_of(tp, n_pred, n_gold):
    if n_gold == 0 or n_pred == 0:
        return None
    p = tp / n_pred
    r = tp / n_gold
    if p + r == 0:
        return None
    return 2 * p * r / (p + r), p, r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', action='append', default=[], metavar='名字=路径',
                        help='可重复；第一个用来统计 gold 分布，全部用来算 F1')
    parser.add_argument('--train', required=True, help='mid_data/train.json，算字频用')
    parser.add_argument('--rare_thr', type=int, default=5)
    parser.add_argument('--top_chars', type=int, default=30)
    parser.add_argument('--out', default=None, help='写到这个 markdown 文件；不写就只打印')
    args = parser.parse_args()

    if not args.pred:
        print('至少要给一个 --pred 名字=路径')
        return 1

    preds = []
    for item in args.pred:
        if '=' not in item:
            print('--pred 格式应为 名字=路径，收到：%s' % item)
            return 1
        name, path = item.split('=', 1)
        if not os.path.exists(path):
            print('找不到文件：%s' % path)
            return 1
        preds.append((name, load_json(path)))

    cf = train_char_freq(args.train)
    thr = args.rare_thr
    rows = preds[0][1]

    # ---------- ① 按类型的分布 ----------
    per_type = collections.defaultdict(lambda: {'n': 0, 'rare': 0, 'unseen': 0})
    total = total_rare = total_unseen = 0
    for row in rows:
        for ent in row['gold']:
            name = entity_text(ent)
            typ = ent[0]
            lvl = level_of(name, cf, thr)
            per_type[typ]['n'] += 1
            total += 1
            if lvl != 'normal':
                per_type[typ]['rare'] += 1
                total_rare += 1
            if lvl == 'unseen':
                per_type[typ]['unseen'] += 1
                total_unseen += 1

    md = ['# 生僻字 / 未登录字的类型分布', '']
    md.append('字频来自训练集；生僻字 = 字频 < %d，未登录字 = 字频为 0。' % thr)
    md.append('')
    md.append('总实体 **%d** 个：含生僻字 **%d（%.1f%%）**，其中含未登录字 **%d（%.1f%%）**。'
              % (total, total_rare, 100.0 * total_rare / max(total, 1),
                 total_unseen, 100.0 * total_unseen / max(total, 1)))
    md.append('')
    md.append('| 实体类型 | 实体数 | 含生僻字 | 占该类型 | 含未登录字 | 占该类型 | 占全部生僻字 |')
    md.append('|---|---|---|---|---|---|---|')
    order = sorted(per_type.items(), key=lambda kv: -kv[1]['rare'])
    for typ, d in order:
        md.append('| %s | %d | %d | %.1f%% | %d | %.1f%% | %.1f%% |'
                  % (typ, d['n'], d['rare'],
                     100.0 * d['rare'] / d['n'] if d['n'] else 0.0,
                     d['unseen'],
                     100.0 * d['unseen'] / d['n'] if d['n'] else 0.0,
                     100.0 * d['rare'] / total_rare if total_rare else 0.0))
    md.append('| **合计** | **%d** | **%d** | **%.1f%%** | **%d** | **%.1f%%** | **100%%** |'
              % (total, total_rare, 100.0 * total_rare / max(total, 1),
                 total_unseen, 100.0 * total_unseen / max(total, 1)))

    # ---------- ② 字符明细 ----------
    char_rows = collections.defaultdict(lambda: {'ents': 0, 'types': collections.Counter()})
    for row in rows:
        for ent in row['gold']:
            name = entity_text(ent)
            if level_of(name, cf, thr) == 'normal':
                continue
            for c in set(name):
                if cf.get(c, 0) < thr:
                    char_rows[c]['ents'] += 1
                    char_rows[c]['types'][ent[0]] += 1

    md.append('')
    md.append('## 生僻字符明细（前 %d 个，字频 0 即为未登录字）' % args.top_chars)
    md.append('')
    md.append('| 字符 | 字频 | 出现在实体数 | 未登录 | 主要类型 |')
    md.append('|---|---|---|---|---|')
    for c, d in sorted(char_rows.items(),
                       key=lambda kv: (kv[1]['ents'], kv[0]), reverse=True)[:args.top_chars]:
        main_type = d['types'].most_common(1)[0][0] if d['types'] else '—'
        md.append('| %s | %d | %d | %s | %s |'
                  % (c, cf.get(c, 0), d['ents'], '是' if cf.get(c, 0) == 0 else '', main_type))

    # ---------- ③ 三档分层 F1 ----------
    LEVEL_LABEL = [('unseen', '含未登录字', total_unseen),
                   ('low', '仅含低频字', total_rare - total_unseen),
                   ('normal', '正常', total - total_rare)]
    md.append('')
    md.append('## 三档分层：各模型 F1')
    md.append('')
    md.append('| 模型 | 分层 | 实体数 | F1 | P | R |')
    md.append('|---|---|---|---|---|---|')
    for name, data in preds:
        buckets = collections.defaultdict(lambda: [0, 0, 0])   # level -> [tp, n_gold, n_pred]
        for row in data:
            gold = span_set(row['gold'])
            pred = span_set(row['pred'])
            gold_level = {}
            for ent in row['gold']:
                gold_level[span_key(ent)] = level_of(entity_text(ent), cf, thr)
            for sp in gold:
                lvl = gold_level[sp]
                buckets[lvl][1] += 1
                if sp in pred:
                    buckets[lvl][0] += 1
            for sp in pred:
                lvl = gold_level.get(sp)
                if lvl is None:
                    text = row.get('text') or ''
                    lvl = level_of(text[sp[1]:sp[2]], cf, thr)
                buckets[lvl][2] += 1
        for key, label, _n in LEVEL_LABEL:
            tp, ng, npred = buckets.get(key, (0, 0, 0))
            res = f1_of(tp, npred, ng)
            if res is None:
                md.append('| %s | %s | %d | — | — | — |' % (name, label, ng))
            else:
                f1, p, r = res
                md.append('| %s | %s | %d | %.2f%% | %.2f%% | %.2f%% |'
                          % (name, label, ng, 100 * f1, 100 * p, 100 * r))

    # ---------- ④ 类型 × 生僻字 ----------
    for name, data in preds:
        buckets = collections.defaultdict(lambda: [0, 0, 0])
        for row in data:
            gold = span_set(row['gold'])
            pred = span_set(row['pred'])
            gold_info = {}
            for ent in row['gold']:
                gold_info[span_key(ent)] = (ent[0], level_of(entity_text(ent), cf, thr) != 'normal')
            for sp in gold:
                key = gold_info[sp]
                buckets[key][1] += 1
                if sp in pred:
                    buckets[key][0] += 1
            for sp in pred:
                key = gold_info.get(sp)
                if key is None:
                    text = row.get('text') or ''
                    key = (sp[0], level_of(text[sp[1]:sp[2]], cf, thr) != 'normal')
                buckets[key][2] += 1

        md.append('')
        md.append('## %s：各类型内「含生僻字 / 不含」的 F1' % name)
        md.append('')
        md.append('| 实体类型 | 分层 | 实体数 | F1 | P | R |')
        md.append('|---|---|---|---|---|---|')
        for typ in [t for t, _ in order]:
            for flag, label in ((True, '含生僻字'), (False, '不含')):
                tp, ng, npred = buckets.get((typ, flag), (0, 0, 0))
                res = f1_of(tp, npred, ng)
                if res is None:
                    md.append('| %s | %s | %d | — | — | — |' % (typ, label, ng))
                else:
                    f1, p, r = res
                    md.append('| %s | %s | %d | %.2f%% | %.2f%% | %.2f%% |'
                              % (typ, label, ng, 100 * f1, 100 * p, 100 * r))

    # ---------- ⑤ 结论（全部由数据算出，不含预设判断） ----------
    md.append('')
    md.append('## 结论（由数据自动生成）')
    md.append('')
    top2 = order[:2]
    top2_n = sum(d['rare'] for _t, d in top2)
    md.append('- 生僻字实体 %d 个（%.1f%%），其中含训练集未出现字符的 %d 个（%.1f%%）。'
              % (total_rare, 100.0 * total_rare / max(total, 1),
                 total_unseen, 100.0 * total_unseen / max(total, 1)))

    dens = [(t, d) for t, d in order if d['n'] >= MIN_N_FOR_DENSITY]
    if dens:
        dens.sort(key=lambda kv: -kv[1]['rare'] / kv[1]['n'])
        t0, d0 = dens[0]
        avg = 100.0 * total_rare / max(total, 1)
        r0 = 100.0 * d0['rare'] / d0['n']
        md.append('- 按密度（占该类型比例），%s 最高：%d 个实体中 %d 个含生僻字（%.1f%%），'
                  '为总体水平 %.1f%% 的 %.1f 倍。'
                  % (t0, d0['n'], d0['rare'], r0, avg, r0 / avg if avg else 0))
    if len(top2) >= 2:
        md.append('- 按数量，%s（%d）与 %s（%d）合计 %d 个，占全部生僻字实体的 %.1f%%。'
                  % (top2[0][0], top2[0][1]['rare'], top2[1][0], top2[1][1]['rare'],
                     top2_n, 100.0 * top2_n / max(total_rare, 1)))

    if len(preds) >= 2:
        unseen_f1 = {}
        for name, data in preds:
            tp = ng = npred = 0
            for row in data:
                gold = span_set(row['gold'])
                pred = span_set(row['pred'])
                gl = {span_key(e): level_of(entity_text(e), cf, thr) for e in row['gold']}
                for sp in gold:
                    if gl[sp] == 'unseen':
                        ng += 1
                        if sp in pred:
                            tp += 1
                for sp in pred:
                    lvl = gl.get(sp)
                    if lvl is None:
                        text = row.get('text') or ''
                        lvl = level_of(text[sp[1]:sp[2]], cf, thr)
                    if lvl == 'unseen':
                        npred += 1
            res = f1_of(tp, npred, ng)
            if res:
                unseen_f1[name] = 100 * res[0]
        if unseen_f1:
            best = max(unseen_f1.items(), key=lambda kv: kv[1])
            worst = min(unseen_f1.items(), key=lambda kv: kv[1])
            if best[1] - worst[1] < 0.005:
                md.append('- 在含未登录字的 %d 个实体上：各模型均为 %.2f%%。'
                          % (total_unseen, best[1]))
            else:
                md.append('- 在含未登录字的 %d 个实体上：%s，最高 %s（%.2f%%），最低 %s（%.2f%%），相差 %.2f 分。'
                          % (total_unseen,
                             '，'.join('%s %.2f%%' % (k, v) for k, v in unseen_f1.items()),
                             best[0], best[1], worst[0], worst[1], best[1] - worst[1]))

    text = '\n'.join(md)
    print(text)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
        print('\n已写入 %s' % args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())