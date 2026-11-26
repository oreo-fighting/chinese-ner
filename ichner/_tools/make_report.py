# coding=utf-8
"""一条命令生成论文用的结果汇总文档（all_seeds_results.md）。

汇总内容：
    ① 主表：六个模型 × 多个 seed 的 F1 + mean±std
    ② 配对检验：本文方法 vs 各基线，GP vs 本文方法（配对 t + 95%CI + 同号）
    ③ 分层表：长度 / 生僻字 / 重叠 / 嵌套 / 类型，四个模型的均值，
       以及「本文−基线」「本文−GP」的逐 seed 差与同号标记
    ④ 稀有度三档：含未登录字 / 仅含低频字 / 正常
    ⑤ 结论要点：把上面几个关键数字自动摘出来

口径与 _tools/stratified_eval.py 完全一致（直接 import 它的
span_of / tag_spans / bucket_name / prf / stratum_counts）。

用法（在 ~/new_model 下）：
    python _tools/make_report.py \
        --train pytorch_bert_bilstm_crf_ner-pinyin-radical/data/ich_ner/mid_data/train.json \
        --seeds 123 456 789 \
        --out all_seeds_results.md
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import stratified_eval as se  # noqa: E402  复用分层口径

GP_DIR = os.path.join('GlobalPointer_pytorch-main', 'GlobalPointer_pytorch-main')

# (显示名, 目录, checkpoint 名, 类型)
MODELS = [
    ('BERT + CRF（基线）', 'pytorch_bert_bilstm_crf_ner-bert', 'bert_crf', 'crf'),
    ('BERT + BiLSTM + CRF', 'pytorch_bert_bilstm_crf_ner-main', 'bert_bilstm_crf', 'crf'),
    ('BERT + 拼音 + CRF', 'pytorch_bert_bilstm_crf_ner-pinyin', 'bert_pinyin_crf', 'crf'),
    ('BERT + 部首 + CRF', 'pytorch_bert_bilstm_crf_ner-radical', 'bert_radical_crf', 'crf'),
    ('本文方法（拼音+部首+门控）', 'pytorch_bert_bilstm_crf_ner-pinyin-radical',
     'bert_pinyin_radical_crf', 'crf'),
    ('GlobalPointer（span 解码）', GP_DIR, None, 'gp'),
]

BASE = 0        # 基线在下标
OURS = 4        # 本文方法
GP = 5          # GlobalPointer
STRAT = [BASE, 3, OURS, GP]      # 分层表只列这四个，省时间

T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


def metrics_path(model, seed):
    _name, d, ck, kind = model
    if kind == 'gp':
        return os.path.join(d, 'outputs', 'ich_ner', 'seed_%d' % seed, 'metrics_test.json')
    return os.path.join(d, 'checkpoints', 'seed_%d' % seed, ck, 'metrics_test.json')


def pred_path(model, seed):
    _name, d, ck, kind = model
    if kind == 'gp':
        return os.path.join(d, 'outputs', 'ich_ner', 'seed_%d' % seed, 'predictions_test.json')
    return os.path.join(d, 'checkpoints', 'seed_%d' % seed, ck, 'predictions_test.json')


def mean_std(vals):
    n = len(vals)
    if n == 0:
        return None, None
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, var ** 0.5


def paired(diffs):
    """返回 (均值, 95%CI 半宽, t, 自由度, 是否同号)"""
    n = len(diffs)
    if n < 2:
        return (diffs[0] if diffs else None), None, None, 0, True
    m, sd = mean_std(diffs)
    half = T_CRIT.get(n - 1, 4.303) * sd / (n ** 0.5)
    t = m / (sd / (n ** 0.5)) if sd > 0 else float('inf')
    same = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
    return m, half, t, n - 1, same


def f(x, nd=2):
    return '—' if x is None else ('%.*f' % (nd, x))


# --------------------------------------------------------------------------- #
# 在 stratified_eval 的 tag_spans 之上补一个 level（三档稀有度）
# --------------------------------------------------------------------------- #
def level_of(text, cf, thr):
    freqs = [cf.get(c, 0) for c in text]
    if any(v == 0 for v in freqs):
        return 'unseen'
    if any(v < thr for v in freqs):
        return 'low'
    return 'normal'


def annotate(rows, cf, thr):
    out = se.annotate(rows, cf, thr)
    for row in out:
        text = row['text']
        for sp, tag in zip(row['gold'], row['gold_tags']):
            tag['level'] = level_of(text[sp[1]:sp[2]], cf, thr)
        for sp, tag in zip(row['pred'], row['pred_tags']):
            tag['level'] = level_of(text[sp[1]:sp[2]], cf, thr)
    return out


def sel_level(value):
    def select(tags, ent):
        return value if tags.get('level') == value else None
    return select


def bucket_f1(data, key, value, select=None):
    tp, fp, fn, n_gold = se.stratum_counts(data, key, value, select)
    if n_gold == 0:
        return None, 0
    return se.prf(tp, fp, fn)[2], n_gold


def gold_count(data, key, value, select=None):
    """gold 侧的分层样本数。与模型无关，取任何一个模型的数据算都一样。"""
    sel = select or se.select_by(key, value)
    n = 0
    for row in data:
        for g, tags in zip(row['gold'], row['gold_tags']):
            if sel(tags, g) is not None:
                n += 1
    return n


def same_sign(diffs):
    """多个 seed 的差方向是否一致；全为 0 时返回 '—'。"""
    if not diffs:
        return '—'
    if all(abs(d) < 1e-9 for d in diffs):
        return '—'
    return '是' if (all(d > 0 for d in diffs) or all(d < 0 for d in diffs)) else '否'


# --------------------------------------------------------------------------- #
# ① 主表
# --------------------------------------------------------------------------- #
def section_main(md, seeds, metrics):
    md.append('## 1. 主表（test）')
    md.append('')
    md.append('| 模型 | ' + ' | '.join('s%d' % s for s in seeds) + ' | 均值 ± 标准差 | 极差 |')
    md.append('|---' * (len(seeds) + 3) + '|')
    for mi, model in enumerate(MODELS):
        name = model[0]
        cells, vals = [], []
        for s in seeds:
            m = metrics.get((mi, s))
            if m and m.get('f1') is not None:
                cells.append('%.2f' % (m['f1'] * 100))
                vals.append(m['f1'] * 100)
            else:
                cells.append('—')
        if len(vals) >= 2:
            mu, sd = mean_std(vals)
            summ = '**%.2f ± %.2f**' % (mu, sd)
            spread = '%.2f' % (max(vals) - min(vals))
        elif vals:
            summ, spread = '%.2f (n=1)' % vals[0], '—'
        else:
            summ, spread = '—', '—'
        md.append('| %s | %s | %s | %s |' % (name, ' | '.join(cells), summ, spread))
    md.append('')
    md.append('注：数值为实体级 micro F1（%）。GlobalPointer 无句级全对指标。')


# --------------------------------------------------------------------------- #
# ② 配对检验
# --------------------------------------------------------------------------- #
def section_paired(md, seeds, metrics):
    md.append('')
    md.append('## 2. 配对检验（同一 seed 相减，消掉数据划分的随机性）')
    md.append('')
    md.append('| 对比 | ' + ' | '.join('s%d' % s for s in seeds) + ' | 均值 | 95%CI | p 约 | 同号 |')
    md.append('|---' * (len(seeds) + 5) + '|')

    pairs = [
        (OURS, BASE, '本文 − BERT+CRF'),
        (OURS, 3, '本文 − BERT+部首'),
        (OURS, 1, '本文 − BERT+BiLSTM'),
        (OURS, 2, '本文 − BERT+拼音'),
        (GP, OURS, 'GP − 本文'),
        (GP, BASE, 'GP − BERT+CRF'),
    ]
    for a, b, label in pairs:
        diffs, cells = [], []
        for s in seeds:
            ma, mb = metrics.get((a, s)), metrics.get((b, s))
            if ma and mb and ma.get('f1') is not None and mb.get('f1') is not None:
                d = (ma['f1'] - mb['f1']) * 100
                diffs.append(d)
                cells.append('%+.2f' % d)
            else:
                cells.append('—')
        if not diffs:
            continue
        m, half, t, df, same = paired(diffs)
        if half is None:
            ci, p = '样本不足', '—'
        else:
            ci = '[%+.2f, %+.2f]' % (m - half, m + half)
            p = ('<0.001' if t == float('inf') else '%.3f' % _p_value(t, df))
        star = ' \\*' if half is not None and (m - half) * (m + half) > 0 else ''
        md.append('| %s | %s | **%+.2f** | %s%s | %s | %s |'
                  % (label, ' | '.join(cells), m, ci, star, p, '是' if same else '否'))
    md.append('')
    md.append('注：\\* 表示 95%CI 不含 0；p 为配对 t 检验（自由度 = seed 数 − 1）。')


def _p_value(t, df):
    """双侧 p 值。df=1/2 用闭式解，其余用数值积分近似。"""
    if df <= 0:
        return 1.0
    if t == float('inf'):
        return 0.0
    t = abs(t)
    if df == 1:
        return 1.0 - 2.0 / 3.141592653589793 * _atan(t)
    if df == 2:
        return 1.0 - t / (2.0 + t * t) ** 0.5
    import math
    c = math.exp(_lgamma((df + 1) / 2.0) - _lgamma(df / 2.0)) / math.sqrt(df * math.pi)
    steps, hi, total = 2000, t + 60.0, 0.0
    h = (hi - t) / steps
    for i in range(steps + 1):
        x = t + i * h
        w = 1 if i in (0, steps) else (4 if i % 2 else 2)
        total += w * c * (1 + x * x / df) ** (-(df + 1) / 2.0)
    return 2.0 * total * h / 3.0


def _atan(x):
    import math
    return math.atan(x)


def _lgamma(x):
    import math
    return math.lgamma(x)


# --------------------------------------------------------------------------- #
# ③ 分层表
# --------------------------------------------------------------------------- #
def section_strata(md, seeds, strata, cf, thr):
    groups = [
        ('3.1 按实体长度', 'len', ['1-2字', '3-4字', '5字', '>=6字'],
         {'1-2字': '1-2字', '3-4字': '3-4字', '5字': '5字', '>=6字': '>=6字'}),
        ('3.2 按是否含生僻字', 'rare', ['has', 'none'],
         {'has': '含生僻字', 'none': '不含'}),
        ('3.3 按是否与其他实体重叠', 'overlap', ['yes', 'no'],
         {'yes': '重叠', 'no': '不重叠'}),
        ('3.4 按是否被更长实体包含', 'nested', ['yes', 'no'],
         {'yes': '嵌套', 'no': '不嵌套'}),
    ]

    # 类型按 gold 出现次数排序
    type_counts = collections.Counter()
    for s in seeds:
        for mi in STRAT:
            data = strata.get((mi, s))
            if not data:
                continue
            for row in data:
                for sp in row['gold']:
                    type_counts[sp[0]] += 1
    types = [t for t, _ in type_counts.most_common()]
    groups.append(('3.5 按实体类型', 'type', types, {t: t for t in types}))

    md.append('')
    md.append('## 3. 复杂实体分层')
    md.append('')
    md.append('指标为实体级 micro F1（%）；每格是各 seed 的均值。'
              '「同号」= 逐 seed 的差方向一致。')

    for title, key, values, labels in groups:
        md.append('')
        md.append('### ' + title)
        md.append('')
        md.append('| 分层 | n | 基线 | 部首 | 本文 | GP | 本文−基线 | 同号 | 本文−GP | 同号 |')
        md.append('|---' * 10 + '|')
        ref = None
        for mi in STRAT:
            for s in seeds:
                if strata.get((mi, s)):
                    ref = strata[(mi, s)]
                    break
            if ref:
                break
        for v in values:
            n_gold = gold_count(ref, key, v) if ref else 0
            row_cells = []
            for mi in STRAT:
                vals = []
                for s in seeds:
                    data = strata.get((mi, s))
                    if not data:
                        continue
                    f1v, _n = bucket_f1(data, key, v)
                    if f1v is not None:
                        vals.append(f1v * 100)
                mu, _sd = mean_std(vals)
                row_cells.append(f(mu))
            for a, b in ((OURS, BASE), (OURS, GP)):
                diffs = []
                for s in seeds:
                    da, db = strata.get((a, s)), strata.get((b, s))
                    if not da or not db:
                        continue
                    fa, _ = bucket_f1(da, key, v)
                    fb, _ = bucket_f1(db, key, v)
                    if fa is not None and fb is not None:
                        diffs.append((fa - fb) * 100)
                if diffs:
                    m, _sd = mean_std(diffs)
                    row_cells.extend(['%+.2f' % m, same_sign(diffs)])
                else:
                    row_cells.extend(['—', '—'])
            md.append('| %s | %d | %s |' % (labels.get(v, v), n_gold, ' | '.join(row_cells)))


# --------------------------------------------------------------------------- #
# ④ 稀有度三档
# --------------------------------------------------------------------------- #
def section_rarity(md, seeds, strata):
    md.append('')
    md.append('## 4. 按字符稀有度分三档')
    md.append('')
    md.append('| 分层 | n | 基线 | 部首 | 本文 | GP | 本文−基线 | 同号 | 本文−GP | 同号 |')
    md.append('|---' * 10 + '|')
    levels = [('unseen', '含未登录字（字频 0）'), ('low', '仅含低频字（字频 1-4）'),
              ('normal', '正常（字频 ≥5）')]
    for lv, label in levels:
        cells = []
        ref = None
        for mi in STRAT:
            for s in seeds:
                if strata.get((mi, s)):
                    ref = strata[(mi, s)]
                    break
            if ref:
                break
        n_gold = gold_count(ref, 'level', lv, sel_level(lv)) if ref else 0
        for mi in STRAT:
            vals = []
            for s in seeds:
                data = strata.get((mi, s))
                if not data:
                    continue
                f1v, _n = bucket_f1(data, 'level', lv, sel_level(lv))
                if f1v is not None:
                    vals.append(f1v * 100)
            mu, _ = mean_std(vals)
            cells.append(f(mu))
        for a, b in ((OURS, BASE), (OURS, GP)):
            diffs = []
            for s in seeds:
                da, db = strata.get((a, s)), strata.get((b, s))
                if not da or not db:
                    continue
                fa, _ = bucket_f1(da, 'level', lv, sel_level(lv))
                fb, _ = bucket_f1(db, 'level', lv, sel_level(lv))
                if fa is not None and fb is not None:
                    diffs.append((fa - fb) * 100)
            if diffs:
                m, _ = mean_std(diffs)
                cells.extend(['%+.2f' % m, same_sign(diffs)])
            else:
                cells.extend(['—', '—'])
        md.append('| %s | %d | %s |' % (label, n_gold, ' | '.join(cells)))


# --------------------------------------------------------------------------- #
# ⑤ 结论要点
# --------------------------------------------------------------------------- #
def section_summary(md, seeds, metrics, strata):
    md.append('')
    md.append('## 5. 结论要点（自动摘取）')
    md.append('')
    f1s = {}
    for mi, model in enumerate(MODELS):
        vals = [metrics[(mi, s)]['f1'] * 100 for s in seeds
                if (mi, s) in metrics and metrics[(mi, s)].get('f1') is not None]
        if vals:
            f1s[mi] = mean_std(vals)

    order = sorted(f1s.items(), key=lambda kv: -kv[1][0])
    md.append('- 主表排序：' + ' > '.join(
        '%s %.2f' % (MODELS[mi][0], mu) for mi, (mu, _sd) in order))
    if OURS in f1s and BASE in f1s:
        md.append('- 本文方法 %.2f ± %.2f，相对 BERT+CRF 提升 **%+.2f**。'
                  % (f1s[OURS][0], f1s[OURS][1], f1s[OURS][0] - f1s[BASE][0]))
    if GP in f1s and OURS in f1s:
        md.append('- 与 GP 的差为 %+.2f（GP %.2f ± %.2f）。'
                  % (f1s[GP][0] - f1s[OURS][0], f1s[GP][0], f1s[GP][1]))

    def delta(a, b, key, value, select=None):
        diffs = []
        for s in seeds:
            da, db = strata.get((a, s)), strata.get((b, s))
            if not da or not db:
                continue
            fa, _ = bucket_f1(da, key, value, select)
            fb, _ = bucket_f1(db, key, value, select)
            if fa is not None and fb is not None:
                diffs.append((fa - fb) * 100)
        if not diffs:
            return None, None
        m, _ = mean_std(diffs)
        return m, same_sign(diffs)

    for lv, label in (('unseen', '含未登录字'), ('low', '仅含低频字'), ('normal', '正常')):
        a, sa = delta(OURS, GP, 'level', lv, sel_level(lv))
        b, sb = delta(OURS, BASE, 'level', lv, sel_level(lv))
        if a is not None:
            md.append('- %s：本文 − GP **%+.2f**（同号 %s），本文 − 基线 %+.2f（同号 %s）。'
                      % (label, a, '是' if sa else '否', b, '是' if sb else '否'))

    for key, val, label in (('overlap', 'yes', '重叠实体'), ('nested', 'yes', '嵌套实体')):
        a, sa = delta(GP, OURS, key, val)
        if a is not None:
            md.append('- %s：GP − 本文 **%+.2f**（同号 %s）。' % (label, a, '是' if sa else '否'))


# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[123, 456, 789])
    parser.add_argument('--train', required=True, help='mid_data/train.json')
    parser.add_argument('--rare_thr', type=int, default=5)
    parser.add_argument('--out', default='all_seeds_results.md')
    args = parser.parse_args()

    os.chdir(ROOT)

    cf = se.train_char_freq(args.train)
    if not cf:
        print('读不到训练集，生僻字相关分层会为空：%s' % args.train)
        cf = collections.Counter()

    # ① 指标
    metrics = {}
    for mi, model in enumerate(MODELS):
        for s in args.seeds:
            m = load_json(metrics_path(model, s))
            if m:
                metrics[(mi, s)] = m

    # ② 预测（只加载分层要用的四个模型）
    strata = {}
    for mi in STRAT:
        for s in args.seeds:
            rows = load_json(pred_path(MODELS[mi], s))
            if rows:
                strata[(mi, s)] = annotate(rows, cf, args.rare_thr)
                print('[ok] %s seed=%d %d 句' % (MODELS[mi][0], s, len(rows)))
            else:
                print('[skip] 没有预测：%s seed=%d' % (MODELS[mi][0], s))

    md = ['# 实验结果汇总', '']
    md.append('种子：%s；分层口径与 `_tools/stratified_eval.py` 一致。'
              % ', '.join(str(s) for s in args.seeds))
    md.append('生僻字 = 训练集字频 < %d；未登录字 = 字频 0。' % args.rare_thr)

    section_main(md, args.seeds, metrics)
    if len(args.seeds) >= 2:
        section_paired(md, args.seeds, metrics)
    if strata:
        section_strata(md, args.seeds, strata, cf, args.rare_thr)
        section_rarity(md, args.seeds, strata)
        section_summary(md, args.seeds, metrics, strata)

    text = '\n'.join(md) + '\n'
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(text)
    print('\n已写入 %s（%d 行）' % (args.out, text.count('\n')))
    return 0


if __name__ == '__main__':
    sys.exit(main())