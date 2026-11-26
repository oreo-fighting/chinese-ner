# coding=utf-8
"""检索到底帮的是「见过的实体」还是「没见过的实体」？

跑完 run_knn.sh 之后执行：
    python analyze_seen_unseen.py <ckpt_dir> <mid_data_dir>

读 predictions_test_baseline.json（关闭检索）和 predictions_test.json（检索），
按「该实体字符串是否在训练集中出现过」分组统计。

这一步决定论文能不能立住：
  增益集中在「没见过」组  →  说明检索解决的是泛化，故事成立
  两组一起涨或只有「见过」组涨  →  只是记忆，创新性不成立
"""
import io
import json
import os
import sys


def spans(ents):
    return set((int(e[2]), int(e[2]) + len(e[1]), e[0]) for e in ents)


def prf(tp, npred, ngold):
    p = 100.0 * tp / npred if npred else 0.0
    r = 100.0 * tp / ngold if ngold else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def group_stats(preds, seen_words):
    """返回 {组名: [命中, 总数]}"""
    out = {'seen': [0, 0], 'unseen': [0, 0]}
    for item in preds:
        g = spans(item['gold'])
        p = spans(item['pred'])
        for (s, e, ty) in g:
            key = 'seen' if item['text'][s:e] in seen_words else 'unseen'
            out[key][1] += 1
            if (s, e, ty) in p:
                out[key][0] += 1
    return out


def overall(preds):
    tp = npred = ngold = 0
    for item in preds:
        g, p = spans(item['gold']), spans(item['pred'])
        tp += len(g & p)
        npred += len(p)
        ngold += len(g)
    return prf(tp, npred, ngold)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else './checkpoints/seed_123/bert_crf'
    mid = sys.argv[2] if len(sys.argv) > 2 else './data/ich_ner/mid_data'

    fb = os.path.join(ckpt, 'predictions_test_baseline.json')
    fk = os.path.join(ckpt, 'predictions_test.json')
    for f in (fb, fk):
        if not os.path.exists(f):
            raise SystemExit('缺少 %s' % f)

    with io.open(fb, encoding='utf-8') as f:
        base = json.load(f)
    with io.open(fk, encoding='utf-8') as f:
        knn = json.load(f)
    with io.open(os.path.join(mid, 'train.json'), encoding='utf-8') as f:
        train = json.load(f)

    seen = set()
    for it in train:
        for e in it['labels']:
            if e[4].strip():
                seen.add(e[4].strip())

    print('训练集实体字符串: %d' % len(seen))
    print()

    pb, rb, f1b = overall(base)
    pk, rk, f1k = overall(knn)
    print('%-14s %8s %8s %8s' % ('', 'P', 'R', 'F1'))
    print('%-14s %8.2f %8.2f %8.2f' % ('基线', pb, rb, f1b))
    print('%-14s %8.2f %8.2f %8.2f' % ('检索增强', pk, rk, f1k))
    print('%-14s %8.2f %8.2f %8.2f' % ('提升', pk - pb, rk - rb, f1k - f1b))
    print()

    gb = group_stats(base, seen)
    gk = group_stats(knn, seen)
    print('按「实体字符串是否在训练集出现过」分组')
    print('%-10s %7s %8s %10s %10s %8s'
          % ('分组', '条数', '占比', '基线正确率', '检索正确率', '变化'))
    print('-' * 62)
    for key, name in (('seen', '见过'), ('unseen', '没见过')):
        n = gb[key][1]
        ab = 100.0 * gb[key][0] / n if n else 0.0
        ak = 100.0 * gk[key][0] / n if n else 0.0
        total = gb['seen'][1] + gb['unseen'][1]
        print('%-10s %7d %7.1f%% %9.1f%% %9.1f%% %+7.1f'
              % (name, n, 100.0 * n / total, ab, ak, ak - ab))
    print()

    d_seen = (gk['seen'][0] - gb['seen'][0])
    d_unseen = (gk['unseen'][0] - gb['unseen'][0])
    print('净修正实体：见过组 %+d 条，没见过组 %+d 条' % (d_seen, d_unseen))
    print()
    if d_unseen > 0 and d_unseen >= d_seen:
        print('结论：增益主要来自「没见过」组 → 检索解决的是泛化，故事成立 ✓')
    elif d_seen > 0 and d_seen > d_unseen:
        print('结论：增益主要来自「见过」组 → 偏向记忆，需要在论文里如实说明')
    else:
        print('结论：两组都没有净修正 → 检索无效')


if __name__ == '__main__':
    main()