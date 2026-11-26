# coding=utf-8
"""边界长度模块自检（纯 Python，不需要 torch，本地就能跑）。

    python selftest_bnd.py
"""
import bnd_utils

TAG2ID = {'O': 0, 'B-X': 1, 'I-X': 2, 'E-X': 3, 'S-X': 4}
ID2TAG = {v: k for k, v in TAG2ID.items()}


def enc(s):
    return [TAG2ID[c] for c in s.split()]


def dec(t):
    return ' '.join(ID2TAG[i] for i in t)


def main():
    ok = []

    # 1) 标签 -> 跨度 -> 标签，必须完全还原
    cases = ['O B-X I-X E-X O', 'O S-X O', 'B-X E-X O', 'O B-X I-X I-X E-X O']
    good = True
    for s in cases:
        tags = enc(s)
        spans = bnd_utils.spans_from_tags(tags, ID2TAG)
        back = bnd_utils.tags_from_spans(spans, len(tags), TAG2ID)
        if back != tags:
            good = False
            print('  往返失败:', s, '->', dec(back))
    ok.append(('标签<->跨度 往返', good))

    # 2) 正常修正：长度 3 的实体，起点预测长度 5 -> 拉长到 5
    tags = enc('O B-X I-X E-X O O O')
    new, n = bnd_utils.apply_length_correction(
        tags, lengths=[0, 5, 0, 0, 0, 0, 0], probs=[0, 0.9, 0, 0, 0, 0, 0],
        tag2id=TAG2ID, id2tag=ID2TAG, thresh=0.6)
    good = (dec(new) == 'O B-X I-X I-X I-X E-X O' and n == 1)
    ok.append(('拉长到预测长度', good))
    if not good:
        print('  实际:', dec(new), '修正数', n)

    # 3) 置信度不足时不改
    tags = enc('O B-X I-X E-X O O O')
    new, n = bnd_utils.apply_length_correction(
        tags, lengths=[0, 5, 0, 0, 0, 0, 0], probs=[0, 0.3, 0, 0, 0, 0, 0],
        tag2id=TAG2ID, id2tag=ID2TAG, thresh=0.6)
    good = (n == 0 and new == tags)
    ok.append(('置信度不足 -> 不改', good))

    # 4) 会撞上后面的实体时不改
    tags = enc('O B-X I-X E-X O B-X E-X')
    new, n = bnd_utils.apply_length_correction(
        tags, lengths=[0, 5, 0, 0, 0, 0, 0], probs=[0, 0.9, 0, 0, 0, 0, 0],
        tag2id=TAG2ID, id2tag=ID2TAG, thresh=0.6)
    good = (n == 0 and new == tags)
    ok.append(('会重叠 -> 不改', good))

    # 5) 变化幅度超限时不改
    tags = enc('O B-X E-X O O O O O')
    new, n = bnd_utils.apply_length_correction(
        tags, lengths=[0, 8, 0, 0, 0, 0, 0, 0], probs=[0, 0.99, 0, 0, 0, 0, 0, 0],
        tag2id=TAG2ID, id2tag=ID2TAG, thresh=0.6, max_delta=4)
    good = (n == 0 and new == tags)
    ok.append(('幅度超限 -> 不改', good))

    # 6) 缩短也算修正
    tags = enc('O B-X I-X I-X E-X O')
    new, n = bnd_utils.apply_length_correction(
        tags, lengths=[0, 2, 0, 0, 0, 0], probs=[0, 0.9, 0, 0, 0, 0],
        tag2id=TAG2ID, id2tag=ID2TAG, thresh=0.6)
    good = (dec(new) == 'O B-X E-X O O O' and n == 1)
    ok.append(('缩短到预测长度', good))
    if not good:
        print('  实际:', dec(new), '修正数', n)

    # 7) 单字实体 -> 变长
    tags = enc('O S-X O O')
    new, n = bnd_utils.apply_length_correction(
        tags, lengths=[0, 3, 0, 0], probs=[0, 0.9, 0, 0],
        tag2id=TAG2ID, id2tag=ID2TAG, thresh=0.6)
    good = (dec(new) == 'O B-X I-X E-X' and n == 1)
    ok.append(('单字实体拉长', good))
    if not good:
        print('  实际:', dec(new), '修正数', n)

    print()
    allok = True
    for name, passed in ok:
        print('%-22s %s' % (name, 'OK' if passed else 'FAIL'))
        allok = allok and passed
    print()
    print('全部通过 ✓' if allok else '有失败项 ✗')
    return 0 if allok else 1


if __name__ == '__main__':
    raise SystemExit(main())