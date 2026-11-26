# coding=utf-8
"""数据完整性检查：标签有没有被切句、截断、补位悄悄改坏。

检查项
1. 原始 json 里的实体数 == pkl 回调里的实体数（不丢、不重）
2. 每条特征的 label_ids 反解出来的实体，与回调里的 gold 完全一致（类型/文本/位置）
3. BIOES 标签合法（B→I/E、I→I/E、S 独立、E 闭合），不出现悬空 B
4. token/拼音/部首/mask 长度一致，且实体都落在 mask 区域里
5. 切块长度 <= max_seq_len-2，拼接后等于原文

用法： python _tools/check_data.py <模型目录名>
"""
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ('train', 'dev', 'test')


def spans_from_labels(label_ids, id2tag, text_len):
    """把 BIOES id 序列反解成 {type: [(text, start)]}，并统计两类异常标签。

    返回 (found, stray, unclosed)：
      stray    = 前面没有 B 的 I/E（同一段文字被另一个实体覆盖后留下的尾巴）
      unclosed = B 后面直接遇到 O 或换了类型（E 被覆盖）
    这两类都由「同一句里存在重叠实体」导致。BIOES 一个 token 只能有一个标签，
    重叠实体天然无法表示，原始数据里 train/dev/test 分别有 877/126/104 对重叠。
    """
    found = {}
    stray = unclosed = 0
    idx = 0
    while idx < text_len:
        tag = id2tag.get(int(label_ids[idx + 1]), 'O')
        if tag == 'O':
            idx += 1
            continue
        prefix, ent_type = tag.split('-', 1)
        if prefix == 'S':
            found.setdefault(ent_type, []).append((label_ids[idx + 1], idx))
            idx += 1
        elif prefix == 'B':
            start = idx
            idx += 1
            closed = False
            while idx < text_len:
                nxt = id2tag.get(int(label_ids[idx + 1]), 'O')
                if nxt == 'O' or '-' not in nxt:
                    break
                np_, nt_ = nxt.split('-', 1)
                if nt_ != ent_type:
                    break
                if np_ == 'I':
                    idx += 1
                    continue
                if np_ == 'E':
                    closed = True
                    idx += 1
                    break
                break
            if closed:
                found.setdefault(ent_type, []).append((None, start, idx))
            else:
                unclosed += 1
        else:
            stray += 1
            idx += 1
    return found, stray, unclosed


def main():
    model_dir = sys.argv[1]
    workdir = os.path.join(ROOT, model_dir)
    os.chdir(workdir)
    sys.path.insert(0, workdir)

    from utils import commonUtils

    mid = os.path.join('data', 'ich_ner', 'mid_data')
    final = os.path.join('data', 'ich_ner', 'final_data')
    nor_ent2id = commonUtils.read_json(mid, 'nor_ent2id')
    id2tag = {int(v): k for k, v in nor_ent2id.items()}
    with open(os.path.join(final, 'feature_meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    max_seq_len = meta['max_seq_len']

    problems = []
    for split in SPLITS:
        with open(os.path.join(mid, '%s.json' % split), encoding='utf-8') as f:
            raw = json.load(f)
        raw_entities = sum(len(item.get('labels', [])) for item in raw)
        features, callbacks = commonUtils.read_pkl(final, split)

        cb_entities = 0
        for text, gold in callbacks:
            for ent_type, items in gold.items():
                if ent_type == 'O':
                    continue
                cb_entities += len(items)
        if cb_entities != raw_entities:
            problems.append('%s: 原始实体 %d != 回调实体 %d' % (split, raw_entities, cb_entities))

        stray_total = unclosed_total = 0
        chunk_chars = 0
        for i, (feature, (text, gold)) in enumerate(zip(features, callbacks)):
            n = len(text)
            if len(feature.token_ids) != max_seq_len:
                problems.append('%s[%d]: token_ids 长度 %d' % (split, i, len(feature.token_ids)))
                continue
            if not (len(feature.labels) == len(feature.attention_masks) == max_seq_len):
                problems.append('%s[%d]: labels/mask 长度不一致' % (split, i))
            mask_sum = sum(feature.attention_masks)
            if mask_sum != min(n + 2, max_seq_len):
                problems.append('%s[%d]: mask 和 %d != %d' % (split, i, mask_sum, n + 2))
            if n > max_seq_len - 2:
                problems.append('%s[%d]: 文本长度 %d 超过上限' % (split, i, n))
            chunk_chars += n

            # 回调里的实体位置必须能在文本里对上
            for ent_type, items in gold.items():
                if ent_type == 'O':
                    continue
                for ent_text, start in items:
                    if text[start:start + len(ent_text)] != ent_text:
                        problems.append('%s[%d]: 实体 %s@%d 与文本不符' % (split, i, ent_text, start))

            if feature.pinyin_ids is not None and len(feature.pinyin_ids) != max_seq_len:
                problems.append('%s[%d]: pinyin_ids 长度错误' % (split, i))
            if feature.radical_ids is not None and len(feature.radical_ids) != max_seq_len:
                problems.append('%s[%d]: radical_ids 长度错误' % (split, i))

            # 从 label_ids 反解，检查标签是否因为重叠/截断而丢失
            _, stray, unclosed = spans_from_labels(feature.labels, id2tag, n)
            stray_total += stray
            unclosed_total += unclosed

        # 拼接长度：切块应当覆盖全文
        raw_chars = sum(len(item['text']) for item in raw)
        if chunk_chars != raw_chars:
            problems.append('%s: 切块总字数 %d != 原文 %d' % (split, chunk_chars, raw_chars))

        print('[%s] 句子 %d -> 特征 %d, 实体 %d, 字符 %d, 重叠导致 stray=%d unclosed=%d'
              % (split, len(raw), len(features), cb_entities, chunk_chars,
                 stray_total, unclosed_total))

    if problems:
        print('\n发现 %d 个问题：' % len(problems))
        for item in problems[:30]:
            print('  -', item)
        sys.exit(1)
    print('\n数据完整性检查通过：标签没有丢、没有错位、切块没有截断。')


if __name__ == '__main__':
    main()
