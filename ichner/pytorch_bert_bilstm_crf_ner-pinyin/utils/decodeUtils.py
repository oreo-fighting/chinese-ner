# coding=utf-8
"""BIOES 解码。

原 `bioes_decode` 有个隐含假设：标签 id 0 就是 'O'、id 1 一定带 '-'。
一旦 ent2id 的编号顺序变了（比如重新生成 nor_ent2id.json），解码会静默出错。
现在只依赖 id2ent 里的字符串，'O' 或任何不含 '-' 的标签都当背景。
"""
from torch import Tensor


def get_entities(seq, text, suffix=False):
    """从标签序列还原实体（兼容 BIO / BIOES），返回 [(ent_text, start, type), ...]。"""
    if any(isinstance(item, list) for item in seq):
        seq = [item for sublist in seq for item in sublist + ['O']]

    prev_tag, prev_type, begin_offset = 'O', '', 0
    chunks = []
    for i, chunk in enumerate(list(seq) + ['O']):
        if suffix:
            tag, type_ = chunk[-1], chunk.split('-')[0]
        else:
            tag, type_ = chunk[0], chunk.split('-')[-1]
        if _end_of_chunk(prev_tag, tag, prev_type, type_):
            chunks.append((text[begin_offset:i], begin_offset, prev_type))
        if _start_of_chunk(prev_tag, tag, prev_type, type_):
            begin_offset = i
        prev_tag, prev_type = tag, type_
    return chunks


def _end_of_chunk(prev_tag, tag, prev_type, type_):
    chunk_end = prev_tag in ('E', 'S')
    if prev_tag == 'B' and tag in ('B', 'S', 'O'):
        chunk_end = True
    if prev_tag == 'I' and tag in ('B', 'S', 'O'):
        chunk_end = True
    if prev_tag != 'O' and prev_tag != '.' and prev_type != type_:
        chunk_end = True
    return chunk_end


def _start_of_chunk(prev_tag, tag, prev_type, type_):
    chunk_start = tag in ('B', 'S')
    if prev_tag in ('E', 'S') and tag in ('E', 'I'):
        chunk_start = True
    if prev_tag == 'O' and tag in ('E', 'I'):
        chunk_start = True
    if tag != 'O' and tag != '.' and prev_type != type_:
        chunk_start = True
    return chunk_start


def bioes_decode(decode_tokens, raw_text, id2ent):
    """把 BIOES id 序列还原成 {实体类型: [(实体文本, 起始下标), ...]}。"""
    if isinstance(decode_tokens, Tensor):
        decode_tokens = decode_tokens.cpu().numpy().tolist()

    def tag_at(position):
        tag = id2ent.get(int(decode_tokens[position]), 'O')
        if tag == 'O' or '-' not in tag:
            return 'O', ''
        prefix, ent_type = tag.split('-', 1)
        return prefix, ent_type

    predict_entities = {}

    def add(ent_text, start, ent_type):
        predict_entities.setdefault(ent_type, []).append((ent_text, int(start)))

    index, total = 0, len(decode_tokens)
    while index < total:
        prefix, ent_type = tag_at(index)
        if prefix == 'O':
            index += 1
            continue

        if prefix == 'S':
            add(raw_text[index], index, ent_type)
            index += 1
            continue

        if prefix == 'B':
            start = index
            index += 1
            while index < total:
                next_prefix, next_type = tag_at(index)
                if next_prefix == 'O' or next_type != ent_type:
                    break
                if next_prefix == 'I':
                    index += 1
                    continue
                if next_prefix == 'E':
                    add(raw_text[start:index + 1], start, ent_type)
                    index += 1
                    break
                break          # 同类型又出现 B/S，说明 B 没有闭合，丢弃
            continue

        # 孤立的 I / E：CRF 理论上不会解出，稳妥起见跳过
        index += 1

    return predict_entities


def entities_to_list(predict_entities):
    """拍平成 [(ent_text, start, type), ...]，便于比较与写文件。"""
    flat = []
    for ent_type, items in predict_entities.items():
        for ent_text, start in items:
            flat.append((ent_text, int(start), ent_type))
    return flat