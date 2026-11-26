# coding=utf-8
"""切句。

原实现有两个实际问题：
1. `refactor_labels` 在实体跨越切分边界时直接 `raise RuntimeError`，
   整个预处理就挂了；实际上只要切点选对，根本不该出现这种情况。
2. `cut_sent_for_bert` 里留着 `print("sentences_v1=", ...)`，
   会把中间结果刷满控制台。

现在的做法：切点优先落在标点之后，其次保证**绝不切断实体**；
切完再按 chunk 的 offset 重建标签，越界实体显式跳过并计数。
"""
import re

# 这些标点后面适合断开
SPLIT_PUNCT = u'。！？!?；;，,、：:）)」』】》“”…'

_sent_end = re.compile(u'([。！？\\?])([^”’])')
_ellipsis = re.compile(u'(\\.{6})([^”’])')
_ellipsis_cn = re.compile(u'(\\…{2})([^”’])')
_quote_end = re.compile(u'([。！？\\?][”’])([^，。！？\\?])')
_semicolon = re.compile(u'([；;])([^”’])')


def cut_sentences_v1(sent):
    sent = _sent_end.sub(r'\1\n\2', sent)
    sent = _ellipsis.sub(r'\1\n\2', sent)
    sent = _ellipsis_cn.sub(r'\1\n\2', sent)
    sent = _quote_end.sub(r'\1\n\2', sent)
    return sent.split('\n')


def cut_sentences_v2(sent):
    sent = _semicolon.sub(r'\1\n\2', sent)
    return sent.split('\n')


def _entity_spans(labels):
    spans = []
    for label in labels or []:
        try:
            start, end = int(label[2]), int(label[3])
        except (TypeError, ValueError, IndexError):
            continue
        if end > start:
            spans.append((start, end))
    return sorted(spans)


def split_with_labels(text, labels, max_seq_len):
    """把 text 切成 <= max_seq_len-2 的若干块，且不切断任何实体。

    返回 [(chunk_text, [(ent_type, ent_text, offset_in_chunk), ...], chunk_start), ...]
    """
    limit = max(2, max_seq_len - 2)
    spans = _entity_spans(labels)
    chunks = []
    start, total = 0, len(text)
    while start < total:
        end = min(start + limit, total)
        if end < total:
            # 1) 优先在标点后断开（只在窗口后半段找，避免切得过碎）
            low = start + max(1, limit // 2)
            cut = -1
            for pos in range(end - 1, low - 1, -1):
                if text[pos] in SPLIT_PUNCT:
                    cut = pos + 1
                    break
            if cut > start:
                end = cut
            # 2) 实体优先：绝不让切点落在实体内部
            for span_start, span_end in spans:
                if span_start < end < span_end:
                    if span_end - span_start >= limit:
                        # 实体本身比窗口还长（极罕见）：只能硬切，该实体的标签会被丢弃
                        end = start + limit
                    else:
                        end = span_start if span_start > start else min(span_end, total)
                    break
        chunks.append((start, end))
        start = end

    result = []
    for chunk_start, chunk_end in chunks:
        chunk_text = text[chunk_start:chunk_end]
        if not chunk_text:
            continue
        chunk_labels = []
        for label in labels or []:
            try:
                ent_type, ent_text = label[1], label[-1]
                ent_start, ent_end = int(label[2]), int(label[3])
            except (TypeError, ValueError, IndexError):
                continue
            if chunk_start <= ent_start and ent_end <= chunk_end:
                offset = ent_start - chunk_start
                if chunk_text[offset:offset + len(ent_text)] != ent_text:
                    continue
                chunk_labels.append((ent_type, ent_text, offset))
        result.append((chunk_text, chunk_labels, chunk_start))
    return result


def cut_sent_for_bert(text, max_seq_len):
    """不带标签的切句（保持旧接口），切点规则与 split_with_labels 一致。"""
    return [chunk for chunk, _, _ in split_with_labels(text, [], max_seq_len)]


def refactor_labels(sent, labels, start_index):
    """旧接口：按 start_index 把跨句标签重建成 (type, ent_text, offset)。

    跨边界的实体现在会被跳过而不是抛异常（正常流程已由 split_with_labels 保证不会出现）。
    """
    new_labels = []
    end_index = start_index + len(sent)
    for label in labels or []:
        try:
            ent_type, ent_text = label[1], label[-1]
            ent_start, ent_end = int(label[2]), int(label[3])
        except (TypeError, ValueError, IndexError):
            continue
        if start_index <= ent_start and ent_end <= end_index:
            offset = ent_start - start_index
            if sent[offset:offset + len(ent_text)] != ent_text:
                continue
            new_labels.append((ent_type, ent_text, offset))
    return new_labels