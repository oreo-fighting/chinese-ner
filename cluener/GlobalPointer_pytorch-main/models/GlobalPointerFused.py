# coding=utf-8
"""GlobalPointer + 拼音/部首门控融合。

动机（来自 seed 123 的分层实验）：
    - GlobalPointer 在重叠/嵌套层远好于 BIOES-CRF（嵌套 F1 43.0 → 61.9），
      因为 span 解码不需要给每个字分配唯一标签；
    - 但它在含生僻字的实体上比 CRF 模型差 3.3 分（81.7 → 78.5），
      因为它没有任何字级特征，只能靠 BERT 的上下文猜读音和部首。

所以把 CRF 模型里的「三路门控」搬到 GP 上：
    BERT(768) + 拼音(64) + 部首(32)
      → 各自 LayerNorm → 门控(3 路独立 sigmoid) → 逐路加权后拼接(864)
      → Linear(864, 768) 回到 BERT 宽度 → 接原有的 GP span 头

span 头的数学和 GlobalPointer 完全一致（含 RoPE），只是输入换成了融合后的表示，
这样两边的差异只在「编码器给 span 头什么」，不在「span 头怎么算」，
对比是干净的。

用法见 train_fused.py。
"""
import re

import torch
import torch.nn as nn
from pypinyin import Style, pinyin

from models.GlobalPointer import DataMaker

STYLE_MAP = {'normal': Style.NORMAL, 'tone': Style.TONE,
             'tone2': Style.TONE2, 'tone3': Style.TONE3}
HAN_RE = re.compile(u'[\u4e00-\u9fa5]')

PAD, UNK, CLS, SEP = 0, 1, 2, 3


def is_han(char):
    return bool(HAN_RE.match(char))


def char_readings(text, pinyin_style='normal'):
    """与 text 逐字对齐的读音列表（非汉字返回它自己，后续映射成 UNK）。

    和 CRF 那边完全一致：整句一次 pypinyin（走词组词典，能区分多音字），
    非汉字段按字返回以保证对齐。
    """
    if not text:
        return []
    style = STYLE_MAP.get(pinyin_style, Style.NORMAL)
    try:
        groups = pinyin(text, style=style, errors=lambda item: list(item))
        readings = [syl for group in groups for syl in group]
        if len(readings) == len(text):
            return readings
    except Exception:
        pass
    readings = []
    for char in text:
        try:
            readings.append(pinyin(char, style=style)[0][0])
        except Exception:
            readings.append(char)
    return readings


def gp_logits(dense, inner_dim, hidden, attention_mask, RoPE=True):
    """GlobalPointer 的 span 头：hidden -> (B, 类型数, L, L) 的 logits。

    与 models/GlobalPointer.py 里的实现逐行等价（含 RoPE 和 mask），
    只是抽出来复用，避免两处各写一份容易写歪。
    """
    device = hidden.device
    batch_size, seq_len = hidden.shape[:2]

    outputs = dense(hidden)
    outputs = torch.split(outputs, inner_dim * 2, dim=-1)
    outputs = torch.stack(outputs, dim=-2)
    qw, kw = outputs[..., :inner_dim], outputs[..., inner_dim:]

    if RoPE:
        position_ids = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(-1)
        indices = torch.arange(0, inner_dim // 2, dtype=torch.float, device=device)
        indices = torch.pow(10000, -2 * indices / inner_dim)
        emb = position_ids * indices
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        emb = emb.repeat((batch_size, *([1] * len(emb.shape))))
        pos_emb = torch.reshape(emb, (batch_size, seq_len, inner_dim))

        cos_pos = pos_emb[..., None, 1::2].repeat_interleave(2, dim=-1)
        sin_pos = pos_emb[..., None, ::2].repeat_interleave(2, dim=-1)
        qw2 = torch.stack([-qw[..., 1::2], qw[..., ::2]], -1).reshape(qw.shape)
        qw = qw * cos_pos + qw2 * sin_pos
        kw2 = torch.stack([-kw[..., 1::2], kw[..., ::2]], -1).reshape(kw.shape)
        kw = kw * cos_pos + kw2 * sin_pos

    logits = torch.einsum('bmhd,bnhd->bhmn', qw, kw)

    pad_mask = attention_mask.unsqueeze(1).unsqueeze(1).expand(
        batch_size, -1, seq_len, seq_len)
    logits = logits * pad_mask - (1 - pad_mask) * 1e12

    tri = torch.tril(torch.ones_like(logits), -1)
    logits = logits - tri * 1e12
    return logits / inner_dim ** 0.5


class GlobalPointerFused(nn.Module):
    """BERT + 拼音/部首（可选门控）+ GP span 头。

    use_gate=False 时退化成「直接拼接」，用来做门控消融
    （和 CRF 那边的 concat 条件是同一个设计）。
    """

    def __init__(self, encoder, ent_type_size, inner_dim=64,
                 pinyin_vocab=0, radical_vocab=0,
                 pinyin_embed_dim=64, radical_embed_dim=32,
                 gate_hidden=128, dropout=0.1, use_gate=True, RoPE=True):
        super().__init__()
        self.encoder = encoder
        self.ent_type_size = ent_type_size
        self.inner_dim = inner_dim
        self.hidden_size = encoder.config.hidden_size
        self.use_gate = use_gate
        self.use_extra = pinyin_vocab > 0 or radical_vocab > 0

        self.pinyin_embed = nn.Embedding(pinyin_vocab, pinyin_embed_dim, padding_idx=PAD)
        self.radical_embed = nn.Embedding(radical_vocab, radical_embed_dim, padding_idx=PAD)
        self.ln_bert = nn.LayerNorm(self.hidden_size)
        self.ln_pinyin = nn.LayerNorm(pinyin_embed_dim)
        self.ln_radical = nn.LayerNorm(radical_embed_dim)

        cat_dim = self.hidden_size + pinyin_embed_dim + radical_embed_dim
        if use_gate:
            self.gate = nn.Sequential(
                nn.Linear(cat_dim, gate_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(gate_hidden, 3),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

        self.proj = nn.Linear(cat_dim, self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(self.hidden_size, ent_type_size * inner_dim * 2)
        self.RoPE = RoPE
        self.last_gate = None

    def forward(self, input_ids, attention_mask, token_type_ids,
                pinyin_ids=None, radical_ids=None):
        hidden = self.encoder(input_ids, attention_mask, token_type_ids)[0]

        if pinyin_ids is not None and radical_ids is not None and self.use_extra:
            s0 = self.ln_bert(hidden)
            s1 = self.ln_pinyin(self.pinyin_embed(pinyin_ids))
            s2 = self.ln_radical(self.radical_embed(radical_ids))
            cat = torch.cat([s0, s1, s2], dim=-1)
            if self.gate is not None:
                g = self.gate(cat)
                self.last_gate = g.detach()
                hidden = torch.cat([s0 * g[..., 0:1], s1 * g[..., 1:2], s2 * g[..., 2:3]], dim=-1)
            else:
                hidden = cat
            hidden = self.dropout(self.proj(hidden))

        return gp_logits(self.dense, self.inner_dim, hidden, attention_mask, self.RoPE)


def build_fused_inputs(text, tokenizer, pinyin2id, radical2id, char2radical,
                       max_seq_len, pinyin_style='normal'):
    """给一句话生成 token / 拼音 / 部首三路 id，四路对齐（含 CLS/SEP/PAD）。

    用 offset_mapping 对齐而不是假设「一字一 token」，这样遇到英文、数字、
    [UNK] 也不会错位。
    """
    enc = tokenizer(text, max_length=max_seq_len, truncation=True,
                    padding='max_length', return_offsets_mapping=True)
    offsets = enc['offset_mapping']
    readings = char_readings(text, pinyin_style)

    n = len(offsets)
    pinyin_ids = [PAD] * n
    radical_ids = [PAD] * n
    for i, (start, end) in enumerate(offsets):
        if end <= start:                      # [CLS] / [SEP] / padding
            continue
        char = text[start]
        if is_han(char):
            reading = readings[start] if start < len(readings) else ''
            pinyin_ids[i] = pinyin2id.get(reading, UNK)
            radical_ids[i] = radical2id.get(char2radical.get(char, '[UNK]'), UNK)
        else:
            pinyin_ids[i] = UNK
            radical_ids[i] = UNK

    # 与 preprocess_ich.py 保持一致：CLS/SEP 用专门的 id
    valid_len = sum(enc['attention_mask'])
    pinyin_ids[0] = CLS
    radical_ids[0] = CLS
    if valid_len >= 2:
        pinyin_ids[valid_len - 1] = SEP
        radical_ids[valid_len - 1] = SEP

    return enc['input_ids'], enc['attention_mask'], enc['token_type_ids'], pinyin_ids, radical_ids


class FusedDataMaker(DataMaker):
    """在父类基础上，额外产出 pinyin_ids / radical_ids。

    返回 7 元组：(samples, input_ids, attention_mask, token_type_ids,
                 labels, pinyin_ids, radical_ids)
    """

    def __init__(self, tokenizer, pinyin2id, radical2id, char2radical,
                 pinyin_style='normal', add_special_tokens=True):
        super().__init__(tokenizer, add_special_tokens)
        self.pinyin2id = pinyin2id
        self.radical2id = radical2id
        self.char2radical = char2radical
        self.pinyin_style = pinyin_style

    def generate_inputs(self, datas, max_seq_len, ent2id, data_type="train"):
        import numpy as np

        ent_type_size = len(ent2id)
        all_inputs = []
        for sample in datas:
            input_ids, attn, ttype, py, rd = build_fused_inputs(
                sample['text'], self.tokenizer, self.pinyin2id, self.radical2id,
                self.char2radical, max_seq_len, self.pinyin_style)

            labels = None
            if data_type != "predict":
                ent2token_spans = self.preprocessor.get_ent2token_spans(
                    sample["text"], sample["entity_list"])
                labels = np.zeros((ent_type_size, max_seq_len, max_seq_len), dtype=np.uint8)
                for start, end, label in ent2token_spans:
                    labels[ent2id[label], start, end] = 1

            sample_input = (
                sample,
                torch.tensor(input_ids).long(),
                torch.tensor(attn).long(),
                torch.tensor(ttype).long(),
                torch.tensor(labels).float() if labels is not None else None,
                torch.tensor(py).long(),
                torch.tensor(rd).long(),
            )
            all_inputs.append(sample_input)
        return all_inputs

    def generate_batch(self, batch_data, max_seq_len, ent2id, data_type="train"):
        made = self.generate_inputs(batch_data, max_seq_len, ent2id, data_type)
        samples = [x[0] for x in made]
        input_ids = torch.stack([x[1] for x in made], dim=0)
        attn = torch.stack([x[2] for x in made], dim=0)
        ttype = torch.stack([x[3] for x in made], dim=0)
        labels = torch.stack([x[4] for x in made], dim=0) if data_type != "predict" else None
        pinyin_ids = torch.stack([x[5] for x in made], dim=0)
        radical_ids = torch.stack([x[6] for x in made], dim=0)
        return samples, input_ids, attn, ttype, labels, pinyin_ids, radical_ids