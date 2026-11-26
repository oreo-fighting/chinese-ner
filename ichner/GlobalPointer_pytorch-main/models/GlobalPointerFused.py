# coding=utf-8
"""GlobalPointer + 拼音/部首门控融合。

回答的问题：主实验里融合带来 +1.00 F1，这个增益是「融合本身」带来的，
还是「BIOES + CRF 这个解码框架」才吃得下三路特征？

做法：把 CRF 版 `bert_ner_model.BertNerModel` 里的三路特征与 `GatedFusion`
原样搬过来，只把解码器从 CRF 换成 span 指针，其余严格对齐：
    - 同一个 BERT 编码器、inner_dim=64、RoPE、多标签损失
    - 同一个 GatedFusion：逐流 LayerNorm → concat → Linear(hidden) → ReLU →
      Dropout → Linear(路数) → sigmoid，权重乘回各自特征后拼接
    - 拼音/部首 id 的生成与 preprocess_ich.py 逐字一致
      （<PAD>=0 <UNK>=1 <CLS>=2 <SEP>=3；非汉字与查不到的音/部首一律 <UNK>）

两处必然的差异（写论文时必须交代）：
    1. 融合后是 864 维，为了让 span 头与纯 GlobalPointer 完全一致，
       这里插一个 Linear(864, 768) 投影回 BERT 维度；纯 GP 没有这一层
    2. 这里用 tokenizer 的 max_length 对齐，CRF 版用 max_seq_len，二者数值相同

参数量（实际测）：纯 GP 103.06 M → 融合 GP 约 103.86 M（+0.80 M，+0.78%）。
"""
import re

import torch
import torch.nn as nn
from pypinyin import Style, pinyin

from models.GlobalPointer import DataMaker, GlobalPointer


HAN_RE = re.compile(u'[\u4e00-\u9fa5]')
STYLE_MAP = {
    'normal': Style.NORMAL,
    'tone': Style.TONE,
    'tone2': Style.TONE2,
    'tone3': Style.TONE3,
    'initials': Style.INITIALS,
    'finals': Style.FINALS,
}


def is_han(char):
    return bool(HAN_RE.match(char))


def char_readings(text, pinyin_style='normal'):
    """返回与 text 逐字对齐的读音列表（非汉字返回它自己，后面统一映射成 <UNK>）。

    与 preprocess_ich.char_readings 完全一致：整句取音（走 pypinyin 的词组词典），
    长度对不上时退回逐字取音，保证永远 len(readings) == len(text)。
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


class GatedFusion(nn.Module):
    """逐位置门控融合，与 CRF 版 bert_ner_model.GatedFusion 同构。

    注意初始化：**不能全零**。全零会让两个 Linear 的梯度同时为 0，
    门控退化成常数（主实验早期就踩过这个坑）。
    """

    def __init__(self, dims, hidden=128, dropout=0.3):
        super(GatedFusion, self).__init__()
        assert len(dims) >= 2, '至少两路特征才需要融合'
        self.dims = list(dims)
        self.num_streams = len(dims)
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        self.gate = nn.Sequential(
            nn.Linear(sum(dims), hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.num_streams),
        )
        nn.init.normal_(self.gate[3].weight, mean=0.0, std=1e-2)
        nn.init.constant_(self.gate[3].bias, 1.0)

    def forward(self, features):
        normed = [norm(feat) for norm, feat in zip(self.norms, features)]
        gate = torch.sigmoid(self.gate(torch.cat(normed, dim=-1)))   # [B, L, S]
        outs = [gate[..., i:i + 1] * normed[i] for i in range(self.num_streams)]
        return torch.cat(outs, dim=-1), gate


class FusedDataMaker(DataMaker):
    """在原 DataMaker 上多生成 pinyin_ids / radical_ids 两路，逐字对齐。"""

    def __init__(self, tokenizer, pinyin2id, radical2id, char2radical,
                 add_special_tokens=True):
        super(FusedDataMaker, self).__init__(tokenizer, add_special_tokens)
        self.pinyin2id = pinyin2id
        self.radical2id = radical2id
        self.char2radical = char2radical
        self.pad_id_py = pinyin2id['<PAD>']
        self.unk_id_py = pinyin2id['<UNK>']
        self.cls_id_py = pinyin2id['<CLS>']
        self.sep_id_py = pinyin2id['<SEP>']
        self.pad_id_rad = radical2id['<PAD>']
        self.unk_id_rad = radical2id['<UNK>']
        self.cls_id_rad = radical2id['<CLS>']
        self.sep_id_rad = radical2id['<SEP>']

    def _pad(self, body, cls_id, sep_id, unk_or_pad, max_seq_len):
        body = body[:max_seq_len - 2]
        ids = [cls_id] + body + [sep_id]
        ids.extend([unk_or_pad] * (max_seq_len - len(ids)))
        assert len(ids) == max_seq_len, (len(ids), max_seq_len)
        return ids

    def pinyin_ids_of(self, text, max_seq_len):
        readings = char_readings(text, 'normal')
        body = [self.pinyin2id[reading] if is_han(char) and reading in self.pinyin2id
                else self.unk_id_py
                for char, reading in zip(text, readings)]
        return self._pad(body, self.cls_id_py, self.sep_id_py, self.pad_id_py, max_seq_len)

    def radical_ids_of(self, text, max_seq_len):
        body = [self.radical2id.get(self.char2radical.get(char, '[UNK]'), self.unk_id_rad)
                if is_han(char) else self.unk_id_rad
                for char in text]
        return self._pad(body, self.cls_id_rad, self.sep_id_rad, self.pad_id_rad, max_seq_len)

    def generate_batch(self, batch_data, max_seq_len, ent2id, data_type="train"):
        sample_list, input_ids, attention_mask, token_type_ids, labels = \
            super(FusedDataMaker, self).generate_batch(batch_data, max_seq_len, ent2id, data_type)
        pinyin_ids = torch.tensor(
            [self.pinyin_ids_of(s["text"], max_seq_len) for s in sample_list], dtype=torch.long)
        radical_ids = torch.tensor(
            [self.radical_ids_of(s["text"], max_seq_len) for s in sample_list], dtype=torch.long)
        return (sample_list, input_ids, attention_mask, token_type_ids, labels,
                pinyin_ids, radical_ids)


class GlobalPointerFused(GlobalPointer):
    """在 GlobalPointer 的 span 头之前插入三路门控融合。

    继承 GlobalPointer 只为了复用 sinusoidal_position_embedding 和
    ent_type_size / inner_dim / RoPE 的约定；forward 因为多了两路输入必须重写。
    """

    def __init__(self, encoder, ent_type_size, inner_dim,
                 pinyin_vocab_size, radical_vocab_size,
                 pinyin_embed_dim=64, radical_embed_dim=32,
                 gate_hidden=128, use_gate=True,
                 use_pinyin=True, use_radical=True,
                 dropout=0.1, RoPE=True):
        super(GlobalPointerFused, self).__init__(encoder, ent_type_size, inner_dim, RoPE)
        self.use_pinyin = use_pinyin
        self.use_radical = use_radical

        dims = [self.hidden_size]
        if use_pinyin:
            self.pinyin_embedding = nn.Embedding(pinyin_vocab_size, pinyin_embed_dim,
                                                 padding_idx=0)
            dims.append(pinyin_embed_dim)
        if use_radical:
            self.radical_embedding = nn.Embedding(radical_vocab_size, radical_embed_dim,
                                                  padding_idx=0)
            dims.append(radical_embed_dim)

        self.stream_dims = list(dims)
        self.use_gate = bool(use_gate) and len(dims) > 1
        self.proj = None
        if len(dims) > 1:
            if self.use_gate:
                self.gated_fusion = GatedFusion(dims, hidden=gate_hidden, dropout=dropout)
            else:
                # 对照：只归一化、不加门控（对齐 CRF 版的 bert_ln_concat_crf）
                self.norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
            self.proj = nn.Linear(sum(dims), self.hidden_size)

        # 每步记录门控值，训练脚本据此打印 [gate] 均值，判断是否又饱和到 1
        self.last_gate = None

    def forward(self, input_ids, attention_mask, token_type_ids,
                pinyin_ids=None, radical_ids=None):
        self.device = input_ids.device

        context_outputs = self.encoder(input_ids, attention_mask, token_type_ids)
        last_hidden_state = context_outputs[0]
        batch_size = last_hidden_state.size()[0]
        seq_len = last_hidden_state.size()[1]

        streams = [last_hidden_state]
        if self.use_pinyin:
            streams.append(self.pinyin_embedding(pinyin_ids))
        if self.use_radical:
            streams.append(self.radical_embedding(radical_ids))

        if len(streams) > 1 and self.use_gate:
            fused, gate = self.gated_fusion(streams)
            self.last_gate = gate.detach()
        elif len(streams) > 1:
            fused = torch.cat([n(s) for n, s in zip(self.norms, streams)], dim=-1)
            self.last_gate = None
        else:
            fused = streams[0]
            self.last_gate = None

        if self.proj is not None:
            fused = self.proj(fused)

        # 以下与 GlobalPointer.forward 逐行相同
        outputs = self.dense(fused)
        outputs = torch.split(outputs, self.inner_dim * 2, dim=-1)
        outputs = torch.stack(outputs, dim=-2)
        qw, kw = outputs[..., :self.inner_dim], outputs[..., self.inner_dim:]

        if self.RoPE:
            pos_emb = self.sinusoidal_position_embedding(batch_size, seq_len,
                                                         self.inner_dim, input_ids.device)
            cos_pos = pos_emb[..., None, 1::2].repeat_interleave(2, dim=-1)
            sin_pos = pos_emb[..., None, ::2].repeat_interleave(2, dim=-1)
            qw2 = torch.stack([-qw[..., 1::2], qw[..., ::2]], -1)
            qw2 = qw2.reshape(qw.shape)
            qw = qw * cos_pos + qw2 * sin_pos
            kw2 = torch.stack([-kw[..., 1::2], kw[..., ::2]], -1)
            kw2 = kw2.reshape(kw.shape)
            kw = kw * cos_pos + kw2 * sin_pos

        logits = torch.einsum('bmhd,bnhd->bhmn', qw, kw)

        pad_mask = attention_mask.unsqueeze(1).unsqueeze(1).expand(
            batch_size, self.ent_type_size, seq_len, seq_len)
        logits = logits * pad_mask - (1 - pad_mask) * 1e12

        mask = torch.tril(torch.ones_like(logits), -1)
        logits = logits - mask * 1e12

        return logits / self.inner_dim ** 0.5