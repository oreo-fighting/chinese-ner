# coding=utf-8
"""模型定义（五种配置共用同一套代码）。

  NormalNerModel : 随机初始化字符 embedding [+ BiLSTM] + 分类头 (+ CRF)   —— 从零训练的基线
  BertNerModel   : BERT [+ 拼音] [+ 部首] +[门控融合] [+ BiLSTM] + 分类头 (+ CRF)

本次修复的实质问题：
1. **门控融合是死的**。原实现 `init.zeros_(gate[0].weight/bias)` + `init.zeros_(gate[3].weight)`：
   W1=0 → ReLU 输出恒 0 → W2 的梯度 ∝ h1 = 0；同时 W1 的梯度 ∝ W2 = 0。
   两个矩阵同时失去梯度，只有 gate[3].bias 能训，实测训练完 gate 输出
   std=1.2e-7（所有字、所有样本都等于同一组常数），111,107 个参数里只有 3 个是活的。
   修复：改成小方差随机初始化 + bias=1.0，并在门控前对每一路先做 LayerNorm
   （否则 768 维的 BERT 特征在数值上会压死 64 维的拼音、32 维的部首）。
   修复后门控是逐位置的函数，梯度正常，才能真正做到「每个字决定信谁多一点」。
2. **死参数**：原实现无论用不用 LSTM 都创建 `self.linear = Linear(2*lstm_hidden, num_tags)`，
   在不用 LSTM 时它从不参与前向，却一直挂在模型里（33×512 个无用参数，还会进 checkpoint）。
   现在分类头只按实际结构创建。
3. **IDCNN 块共享权重**：原实现把同一个 `net` 对象重复 add 到 4 个 block 里，
   且 `relu`/`layernorm` 同名反复覆盖，实际只保留最后一份。现在每块独立。
"""
import torch
import torch.nn as nn
from torchcrf import CRF

from bert_base_model import BaseModel


# --------------------------------------------------------------------------- #
# IDCNN（use_idcnn=True 时使用，本次修复了块复用与同名覆盖的问题）
# --------------------------------------------------------------------------- #
class ChannelLayerNorm(nn.Module):
    def __init__(self, filters, elementwise_affine=False):
        super(ChannelLayerNorm, self).__init__()
        self.LN = nn.LayerNorm([filters], elementwise_affine=elementwise_affine)

    def forward(self, x):
        return self.LN(x.permute(0, 2, 1)).permute(0, 2, 1)


class IDCNN(nn.Module):
    """膨胀卷积编码器：4 个独立 block，每个 block 3 层（dilation 1/1/2）+ 残差。"""

    def __init__(self, input_size, filters, kernel_size=3, num_block=4):
        super(IDCNN, self).__init__()
        self.project = nn.Linear(input_size, filters)
        dilations = (1, 1, 2)
        self.blocks = nn.ModuleList()
        for _ in range(num_block):
            layers = nn.ModuleList()
            for d in dilations:
                layers.append(nn.Sequential(
                    nn.Conv1d(filters, filters, kernel_size=kernel_size, dilation=d,
                              padding=kernel_size // 2 + d - 1),
                    nn.ReLU(),
                    ChannelLayerNorm(filters),
                ))
            self.blocks.append(layers)

    def forward(self, embeddings):
        x = self.project(embeddings).permute(0, 2, 1)      # [B, C, L]
        for block in self.blocks:
            residual = x
            for layer in block:
                x = layer(x)
            x = x + residual
        return x.permute(0, 2, 1)                          # [B, L, C]


# --------------------------------------------------------------------------- #
# 门控融合
# --------------------------------------------------------------------------- #
class GatedFusion(nn.Module):
    """逐位置门控融合：为每一路特征学一个 (0, 1) 的权重，再加权拼接。

    注意初始化：**不能全零**。全零会让两个 Linear 的梯度同时为 0，门控退化成常数。
    """

    def __init__(self, dims, hidden=128, dropout=0.3):
        super(GatedFusion, self).__init__()
        assert len(dims) >= 2, '至少两路特征才需要融合'
        self.dims = list(dims)
        self.num_streams = len(dims)
        # 先各自归一化，保证不同维度的特征在同一个数量级上，门控才有得选
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        self.gate = nn.Sequential(
            nn.Linear(sum(dims), hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.num_streams),
        )
        # 小方差 + 正偏置：初始时每一路权重约 0.73，接近「等权融合」，
        # 但梯度路径完整（W2≠0 → h1 有梯度 → W1 有梯度）。
        nn.init.normal_(self.gate[3].weight, mean=0.0, std=1e-2)
        nn.init.constant_(self.gate[3].bias, 1.0)

    def forward(self, features):
        normed = [norm(feat) for norm, feat in zip(self.norms, features)]
        gate = torch.sigmoid(self.gate(torch.cat(normed, dim=-1)))   # [B, L, S]
        outs = [gate[..., i:i + 1] * normed[i] for i in range(self.num_streams)]
        return torch.cat(outs, dim=-1), gate


# --------------------------------------------------------------------------- #
# 分类头 + 损失/解码（mixin，不继承 nn.Module）
# --------------------------------------------------------------------------- #
class NerHeadMixin(object):
    """把「融合后的序列向量 → 标签分数 → CRF 损失/解码」这一段抽出来共用。"""

    # 从零训练的模型没有 BaseModel 基类，这里直接复用同一套初始化逻辑，
    # 避免两个类各写一份（原代码就是各写一份，行为还不一致）。
    _init_weights = staticmethod(BaseModel._init_weights)

    def _init_core(self, args, in_dim):
        self.args = args
        self.use_lstm = args.use_lstm == 'True'
        self.use_idcnn = args.use_idcnn == 'True'
        self.use_crf = args.use_crf == 'True'
        self.dropout = nn.Dropout(args.dropout)

        if self.use_lstm:
            self.lstm = nn.LSTM(in_dim, args.lstm_hidden, args.num_layers,
                                bidirectional=True, batch_first=True,
                                dropout=args.dropout if args.num_layers > 1 else 0.0)
            head_in = args.lstm_hidden * 2
        elif self.use_idcnn:
            self.idcnn = IDCNN(in_dim, args.lstm_hidden * 2)
            head_in = args.lstm_hidden * 2
        else:
            self.mid_linear = nn.Sequential(
                nn.Linear(in_dim, args.mid_linear_dims),
                nn.ReLU(),
                nn.Dropout(args.dropout),
            )
            head_in = args.mid_linear_dims

        self.classifier = nn.Linear(head_in, args.num_tags)
        if self.use_crf:
            self.crf = CRF(args.num_tags, batch_first=True)
        self.loss_fct = nn.CrossEntropyLoss()

    def _score(self, seq_out):
        seq_out = self.dropout(seq_out)
        if self.use_lstm:
            seq_out, _ = self.lstm(seq_out)
        elif self.use_idcnn:
            seq_out = self.idcnn(seq_out)
        else:
            seq_out = self.mid_linear(seq_out)
        return self.classifier(seq_out)

    @staticmethod
    def _crf_mask(masks):
        # torchcrf 的 decode 用 torch.where(mask, ...)，需要布尔/整型；统一转 uint8 兼容旧版
        return masks.to(torch.uint8)

    def _loss_and_decode(self, emissions, masks, labels):
        mask = self._crf_mask(masks)
        if self.use_crf:
            if labels is None:
                return self.crf.decode(emissions, mask=mask)
            loss = -self.crf(emissions, labels, mask=mask, reduction='mean')
            return loss, self.crf.decode(emissions, mask=mask)

        logits = emissions
        if labels is None:
            return logits
        active = mask.view(-1) == 1
        active_logits = logits.reshape(-1, logits.size(-1))[active]
        active_labels = labels.reshape(-1)[active]
        return self.loss_fct(active_logits, active_labels), logits


# --------------------------------------------------------------------------- #
# 1) 从零训练（无预训练编码器）
# --------------------------------------------------------------------------- #
class NormalNerModel(NerHeadMixin, nn.Module):
    """从零训练（不加载预训练权重）的字符级 NER 模型。

    结构与 BertNerModel 保持同一套语义：可选拼音 / 部首流 + 门控或归一化拼接，
    这样「加不加强字符级先验」的对照，在「有预训练」和「无预训练」两种条件下都成立。
    """

    def __init__(self, args, vocab_size=21128, **kwargs):
        super(NormalNerModel, self).__init__()
        self.args = args
        self.use_pinyin = args.use_pinyin == 'True'
        self.use_radical = args.use_radical == 'True'
        self.embedding = nn.Embedding(vocab_size, args.embed_dim, padding_idx=0)

        dims = [args.embed_dim]
        if self.use_pinyin:
            self.pinyin_embedding = nn.Embedding(args.pinyin_vocab_size,
                                                 args.pinyin_embed_dim, padding_idx=0)
            dims.append(args.pinyin_embed_dim)
        if self.use_radical:
            self.radical_embedding = nn.Embedding(args.radical_vocab_size,
                                                  args.radical_embed_dim, padding_idx=0)
            dims.append(args.radical_embed_dim)

        self.stream_dims = list(dims)
        self.use_gate = (args.use_gate == 'True') and len(dims) > 1
        if self.use_gate:
            self.gated_fusion = GatedFusion(dims, hidden=args.gate_hidden,
                                            dropout=args.dropout)
        elif len(dims) > 1:
            self.concat_norm = nn.LayerNorm(sum(dims))

        self._init_core(args, sum(dims))
        blocks = [self.embedding, self.classifier,
                  getattr(self, 'mid_linear', None),
                  getattr(self, 'pinyin_embedding', None),
                  getattr(self, 'radical_embedding', None)]
        self._init_weights([b for b in blocks if b is not None], initializer_range=0.02)

    def forward(self, token_ids, attention_masks, token_type_ids=None,
                pinyin_ids=None, radical_ids=None, labels=None):
        feats = [self.embedding(token_ids)]
        if self.use_pinyin:
            feats.append(self.pinyin_embedding(pinyin_ids))
        if self.use_radical:
            feats.append(self.radical_embedding(radical_ids))

        if self.use_gate:
            seq_out, _ = self.gated_fusion(feats)
        elif len(feats) > 1:
            seq_out = self.concat_norm(torch.cat(feats, dim=-1))
        else:
            seq_out = feats[0]

        emissions = self._score(seq_out)
        return self._loss_and_decode(emissions, attention_masks, labels)


# --------------------------------------------------------------------------- #
# 2) 预训练 BERT（可选拼音 / 部首 / 门控 / LSTM）
# --------------------------------------------------------------------------- #
class BertNerModel(NerHeadMixin, BaseModel):
    def __init__(self, args, **kwargs):
        BaseModel.__init__(self, bert_dir=args.bert_dir,
                           dropout_prob=args.bert_dropout,
                           model_name=args.model_name)
        self.args = args
        self.use_pinyin = args.use_pinyin == 'True'
        self.use_radical = args.use_radical == 'True'

        dims = [self.bert_config.hidden_size]
        if self.use_pinyin:
            self.pinyin_embedding = nn.Embedding(args.pinyin_vocab_size,
                                                 args.pinyin_embed_dim, padding_idx=0)
            dims.append(args.pinyin_embed_dim)
        if self.use_radical:
            self.radical_embedding = nn.Embedding(args.radical_vocab_size,
                                                  args.radical_embed_dim, padding_idx=0)
            dims.append(args.radical_embed_dim)

        self.stream_dims = list(dims)
        self.use_gate = (args.use_gate == 'True') and len(dims) > 1
        if self.use_gate:
            self.gated_fusion = GatedFusion(dims, hidden=args.gate_hidden,
                                            dropout=args.dropout)
        # 消融用的「归一化 + 直接拼接」：和门控走同样的 LayerNorm，
        # 只把「三路逐元素加权」换成恒等 1，这样 gate vs concat 的差异只来自门控
        self.concat_norm = ((not self.use_gate)
                            and getattr(args, 'concat_norm', 'False') == 'True'
                            and len(dims) > 1)
        if self.concat_norm:
            self.concat_norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        self._init_core(args, sum(dims))

        # ---- 边界长度头：预测「从实体起点开始有多长」 ----
        self.use_bnd = getattr(args, 'use_bnd', 'False') == 'True'
        if self.use_bnd:
            import json as _json
            import os as _os
            _p = _os.path.join(args.data_dir, 'mid_data', 'nor_ent2id.json')
            with open(_p, encoding='utf-8') as _f:
                self.tag2id = _json.load(_f)
            self.id2tag = {int(v): k for k, v in self.tag2id.items()}
            self.tag_name = [self.id2tag.get(i, 'O')
                             for i in range(max(self.id2tag) + 1)]
            self.bnd_head = nn.Linear(sum(dims), args.bnd_max_len + 1)
            nn.init.normal_(self.bnd_head.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.bnd_head.bias, 0.0)
            print('边界长度头：%d 类 / 权重 %.2f / 阈值 %.2f / 幅度上限 %d'
                  % (args.bnd_max_len + 1, args.bnd_weight,
                     args.bnd_thresh, args.bnd_max_delta))

        blocks = [self.classifier, getattr(self, 'mid_linear', None),
                  getattr(self, 'pinyin_embedding', None),
                  getattr(self, 'radical_embedding', None)]
        self._init_weights([b for b in blocks if b is not None],
                           initializer_range=self.bert_config.initializer_range)

    def encode(self, token_ids, attention_masks, token_type_ids,
               pinyin_ids=None, radical_ids=None):
        bert_out = self.bert_module(input_ids=token_ids,
                                    attention_mask=attention_masks,
                                    token_type_ids=token_type_ids)
        streams = [bert_out[0]]
        if self.use_pinyin:
            streams.append(self.pinyin_embedding(pinyin_ids))
        if self.use_radical:
            streams.append(self.radical_embedding(radical_ids))

        if self.use_gate:
            fused, gate = self.gated_fusion(streams)
            return fused, gate
        if getattr(self, 'concat_norm', False):
            streams = [norm(x) for norm, x in zip(self.concat_norms, streams)]
        return torch.cat(streams, dim=-1), None

    # ---------------------- 边界长度头 ----------------------
    def _bnd_loss(self, logits, labels, masks):
        """只在实体起点位置监督它的长度（1..bnd_max_len），其它位置忽略。"""
        B, L, K = logits.shape
        tgt = torch.full((B, L), -100, dtype=torch.long, device=logits.device)
        names = self.tag_name
        for b in range(B):
            seq = labels[b].tolist()
            msk = masks[b].tolist()
            i, n = 0, len(seq)
            while i < n:
                if not msk[i]:
                    break
                ti = int(seq[i])
                t = names[ti] if 0 <= ti < len(names) else 'O'
                if t == 'O' or '-' not in t:
                    i += 1
                    continue
                pre = t.split('-', 1)[0]
                if pre == 'S':
                    tgt[b, i] = 1
                    i += 1
                    continue
                if pre == 'B':
                    j = i
                    while j + 1 < n and msk[j + 1]:
                        tj = int(seq[j + 1])
                        nt = names[tj] if 0 <= tj < len(names) else 'O'
                        if nt.startswith('I-') or nt.startswith('E-'):
                            j += 1
                        else:
                            break
                    tgt[b, i] = min(j - i + 1, K - 1)
                    i = j + 1
                    continue
                i += 1
        if int((tgt >= 0).sum().item()) == 0:
            return logits.sum() * 0.0
        return self.loss_fct(logits.reshape(-1, K), tgt.reshape(-1))

    def _bnd_correct(self, decoded, logits, masks):
        """按长度头的预测改写每个实体的终点。decoded 是 list[list[int]]。"""
        from bnd_utils import apply_length_correction
        probs = torch.softmax(logits.detach().float(), dim=-1)
        conf, pred = probs.max(dim=-1)
        out = []
        for b, seq in enumerate(decoded):
            n = len(seq)
            lens = pred[b, :n].tolist()
            prs = conf[b, :n].tolist()
            new_tags, _ = apply_length_correction(
                seq, lens, prs, self.tag2id, self.id2tag,
                thresh=float(self.args.bnd_thresh),
                max_delta=int(self.args.bnd_max_delta),
                max_len=int(self.args.bnd_max_len))
            out.append(new_tags)
        return out

    def forward(self, token_ids, attention_masks, token_type_ids=None,
                pinyin_ids=None, radical_ids=None, labels=None, return_gate=False):
        fused, gate = self.encode(token_ids, attention_masks, token_type_ids,
                                  pinyin_ids, radical_ids)
        emissions = self._score(fused)
        # KNN 检索类型先验：只在推理时融合，训练完全不受影响
        _store = getattr(self, 'knn_store', None)
        if _store is not None and not self.training:
            emissions = _store.fuse(emissions, fused, attention_masks)
        bnd_logits = self.bnd_head(fused) if self.use_bnd else None
        output = self._loss_and_decode(emissions, attention_masks, labels)
        if self.use_bnd:
            if self.training and labels is not None:
                _loss, _dec = output
                output = (_loss + self.args.bnd_weight *
                          self._bnd_loss(bnd_logits, labels, attention_masks), _dec)
            elif (not self.training) and isinstance(output, list) \
                    and getattr(self.args, 'bnd_apply', 'True') == 'True':
                output = self._bnd_correct(output, bnd_logits, attention_masks)
        if return_gate:
            return output, gate
        return output