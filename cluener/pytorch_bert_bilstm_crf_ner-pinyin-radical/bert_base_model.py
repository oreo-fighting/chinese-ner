# coding=utf-8
"""预训练编码器的公共基类。

相对原实现修复的问题：
1. `_init_weights` 在 for 循环里 `kwargs.pop('initializer_range')`，
   导致**第二个及以后的 Embedding 拿不到指定范围**（直接用 0.02 兜底）。现在循环外取值一次。
2. BERT 的 `hidden_dropout_prob` 原代码被传入了 0.3（那是分类头用的 dropout），
   但 BERT 预训练时就是 0.1，微调阶段拉到 0.3 会明显削弱预训练权重的作用。
   现在由 bert_dropout 单独控制，并把 `attention_probs_dropout_prob` 一起设置。
"""
import os

import torch
import torch.nn as nn
from transformers import AutoModel, BertModel


class BaseModel(nn.Module):
    def __init__(self, bert_dir, dropout_prob, model_name=""):
        super(BaseModel, self).__init__()
        config_path = os.path.join(bert_dir, 'config.json')
        assert os.path.exists(bert_dir) and os.path.exists(config_path), \
            'pretrained bert file does not exist: {}'.format(bert_dir)

        kwargs = dict(output_hidden_states=True,
                      hidden_dropout_prob=dropout_prob,
                      attention_probs_dropout_prob=dropout_prob)
        if 'electra' in model_name or 'albert' in model_name:
            self.bert_module = AutoModel.from_pretrained(bert_dir, **kwargs)
        else:
            self.bert_module = BertModel.from_pretrained(bert_dir, **kwargs)
        self.bert_config = self.bert_module.config

    @staticmethod
    def _init_weights(blocks, **kwargs):
        """与 Bert 保持一致的初始化：Linear 偏置置 0、Embedding 正态、LayerNorm 置 1/0。"""
        initializer_range = kwargs.get('initializer_range', 0.02)
        for block in blocks:
            if block is None:
                continue
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    nn.init.normal_(module.weight, mean=0.0, std=initializer_range)
                    if module.padding_idx is not None:
                        with torch.no_grad():
                            module.weight[module.padding_idx].fill_(0)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)