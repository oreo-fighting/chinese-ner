# coding=utf-8
"""数据集。

原实现硬编码了 pinyin_ids / radical_ids 四个字段，一旦某个模型没开这两路特征
（比如基线），torch.tensor(None) 会直接崩。现在按特征里实际有的字段组 batch。
"""
import torch
from torch.utils.data import Dataset


class NerDataset(Dataset):
    def __init__(self, features):
        self.nums = len(features)
        self.token_ids = [torch.tensor(feature.token_ids).long() for feature in features]
        self.attention_masks = [torch.tensor(feature.attention_masks, dtype=torch.uint8)
                                for feature in features]
        self.token_type_ids = [torch.tensor(feature.token_type_ids).long() for feature in features]
        self.labels = [torch.tensor(feature.labels).long() for feature in features]
        self.pinyin_ids = self._maybe_tensor(features, 'pinyin_ids')
        self.radical_ids = self._maybe_tensor(features, 'radical_ids')

    @staticmethod
    def _maybe_tensor(features, attr):
        first = getattr(features[0], attr, None)
        if first is None:
            return None
        return [torch.tensor(getattr(feature, attr)).long() for feature in features]

    def __len__(self):
        return self.nums

    def __getitem__(self, item):
        batch = {
            'token_ids': self.token_ids[item],
            'attention_masks': self.attention_masks[item],
            'token_type_ids': self.token_type_ids[item],
            'labels': self.labels[item],
        }
        if self.pinyin_ids is not None:
            batch['pinyin_ids'] = self.pinyin_ids[item]
        if self.radical_ids is not None:
            batch['radical_ids'] = self.radical_ids[item]
        return batch