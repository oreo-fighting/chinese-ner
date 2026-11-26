# coding=utf-8
"""特征容器。拼音 / 部首是可选项，没开就是 None。"""


class BaseFeature:
    def __init__(self, token_ids, attention_masks, token_type_ids):
        self.token_ids = token_ids
        self.attention_masks = attention_masks
        self.token_type_ids = token_type_ids


class BertFeature(BaseFeature):
    def __init__(self, token_ids, attention_masks, token_type_ids,
                 pinyin_ids=None, radical_ids=None, labels=None):
        super(BertFeature, self).__init__(token_ids, attention_masks, token_type_ids)
        self.pinyin_ids = pinyin_ids
        self.radical_ids = radical_ids
        self.labels = labels

    def __repr__(self):
        return ('BertFeature(len=%d, pinyin=%s, radical=%s)'
                % (len(self.token_ids),
                   'on' if self.pinyin_ids is not None else 'off',
                   'on' if self.radical_ids is not None else 'off'))