| model | seed | P | R | F1 | sent_em | 说明 |
|---|---|---|---|---|---|---|
| cluener_bert_crf | 123 | 0.7822 | 0.7985 | 0.7903 | 0.5465 | ① BERT+CRF（主基线） |
| cluener_bert_pinyin_crf | 123 | 0.7834 | 0.8063 | 0.7947 | 0.5652 | ② BERT+拼音 |
| cluener_bert_radical_crf | 123 | 0.7902 | 0.8018 | 0.7959 | 0.5674 | ③ BERT+部首 |
| cluener_concat_pinyin_radical | 123 | 0.7731 | 0.8053 | 0.7889 | 0.5495 | ④ 拼音+部首直接拼（去门控） |
| cluener_ln_concat_pinyin_radical | 123 | 0.7798 | 0.8092 | 0.7942 | 0.5585 | ⑥ 拼音+部首 归一化后拼接 |
| cluener_gate_pinyin_radical | 123 | 0.7815 | 0.8128 | 0.7969 | 0.5570 | ⑤ 拼音+部首+门控（我们的） |
