| model | seed | P | R | F1 | sent_em | 说明 |
|---|---|---|---|---|---|---|
| cluener_bert_crf | 789 | 0.7839 | 0.8099 | 0.7967 | 0.5726 | ① BERT+CRF（主基线） |
| cluener_bert_pinyin_crf | 789 | 0.7840 | 0.8092 | 0.7964 | 0.5696 | ② BERT+拼音 |
| cluener_bert_radical_crf | 789 | 0.7687 | 0.8070 | 0.7874 | 0.5585 | ③ BERT+部首 |
| cluener_concat_pinyin_radical | 789 | 0.7777 | 0.7891 | 0.7833 | 0.5547 | ④ 拼音+部首直接拼（去门控） |
| cluener_ln_concat_pinyin_radical | 789 | 0.7717 | 0.8001 | 0.7857 | 0.5592 | ⑥ 拼音+部首 归一化后拼接 |
| cluener_gate_pinyin_radical | 789 | 0.7869 | 0.8102 | 0.7984 | 0.5532 | ⑤ 拼音+部首+门控（我们的） |
