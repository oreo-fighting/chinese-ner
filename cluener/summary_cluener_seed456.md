| model | seed | P | R | F1 | sent_em | 说明 |
|---|---|---|---|---|---|---|
| cluener_bert_crf | 456 | 0.7876 | 0.8005 | 0.7940 | 0.5637 | ① BERT+CRF（主基线） |
| cluener_bert_pinyin_crf | 456 | 0.7817 | 0.8161 | 0.7985 | 0.5763 | ② BERT+拼音 |
| cluener_bert_radical_crf | 456 | 0.7797 | 0.8132 | 0.7960 | 0.5689 | ③ BERT+部首 |
| cluener_concat_pinyin_radical | 456 | 0.7833 | 0.8073 | 0.7951 | 0.5622 | ④ 拼音+部首直接拼（去门控） |
| cluener_ln_concat_pinyin_radical | 456 | 0.7727 | 0.8066 | 0.7893 | 0.5599 | ⑥ 拼音+部首 归一化后拼接 |
| cluener_gate_pinyin_radical | 456 | 0.7822 | 0.7975 | 0.7898 | 0.5637 | ⑤ 拼音+部首+门控（我们的） |
