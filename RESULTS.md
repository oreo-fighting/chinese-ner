# 已核对的实验结果

2026年11月16日按本归档重算。分数单位为百分数，差值单位为百分点。
CRF先从逐句预测计算未舍入P/R/F1，再算均值、样本标准差和检验，最后舍入。
与旧版从4位小数指标再次计算的结果相比，部分显示值相差0.01；不是重新训练。

主比较为36次CRF运行，每个语料6配置、3seed。另6次GP仅作非统一评估口径的历史参考。
四份单seed辅助记录单独列示。没有把单seed的标准差写作0。

## ICHNER 主CRF对照

| 配置 | P均值 | R均值 | F1均值 ± 样本SD | 123 / 456 / 789 | 差值 | 原始p | Holm p |
|---|---:|---:|---:|---|---:|---:|---:|
| BERT-CRF | 83.39 | 83.97 | 83.68 ± 0.31 | 83.41 / 83.60 / 84.02 | -- | -- | -- |
| BERT-BiLSTM-CRF | 82.76 | 83.97 | 83.35 ± 1.01 | 82.85 / 84.52 / 82.69 | -0.32 | 0.67373 | 1.00000 |
| BERT-Pinyin-CRF | 82.85 | 84.79 | 83.80 ± 0.71 | 83.07 / 84.50 / 83.84 | +0.13 | 0.77331 | 1.00000 |
| BERT-Radical-CRF | 82.44 | 82.93 | 82.68 ± 0.67 | 82.16 / 82.46 / 83.44 | -0.99 | 0.04025 | 0.20123 |
| Gated fusion | 83.03 | 83.58 | 83.30 ± 0.01 | 83.31 / 83.31 / 83.29 | -0.37 | 0.18583 | 0.74331 |
| RoBERTa-large | 83.67 | 83.40 | 83.53 ± 0.56 | 84.16 / 83.36 / 83.08 | -0.14 | 0.80103 | 1.00000 |

## CLUENER 主CRF对照

| 配置 | P均值 | R均值 | F1均值 ± 样本SD | 123 / 456 / 789 | 差值 | 原始p | Holm p |
|---|---:|---:|---:|---|---:|---:|---:|
| BERT-CRF | 78.46 | 80.30 | 79.36 ± 0.32 | 79.03 / 79.40 / 79.67 | -- | -- | -- |
| BERT-Pinyin-CRF | 78.30 | 81.05 | 79.65 ± 0.19 | 79.47 / 79.85 / 79.64 | +0.29 | 0.20780 | 1.00000 |
| BERT-Radical-CRF | 77.95 | 80.73 | 79.31 ± 0.50 | 79.59 / 79.60 / 78.74 | -0.05 | 0.91674 | 1.00000 |
| Concat | 77.80 | 80.06 | 78.91 ± 0.59 | 78.89 / 79.51 / 78.33 | -0.45 | 0.41761 | 1.00000 |
| LN-Concat | 77.47 | 80.53 | 78.97 ± 0.43 | 79.42 / 78.93 / 78.57 | -0.39 | 0.46337 | 1.00000 |
| Gated fusion | 78.36 | 80.69 | 79.50 ± 0.46 | 79.69 / 78.98 / 79.84 | +0.14 | 0.70083 | 1.00000 |

每个语料有5项与基线的两侧配对t检验（df=2），Holm在各自的5项检验族内校正。
未检出显著正向差异；非显著不能解释为等效。3seed的方差和p值均不稳定。
固定测试集上的跨seed检验不包含测试文本抽样的不确定性。

## GlobalPointer历史参考

| 数据 | 原归档P均值 | 原归档R均值 | 原归档F1均值 ± 样本SD | 123 / 456 / 789 | 有效gold |
|---|---:|---:|---:|---|---:|
| ICHNER | 82.41 | 82.97 | 82.68 ± 0.39 | 83.08 / 82.31 / 82.65 | 2117 |
| CLUENER | 78.55 | 79.65 | 79.09 ± 0.40 | 79.30 / 78.63 / 79.35 | 3065 |

这些是保留的原生token-span结果，不与CRF填写差值或p值，也不用于宣称解码器优劣。
CLUENER的GP映射丢弃train/dev/test的50/5/7个gold，test支持数3065而非CRF的3072。
ICHNER GP123原生TP/FP/FN为1746/340/371，而字符预测导出重算为1747/341/370。
两者不混为一个三seed统计口径。其余5份GP预测缺失，本归档也未提供恢复所需权重。

## 单seed辅助记录

| 数据 | 记录 | seed | P | R | F1 | 标准差 |
|---|---|---:|---:|---:|---:|---|
| ICHNER | `Boundary head` | 123 | 82.34 | 83.47 | 82.90 | 不可估计 |
| ICHNER | `scratch_crf` | 123 | 67.26 | 57.06 | 61.74 | 不可估计 |
| ICHNER | `scratch_fusion` | 123 | 67.26 | 57.06 | 61.74 | 不可估计 |
| ICHNER | `scratch_pinyin_radical_crf` | 123 | 66.67 | 57.91 | 61.98 | 不可估计 |

`scratch_fusion`只是一份额外归档记录，不是主对照，也不等同于启用音形特征的配置。
scratch比较同时改变架构、容量和学习率，不是只去掉预训练的因果干预。
边界干预F1下降已由预测核对；91.2%与93.9%的诊断准确率分母不一致，不能直接比较。
检索最优83.55来自15个已记录设置中的test选优，不是dev选参后的独立测试成绩。

## 重复文本敏感性

统一剔除ICHNER唯一train/test同文异标的测试原文。18份主CRF预测均用相同规则处理。
剩余743原文、753段、2110实体，配置平均F1变化均小于0.011个百分点，主要结论未变。
原训练数据和原结果保留；这项检查不能将原始划分称为严格无泄漏。

| 配置 | 原始F1均值 | 剔除后F1均值 | 变化 |
|---|---:|---:|---:|
| BERT-CRF | 83.67553 | 83.66879 | -0.00674 |
| BERT-BiLSTM-CRF | 83.35249 | 83.34471 | -0.00778 |
| BERT-Pinyin-CRF | 83.80330 | 83.79704 | -0.00626 |
| BERT-Radical-CRF | 82.68424 | 82.67421 | -0.01002 |
| Gated fusion | 83.30196 | 83.29398 | -0.00798 |
| RoBERTa-large | 83.53464 | 83.52739 | -0.00725 |

详细数值见 `audit_20261116/duplicate_sensitivity.csv` 和 `final_archive_audit.json`。

## 逐run来源

| 数据 | 记录 | seed | 指标来源 | 目录 |
|---|---|---:|---|---|
| ICHNER | `GlobalPointer` | 123 | 原生token-span | `ichner/GlobalPointer_pytorch-main/outputs/ich_ner/seed_123` |
| ICHNER | `GlobalPointer` | 456 | 原生token-span | `ichner/GlobalPointer_pytorch-main/outputs/ich_ner/seed_456` |
| ICHNER | `GlobalPointer` | 789 | 原生token-span | `ichner/GlobalPointer_pytorch-main/outputs/ich_ner/seed_789` |
| ICHNER | `Boundary head` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/bnd_seed_123/bert_crf` |
| ICHNER | `RoBERTa-large` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/large_seed_123/bert_crf` |
| ICHNER | `RoBERTa-large` | 456 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/large_seed_456/bert_crf` |
| ICHNER | `RoBERTa-large` | 789 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/large_seed_789/bert_crf` |
| ICHNER | `bert_crf` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_123/bert_crf` |
| ICHNER | `scratch_crf` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_123/scratch_crf` |
| ICHNER | `bert_crf` | 456 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_456/bert_crf` |
| ICHNER | `bert_crf` | 789 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_789/bert_crf` |
| ICHNER | `bert_bilstm_crf` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_123/bert_bilstm_crf` |
| ICHNER | `bert_bilstm_crf` | 456 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_456/bert_bilstm_crf` |
| ICHNER | `bert_bilstm_crf` | 789 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_789/bert_bilstm_crf` |
| ICHNER | `bert_pinyin_crf` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_123/bert_pinyin_crf` |
| ICHNER | `bert_pinyin_crf` | 456 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_456/bert_pinyin_crf` |
| ICHNER | `bert_pinyin_crf` | 789 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_789/bert_pinyin_crf` |
| ICHNER | `bert_pinyin_radical_crf` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_123/bert_pinyin_radical_crf` |
| ICHNER | `scratch_fusion` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_123/scratch_fusion` |
| ICHNER | `scratch_pinyin_radical_crf` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_123/scratch_pinyin_radical_crf` |
| ICHNER | `bert_pinyin_radical_crf` | 456 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_456/bert_pinyin_radical_crf` |
| ICHNER | `bert_pinyin_radical_crf` | 789 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_789/bert_pinyin_radical_crf` |
| ICHNER | `bert_radical_crf` | 123 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_123/bert_radical_crf` |
| ICHNER | `bert_radical_crf` | 456 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_456/bert_radical_crf` |
| ICHNER | `bert_radical_crf` | 789 | 字符预测重算 | `ichner/pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_789/bert_radical_crf` |
| CLUENER | `cluener_bert_crf` | 123 | 字符预测重算 | `cluener/checkpoints_cluener/seed_123/cluener_bert_crf` |
| CLUENER | `cluener_bert_pinyin_crf` | 123 | 字符预测重算 | `cluener/checkpoints_cluener/seed_123/cluener_bert_pinyin_crf` |
| CLUENER | `cluener_bert_radical_crf` | 123 | 字符预测重算 | `cluener/checkpoints_cluener/seed_123/cluener_bert_radical_crf` |
| CLUENER | `cluener_concat_pinyin_radical` | 123 | 字符预测重算 | `cluener/checkpoints_cluener/seed_123/cluener_concat_pinyin_radical` |
| CLUENER | `cluener_gate_pinyin_radical` | 123 | 字符预测重算 | `cluener/checkpoints_cluener/seed_123/cluener_gate_pinyin_radical` |
| CLUENER | `cluener_ln_concat_pinyin_radical` | 123 | 字符预测重算 | `cluener/checkpoints_cluener/seed_123/cluener_ln_concat_pinyin_radical` |
| CLUENER | `cluener_bert_crf` | 456 | 字符预测重算 | `cluener/checkpoints_cluener/seed_456/cluener_bert_crf` |
| CLUENER | `cluener_bert_pinyin_crf` | 456 | 字符预测重算 | `cluener/checkpoints_cluener/seed_456/cluener_bert_pinyin_crf` |
| CLUENER | `cluener_bert_radical_crf` | 456 | 字符预测重算 | `cluener/checkpoints_cluener/seed_456/cluener_bert_radical_crf` |
| CLUENER | `cluener_concat_pinyin_radical` | 456 | 字符预测重算 | `cluener/checkpoints_cluener/seed_456/cluener_concat_pinyin_radical` |
| CLUENER | `cluener_gate_pinyin_radical` | 456 | 字符预测重算 | `cluener/checkpoints_cluener/seed_456/cluener_gate_pinyin_radical` |
| CLUENER | `cluener_ln_concat_pinyin_radical` | 456 | 字符预测重算 | `cluener/checkpoints_cluener/seed_456/cluener_ln_concat_pinyin_radical` |
| CLUENER | `cluener_bert_crf` | 789 | 字符预测重算 | `cluener/checkpoints_cluener/seed_789/cluener_bert_crf` |
| CLUENER | `cluener_bert_pinyin_crf` | 789 | 字符预测重算 | `cluener/checkpoints_cluener/seed_789/cluener_bert_pinyin_crf` |
| CLUENER | `cluener_bert_radical_crf` | 789 | 字符预测重算 | `cluener/checkpoints_cluener/seed_789/cluener_bert_radical_crf` |
| CLUENER | `cluener_concat_pinyin_radical` | 789 | 字符预测重算 | `cluener/checkpoints_cluener/seed_789/cluener_concat_pinyin_radical` |
| CLUENER | `cluener_gate_pinyin_radical` | 789 | 字符预测重算 | `cluener/checkpoints_cluener/seed_789/cluener_gate_pinyin_radical` |
| CLUENER | `cluener_ln_concat_pinyin_radical` | 789 | 字符预测重算 | `cluener/checkpoints_cluener/seed_789/cluener_ln_concat_pinyin_radical` |
| CLUENER | `GlobalPointer` | 123 | 原生token-span | `cluener/GlobalPointer_pytorch-main/outputs/cluener/seed_123` |
| CLUENER | `GlobalPointer` | 456 | 原生token-span | `cluener/GlobalPointer_pytorch-main/outputs/cluener/seed_456` |
| CLUENER | `GlobalPointer` | 789 | 原生token-span | `cluener/GlobalPointer_pytorch-main/outputs/cluener/seed_789` |
