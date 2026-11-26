# 中文 NER 字符级先验实验归档

2026年11月16日按本目录的数据、预测、训练日志重新核对。英文说明见 `README.md`，机器可读证据和只读核对脚本位于 `audit_20261116/`。

本研究的可支持结论是：在当前两个语料和训练协议下，主CRF比较未检出可靠正向收益。不能据此证明拼音/部首普遍无效、真实效应为零，或模型存在信息论上限。

## 目录

- `ichner/`：ICHNER数据、五个CRF仓库、大编码器与单seed诊断、GP历史输出。
- `cluener/`：CLUENER共享数据、六个CRF配置输出、GP历史输出。
- `probes/`：边界头与检索脚本。
- `RESULTS.md`：统一精度重算后的指标与明确限定的历史参考。
- `audit_20261116/`：逐run指标、原始核对记录和复核脚本。

模型权重与训练checkpoint不在本归档中，需另行获取。

## 数据与训练设置

| 数据集 | train文本/实体 | dev文本/实体 | test文本/实体 | CRF训练轮数 |
|---|---|---|---|---|
| ICHNER | 5940/17147 | 742/2041 | 744/2117 | 20 |
| CLUENER | 9674/21567 | 1074/2404 | 1343/3072 | 10 |

ICHNER测试切成754个CRF输入段。CLUENER的最终评估集是官方有标签dev，内部dev来自官方train。均不是直接使用官方无标签test。

主CRF比较各含6个配置、3个seed（123/456/789），共36次。ICHNER五个常规系统加大编码器；CLUENER基线、拼音、部首、concat、LN-concat和gate。另外6次GlobalPointer仅保留为历史参考。

CRF共同参数：batch16，max_seq_len128，BERT/head/CRF学习率5e-5/3e-4/1e-2，warmup0.1，梯度裁剪5.0，按验证F1选checkpoint。固定超参不等于各架构已充分单独调优。

## 已核实限制

1. ICHNER有一条train/test同文异标。对全部18次ICHNER主CRF运行一致剔除后，配置平均F1变化小于0.011个百分点，主要比较结论不变；原划分仍保留。
2. CLUENER GP分词映射丢弃train/dev/test的50/5/7个gold，原生test指标支持数3065，而CRF为3072；ICHNER GP123原生指标与字符导出也略有不同。不能把GP与CRF当作已统一口径的正式统计对照。
3. 缺5份GP逐句预测及模型权重。恢复服务器权重后可先重新导出评估；本次没有重训补齐。
4. 基线ICHNER seed123的args被后续检索覆盖，正式训练设置以匹配当前指标的完整训练日志为依据。原args不擅自覆盖。
5. 检索日志支持15项参数设置，最优83.55是在test上挑选的探索性结果，不是dev选参后的独立测试收益。
6. 边界头的91.2%与decoder的93.9%分母不同，不能直接比较；38.0%的mode参考由评估分布选出。部署F1下降已由预测核实，但这些诊断准确率还需恢复权重重算。
7. 部分单seed辅助记录没有原始计数输出，不能说所有诊断已复现。单seed标准差不记作0。

## 环境与模型

原训练环境记录见 `requirements.txt`。权重未随归档提供。`pytorch-crf`是发行包名，`torchcrf`是import名。

从各模型仓库执行时，BERT路径应指向其上一级的 `model_hub/chinese-bert-wwm-ext`。GP仓库在当前归档已展平，不要再进入一个不存在的同名子目录；其 `config.py` 中的旧 `bert_path` 需要先调整，详见下文。

ICHNER缺少正式pkl缓存，首次训练必须重建；CLUENER已带缓存。本次未启动任何训练。

### ICHNER单模型

```bash
cd ichner/pytorch_bert_bilstm_crf_ner-bert
python main.py --seed 123 --epoch 20 --rebuild_features True \
  --bert_dir ../model_hub/chinese-bert-wwm-ext \
  --output_dir ./checkpoints/seed_123 --log_dir ./logs/seed_123
```

大编码器时改为 `--bert_dir ../model_hub/chinese-roberta-wwm-ext-large`，另设输出目录。其他常规CRF仓库的特征开关由variant文件决定。

### CLUENER六组

```bash
cd cluener
python run_cluener.py --seeds 123 456 789 --epoch 10
```

现有脚本在音形仓库切换配置并独立保存各seed结果。不要把未指定数据路径、使用各仓库旧默认数据的单模型命令当作正式CLUENER复现命令。

### GlobalPointer历史协议

先将对应GP仓库 `config.py` 中 `common` 的 `bert_path` 设置为 `../model_hub/chinese-bert-wwm-ext`。现有 `train.py` 没有 `--bert_path` 参数，不能用不存在的参数覆盖它。本次未改动该历史训练配置。

```bash
cd cluener/GlobalPointer_pytorch-main
python train.py --exp_name cluener --seed 123 --epochs 15 \
  --output_suffix seed_123
```

该命令以先恢复权重并调整配置路径为前提，仅说明历史训练参数，不代表已修复标签映射或评估口径。正式跨模型对比前必须解决上述限制。

## 统计与复核

`RESULTS.md`的CRF汇总从预测计数先算未舍入分数，再算均值、样本标准差和配对检验，最后舍入。旧版从4位小数指标二次计算可能带来0.01点差异。

每个语料5项主CRF基线比较，使用Holm校正；ICHNER部首原始p约0.04025，校正约0.20123。非显著不等于等效。GP不参与这一检验族。

```bash
python audit_20261116/audit_final.py --root . --output_dir audit_20261116
python audit_20261116/audit_gp_tokens.py --root . \
  --vocab /path/to/chinese-bert-wwm-ext/vocab.txt --output_dir audit_20261116
```

第二个脚本使用tokenizers复现WordPiece标签映射，不加载训练权重。核对材料不是模型checkpoint的替代品。
