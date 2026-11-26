# ICHNER 实验归档

本文件于2026年11月16日更新，替代旧工作区的说明。正式依据是本目录的冻结数据和保存输出，不是旧切分统计。

## 数据

| 划分 | 原文数 | 实体数 |
|---|---:|---:|
| train | 5940 | 17147 |
| dev | 742 | 2041 |
| test | 744 | 2117 |

`_fixed_mid_data/`与五个CRF仓库的mid_data内容一致。原始测试切为754个CRF段。旧README中的752段、2037个test实体、数据存在嵌套及95%表示上限等论述来自旧转换错误，不适用于当前数据。

训练/测试有1条同文异标。核对脚本对5个常规CRF系统和大编码器的全部18次预测一致剔除该句，剩753段/2110实体，配置平均F1变化不足0.011点，主要比较结论未变。原始划分和结果不覆盖。

## 配置与结果

五个常规仓库分别是BERT-CRF、BiLSTM、拼音、部首和音形门控。大编码器在BERT仓库使用独立 `large_seed_*` 输出。主CRF配置共6组、3seed。

预训练CRF主实验20轮；batch16；max_seq_len128；BERT/head/CRF学习率5e-5/3e-4/1e-2；按验证F1选模型。scratch控制使用128维随机字符嵌入和1e-3的embedding/head学习率，不是等容量预训练消融。

正式pkl未随包提供，重训时需 `--rebuild_features True`。从各CRF仓库运行时，模型路径为 `../model_hub/chinese-bert-wwm-ext`，实际权重需自行恢复到该位置。

```bash
cd pytorch_bert_bilstm_crf_ner-bert
python main.py --seed 123 --epoch 20 --rebuild_features True \
  --output_dir ./checkpoints/seed_123 --log_dir ./logs/seed_123 \
  --bert_dir ../model_hub/chinese-bert-wwm-ext
```

已有结果在 `checkpoints/seed_<seed>/<model_name>/`。ICHNER基线seed123的args被后续检索覆盖；以当前指标对应的完整训练日志为准，原记录保留。

## 不要混用的证据

- GP原生token-span指标与字符预测未完全统一；123有导出，456/789缺逐句预测。只作历史参考，不参加主CRF配对检验。
- 检索在test扫描参数并取最大值；现有日志支持15项设置，不是完整30项网格。83.55只能称探索性最高test分数。
- 边界诊断的head与decoder准确率分母不同；部署F1下降已经核实，不代表“已证明边界头只重复CRF信息”。
- `_ablation/`、旧工具脚本及仓库内部README保留历史记录，可能包含旧路径或旧实验口径，不替代根目录的核对说明。

最新指标见上一级 `RESULTS.md`；详细问题、证据和剩余事项见上一级 `paper/audit_notes.md`。
