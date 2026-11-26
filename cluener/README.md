# CLUENER 实验归档

本文件于2026年11月16日更新，替代旧工作区说明。共享数据在 `data/cluener/`，正式输出在 `checkpoints_cluener/seed_<seed>/`。

## 数据

| 划分 | 文本数 | 实体数 | 来源 |
|---|---:|---:|---|
| train | 9674 | 21567 | 官方train内部划分 |
| dev | 1074 | 2404 | 官方train内部留出 |
| test | 1343 | 3072 | 官方有标签dev，保留作最终评估 |

CRF测试gold共3072个实体，三份划分未发现精确同文交集。train有2对重叠实体，dev/test没有。不是官方无标签test成绩，也不能宣称跨论文同一划分直接可比。

## 正式CRF实验

六组为基线、拼音、部首、concat、LN-concat和门控；seed为123/456/789。实际训练10轮，不是20轮。

batch16、max_seq_len128、BERT/head/CRF学习率5e-5/3e-4/1e-2、warmup0.1、梯度裁剪5.0。缓存pkl已提供，模型权重未提供。

```bash
python run_cluener.py --seeds 123 456 789 --epoch 10
```

脚本使用音形仓库统一切换特征开关，数据路径明确指向共享 `data/cluener`。从模型仓库单独运行时要保留这一数据路径，不能误用仓库默认ICHNER路径。BERT权重放在 `model_hub/chinese-bert-wwm-ext`。

40份CRF结果中的这18份已逐句核对当前gold，并重算P/R/F1。均值和样本标准差使用未舍入计数分数后再舍入，因此个别值与旧汇总差0.01点。

## GlobalPointer限制

历史GP训练15轮、lr2e-5、batch16、512-token上限。其WordPiece映射会跳过不能对齐token边界的实体；已复现train/dev/test丢弃50/5/7个gold，原生test支持数为3065，而非3072。

三个GP seed均缺字符级逐句预测，且此归档不含训练权重。本次未修好并重跑GP，原始数值仅保留为有明确口径限制的历史参考。不能据这些数值作正式CRF/GP配对检验或断言解码器优劣。

当前GP目录已展平，命令路径是 `GlobalPointer_pytorch-main`，不是同名双层目录。配置里的旧相对BERT路径不适用于展平布局；恢复权重后先在该仓库 `config.py` 将 `common` 的 `bert_path` 改为 `../model_hub/chinese-bert-wwm-ext`。训练脚本不支持 `--bert_path` 参数。本次没有改动历史配置；训练时还要传 `--exp_name cluener`，不能沿用其旧ICHNER默认值。

最新指标见上一级 `RESULTS.md`；详细核对和剩余事项见上一级 `paper/audit_notes.md`。
