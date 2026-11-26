# 服务器重训手册（2026-11 修订）

> **本次修订的原因**：原 `raw_data/process_ich.py` 用 `re.finditer` 把实体串重新匹配到句内
> 所有出现位置，导致标注被污染（详见文末"数据事故说明"）。数据已用
> `_tools/process_ich_fixed.py` 重建并校验（重叠 0、嵌套 0、位置自洽 0 错误），
> 旧的全部权重已删除。**以下流程在干净数据上重跑一遍即可。**

---

## 0. 环境

```bash
conda create -n ner21 python=3.8 -y
conda activate ner21
pip install -r requirements.txt
```

要求：Python 3.8 / torch 2.1.0+cu118 / transformers 4.29.2 / pytorch-crf 0.7.2 /
pypinyin 0.55.0 / numpy<2

把 `model_hub/chinese-bert-wwm-ext` 放在本目录下（已在包内，约 393 MB）。

---

## 1. 先校验数据（30 秒）

```bash
cd ~/new_model
python _tools/process_ich_fixed.py \
  --raw pytorch_bert_bilstm_crf_ner-bert/data/ich_ner/raw_data \
  --out /tmp/check
```

期望输出：

```
train  句  5940  实体  17147
dev    句   742  实体   2041
test   句   744  实体  2117
```

且校验表的 **重叠 = 0、嵌套 = 0、位置错 = 0**。若不是，停止排查。

---

## 2. 主实验（18 次）

删掉旧的 `final_data` 后 `main.py` 会自动重建特征；首次建议强制重建。

```bash
cd ~/new_model
python run_all.py --seeds 123 456 789 --rebuild_features True
```

分步跑法：

```bash
python run_all.py --seeds 123 --skip_gp
python run_all.py --seeds 456 --skip_gp
python run_all.py --seeds 789 --skip_gp
python run_all.py --seeds 123 456 789 --only global_pointer
```

产物：`checkpoints/seed_<seed>/<name>/` 下的 `best_model_state_dict.pt`、
`metrics_test.json`、`predictions_test.json`。

预计单卡 3090：约 12–16 小时。

---

## 3. 融合方式消融（9 次）

```bash
bash run_concat_ablation.sh
```

三档：直接拼接、逐流 LayerNorm 后拼接、门控。预计 6–8 小时。

---

## 4. 融合接入 GlobalPointer（3 次）

```bash
bash run_gp_fused.sh
```

预计 3–4 小时。

---

## 5. 汇总与分层分析

```bash
# 主结果汇总
python run_all.py --seeds 123 456 789 --summarize_only

# 六系统稀有度分层
python _tools/tier3_by_system.py

# 六系统全对比（含 GP）
python _tools/stratified_eval.py --seeds 123 456 789 \
  --pred CRF=pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_{seed}/bert_crf/predictions_test.json \
  --pred BiLSTM=pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_{seed}/bert_bilstm_crf/predictions_test.json \
  --pred 拼音=pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_{seed}/bert_pinyin_crf/predictions_test.json \
  --pred 部首=pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_{seed}/bert_radical_crf/predictions_test.json \
  --pred 本文=pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_{seed}/bert_pinyin_radical_crf/predictions_test.json \
  --pred GP=GlobalPointer_pytorch-main/GlobalPointer_pytorch-main/outputs/ich_ner/seed_{seed}/predictions_test.json \
  --train pytorch_bert_bilstm_crf_ner-bert/data/ich_ner/mid_data/train.json \
  --out stratified_ich_6way.md

# 稀有度阈值扫描
for thr in 3 5 10 20; do
  python _tools/stratified_eval.py --seeds 123 456 789 \
    --pred 基线=pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_{seed}/bert_crf/predictions_test.json \
    --pred 本文=pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_{seed}/bert_pinyin_radical_crf/predictions_test.json \
    --train pytorch_bert_bilstm_crf_ner-bert/data/ich_ner/mid_data/train.json \
    --rare_thr $thr --out sweep_ich_thr$thr.md
done
```

**注意**：ICH 是单标签 BIO，结构上不含重叠嵌套，**不要再对该数据集报结构分层结论**。

---

## 6. 回收清单

| 路径 | 内容 | 体积 |
|---|---|---|
| `checkpoints/seed_*/<name>/metrics_test.json` | 指标 | 小 |
| `checkpoints/seed_*/<name>/predictions_test.json` | 预测（分层分析必需） | 每份约 0.4 MB |
| `GlobalPointer_.../outputs/ich_ner/seed_*/` | GP 的以上两类 | 小 |
| `logs*/` | 训练日志 | 小 |
| `summary_*.md/csv`、`stratified_*.md`、`sweep_*.md` | 汇总 | 小 |
| `best_model_state_dict.pt` | 权重（可选） | 每个约 400 MB |

**优先只回收 JSON 与日志**（几十 MB），权重需要时再单独取。

---

## 7. 预计总时长

| 阶段 | 次数 | 3090 单卡 |
|---|---|---|
| 主实验 | 18 | 12–16 h |
| 融合消融 | 9 | 6–8 h |
| GP 融合 | 3 | 3–4 h |
| **合计** | **30** | **约 21–28 h** |

---

## 附：数据事故说明

原始发布数据为字符级 BIO（每字一个标签）。原预处理脚本在把 BIO 转成 span 格式时，
用 `re.finditer(re.escape(ent), text)` 定位实体，把实体串在句内**所有**出现位置
都标了一遍，造成三类问题：

1. 同一实体重复标注（train 多 427 个、test 多 57 个）；
2. 短实体被塞进长实体内部，产生不存在的嵌套（全量 1,041 个）；
3. 短实体与长实体共享起点，产生不存在的重叠（全量 2,058 个）。

例：`自宋代起，宋锦便取代了……` 中句尾另有一个「宋」被标为 Time，
于是句首的「宋代」被拆出「宋」、`宋锦` 内被插入一个「宋」，
形成 1 处假嵌套与 1 处假重叠。

修正后按字符下标直接还原 span，实测重叠 = 0、嵌套 = 0、位置自洽 100%，
实体总数与官方发布版吻合（本文 21,205 / 官方 21,244，差异来自切分时的去重）。