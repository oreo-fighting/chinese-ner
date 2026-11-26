# Repository manifest

Generated from the archived directory tree. One row per run directory, so that a configuration can be located without guessing directory names.

`F1` is the token-span test score stored in each run's `metrics_test.json`. The manuscript reports character-span exact-count F1, recomputed from the archived per-sentence predictions; the line-by-line values for both bases are in `audit_20261116/verified_runs.csv`. Expect small differences between the two, not agreement to the last digit.

## Runs

| Corpus | Run directory | Seed | `metrics_test.json` | `predictions_test.json` | F1 (token-span) |
|---|---|---|---|---|---|
| cluener | `cluener/GlobalPointer_pytorch-main/outputs/cluener/seed_123` | 123 | yes | **no** | 79.30 |
| cluener | `cluener/GlobalPointer_pytorch-main/outputs/cluener/seed_456` | 456 | yes | **no** | 78.63 |
| cluener | `cluener/GlobalPointer_pytorch-main/outputs/cluener/seed_789` | 789 | yes | **no** | 79.35 |
| cluener | `cluener/checkpoints_cluener/seed_123/cluener_bert_crf` | 123 | yes | yes | 79.03 |
| cluener | `cluener/checkpoints_cluener/seed_123/cluener_bert_pinyin_crf` | 123 | yes | yes | 79.47 |
| cluener | `cluener/checkpoints_cluener/seed_123/cluener_bert_radical_crf` | 123 | yes | yes | 79.59 |
| cluener | `cluener/checkpoints_cluener/seed_123/cluener_concat_pinyin_radical` | 123 | yes | yes | 78.89 |
| cluener | `cluener/checkpoints_cluener/seed_123/cluener_gate_pinyin_radical` | 123 | yes | yes | 79.69 |
| cluener | `cluener/checkpoints_cluener/seed_123/cluener_ln_concat_pinyin_radical` | 123 | yes | yes | 79.42 |
| cluener | `cluener/checkpoints_cluener/seed_456/cluener_bert_crf` | 456 | yes | yes | 79.40 |
| cluener | `cluener/checkpoints_cluener/seed_456/cluener_bert_pinyin_crf` | 456 | yes | yes | 79.85 |
| cluener | `cluener/checkpoints_cluener/seed_456/cluener_bert_radical_crf` | 456 | yes | yes | 79.60 |
| cluener | `cluener/checkpoints_cluener/seed_456/cluener_concat_pinyin_radical` | 456 | yes | yes | 79.51 |
| cluener | `cluener/checkpoints_cluener/seed_456/cluener_gate_pinyin_radical` | 456 | yes | yes | 78.98 |
| cluener | `cluener/checkpoints_cluener/seed_456/cluener_ln_concat_pinyin_radical` | 456 | yes | yes | 78.93 |
| cluener | `cluener/checkpoints_cluener/seed_789/cluener_bert_crf` | 789 | yes | yes | 79.67 |
| cluener | `cluener/checkpoints_cluener/seed_789/cluener_bert_pinyin_crf` | 789 | yes | yes | 79.64 |
| cluener | `cluener/checkpoints_cluener/seed_789/cluener_bert_radical_crf` | 789 | yes | yes | 78.74 |
| cluener | `cluener/checkpoints_cluener/seed_789/cluener_concat_pinyin_radical` | 789 | yes | yes | 78.33 |
| cluener | `cluener/checkpoints_cluener/seed_789/cluener_gate_pinyin_radical` | 789 | yes | yes | 79.84 |
| cluener | `cluener/checkpoints_cluener/seed_789/cluener_ln_concat_pinyin_radical` | 789 | yes | yes | 78.57 |
| ichner | `ichner/GlobalPointer_pytorch-main/outputs/ich_ner/seed_123` | 123 | yes | yes | 83.08 |
| ichner | `ichner/GlobalPointer_pytorch-main/outputs/ich_ner/seed_456` | 456 | yes | **no** | 82.31 |
| ichner | `ichner/GlobalPointer_pytorch-main/outputs/ich_ner/seed_789` | 789 | yes | **no** | 82.65 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/bnd_seed_123/bert_crf` | 123 | yes | yes | 82.90 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/large_seed_123/bert_crf` | 123 | yes | yes | 84.16 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/large_seed_456/bert_crf` | 456 | yes | yes | 83.36 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/large_seed_789/bert_crf` | 789 | yes | yes | 83.08 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_123/bert_crf` | 123 | yes | yes | 83.41 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_123/scratch_crf` | 123 | yes | yes | 61.74 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_456/bert_crf` | 456 | yes | yes | 83.60 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-bert/checkpoints/seed_789/bert_crf` | 789 | yes | yes | 84.02 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_123/bert_bilstm_crf` | 123 | yes | yes | 82.85 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_456/bert_bilstm_crf` | 456 | yes | yes | 84.52 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-main/checkpoints/seed_789/bert_bilstm_crf` | 789 | yes | yes | 82.69 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_123/bert_pinyin_radical_crf` | 123 | yes | yes | 83.31 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_123/scratch_fusion` | 123 | yes | yes | 61.74 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_123/scratch_pinyin_radical_crf` | 123 | yes | yes | 61.98 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_456/bert_pinyin_radical_crf` | 456 | yes | yes | 83.31 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin-radical/checkpoints/seed_789/bert_pinyin_radical_crf` | 789 | yes | yes | 83.29 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_123/bert_pinyin_crf` | 123 | yes | yes | 83.07 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_456/bert_pinyin_crf` | 456 | yes | yes | 84.50 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-pinyin/checkpoints/seed_789/bert_pinyin_crf` | 789 | yes | yes | 83.84 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_123/bert_radical_crf` | 123 | yes | yes | 82.16 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_456/bert_radical_crf` | 456 | yes | yes | 82.46 |
| ichner | `ichner/pytorch_bert_bilstm_crf_ner-radical/checkpoints/seed_789/bert_radical_crf` | 789 | yes | yes | 83.44 |

## What is deliberately not included

- **Pretrained encoder weights and trained checkpoints.** No `.pt`/`.bin` file is archived. Reproducing a run requires the public encoders and retraining. This matches the Code availability statement in the manuscript.
- **5 of 46 run directories have test metrics but no per-sentence predictions.** All five are GlobalPointer runs; the manuscript states that five GlobalPointer prediction exports are absent.
- **Large regenerable intermediates** (`Dictionary.json`, `Dictionary_radical_simplified.json`, `*.pkl`) are excluded by `.gitignore`. The id mappings the pipeline actually consumes — `pinyin2id.json`, `radical2id.json` and `char2radical.json` — are included.
- **TensorBoard event files**, and a stale duplicate of the ICHNER dataset that had been left inside the CLUENER project tree. The authoritative copy is `ichner/GlobalPointer_pytorch-main/datasets/ich_ner/`.

## Directory layout

- `ichner` — 492 files
- `cluener` — 373 files
- `probes` — 13 files
- `audit_20261116` — 10 files
- `(root)` — 7 files
