# Character-Level Priors for Chinese NER — Experimental Archive

Archive for the manuscript:

> **Do Character-Level Priors Help Chinese Named Entity Recognition? A Controlled Multi-Seed Study**

This repository contains the training code, frozen data partitions, training logs, per-run metrics and
per-sentence predictions behind every number reported in the paper, together with the read-only
verification scripts used to recompute them.

**Scope of the finding.** Under one shared implementation and one shared training protocol, no tested
configuration significantly outperforms the BERT-CRF baseline on either corpus. This does not show that
phonetic or radical features are universally ineffective, that the true effect is zero, or that the models
have an information-theoretic ceiling.

---

## Headline results

Test-set F1 (mean ± sample s.d. over seeds 123/456/789). Significance from paired *t*-tests on
seed-matched differences, Holm-corrected within each corpus's five-test family.

**ICHNER** (baseline BERT-CRF 83.68 ± 0.31)

| Configuration | F1 | ΔF1 | p (Holm) |
|---|---|---|---|
| Pinyin | 83.80 ± 0.71 | +0.13 | 0.773 |
| BERT-CRF (baseline) | 83.68 ± 0.31 | — | — |
| RoBERTa-large | 83.53 ± 0.56 | −0.14 | 0.801 |
| BiLSTM-CRF | 83.35 ± 1.01 | −0.32 | 0.674 |
| Gated fusion | 83.30 ± 0.01 | −0.37 | 0.186 |
| Radical | 82.68 ± 0.67 | −0.99 | 0.201 (raw 0.040) |
| GlobalPointer (historical, non-harmonized) | 82.68 ± 0.39 | — | excluded |

**CLUENER** (baseline BERT-CRF 79.36 ± 0.32)

| Configuration | F1 |
|---|---|
| Pinyin | 79.65 ± 0.19 |
| Gated fusion | 79.50 ± 0.46 |
| BERT-CRF (baseline) | 79.36 ± 0.32 |
| Radical | 79.31 ± 0.50 |
| GlobalPointer (historical, non-harmonized) | 79.09 ± 0.40 |
| LayerNorm-concat | 78.97 ± 0.43 |
| Concat | 78.91 ± 0.59 |

No CLUENER comparison reaches p < 0.2.

---

## Repository layout

| Path | Contents |
|---|---|
| `ichner/` | ICHNER partitions, five CRF variants, the RoBERTa-large run, and the historical GlobalPointer code |
| `cluener/` | CLUENER partitions, six CRF configurations, per-run records under `checkpoints_cluener/`, historical GlobalPointer code |
| `probes/` | Scripts for the boundary-head probe and the retrieval (kNN) probe |
| `audit_20261116/` | Verification scripts and machine-readable evidence (46 per-run `metrics_test.json`, recomputed scores, manifests) |
| `MANIFEST.md` | Generated inventory mapping every run directory to its configuration, seeds and artefacts |
| `RESULTS.md` | Recomputed metrics and tables, in Chinese |
| `README.zh.md` | Fuller internal notes on setup and limitations, in Chinese |

Per-run records: **46** `metrics_test.json`, **41** per-sentence prediction files, **64** training logs.

---

## What is not included

These omissions are stated in the manuscript's Code availability section and are reproduced here for
consistency:

| Not included | Reason |
|---|---|
| Pretrained encoder weights (`chinese-bert-wwm-ext`, `chinese-roberta-wwm-ext-large`) | Publicly available from the original model releases; place them under `model_hub/` |
| Trained checkpoints | Not archived |
| Five of the six GlobalPointer per-sentence prediction exports | Only the ICHNER seed-123 export was retained; the 5 missing exports are ICHNER seeds 456/789 and CLUENER seeds 123/456/789 |

The ICHNER BERT-CRF seed-123 `args.json` was overwritten by a later retrieval evaluation. The training
arguments were therefore reconstructed from the matching completed training-log section; the original
`args.json` was not overwritten or edited.

---

## Environment

Recorded training environment: **Python 3.8 / PyTorch 2.1.0+cu118 / CUDA 11.8**. See `requirements.txt`.

```bash
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Two pitfalls:

- The distribution is named `pytorch-crf`, but the import name is `torchcrf`. A different PyPI project
  called `torchcrf` (1.x) has a different API.
- `numpy` must be `< 2`, otherwise torch 2.1 raises *"compiled using NumPy 1.x cannot be run in NumPy 2.0"*.

When running the variant repositories, point the encoder path to `model_hub/chinese-bert-wwm-ext`.

---

## Reproducing the reported numbers

The scores in the paper are recomputed from raw prediction counts, unrounded, before averaging,
computing sample standard deviations or running the paired tests. Recomputing from the stored 4-decimal
metric files can differ by about 0.01 F1 points.

```bash
python audit_20261116/audit_final.py --root . --output_dir audit_20261116
```

This regenerates `verified_runs.csv` and `final_archive_audit.json`, the exact-count evidence used for the
paper's tables. A second, independent script reproduces the WordPiece label-mapping audit for
GlobalPointer:

```bash
python audit_20261116/audit_gp_tokens.py --root . \
  --vocab /path/to/chinese-bert-wwm-ext/vocab.txt --output_dir audit_20261116
```

It uses `tokenizers` to replay the mapping and does **not** load training weights. The audit material is
not a substitute for model checkpoints.

---

## Training

```bash
# ICHNER, single variant
cd ichner/pytorch_bert_bilstm_crf_ner-bert
python main.py --seed 123 --epoch 20 --rebuild_features True \
  --bert_dir ../model_hub/chinese-bert-wwm-ext \
  --output_dir ./checkpoints/seed_123 --log_dir ./logs/seed_123

# CLUENER, six configurations x three seeds
cd cluener
python run_cluener.py --seeds 123 456 789 --epoch 10
```

Shared CRF settings: batch size 16, `max_seq_len` 128, learning rates 5e-5 (BERT) / 3e-4 (head) / 1e-2 (CRF),
warmup 0.1, gradient clipping 5.0, checkpoint selection on validation F1. ICHNER trains for 20 epochs;
CLUENER for 10. **Fixed hyperparameters are not the same as per-architecture tuning**, and the paper does
not claim the configurations are individually optimal.

Neither corpus ships with a committed `.pkl` cache, so the first training run rebuilds features for
ICHNER and for CLUENER alike. Larger intermediate files (`Dictionary*.json`, `*.pkl`) were excluded to
keep the repository small and are regenerated by the preparation scripts; the id mappings the pipeline
consumes (`pinyin2id.json`, `radical2id.json`, `char2radical.json`) are included.

---

## Data

Both corpora are public and are **not** the work of the authors. Partitions here are the exact ones used
in the paper; please obtain the official releases and observe their licenses:

- **ICHNER** — intangible cultural heritage NER corpus, https://doi.org/10.6084/m9.figshare.28658555
  (reference [14] in the manuscript).
- **CLUENER** — Chinese fine-grained NER benchmark, https://github.com/CLUEbenchmark/CLUENER2020
  (reference [15] in the manuscript).

---

## Known limitations carried by this archive

These are disclosed in the paper and are not artefacts of packaging. See `README.zh.md` for detail.

1. **One ICHNER train/test duplicate.** Excluding it across all 18 ICHNER runs moves every configuration's
   mean F1 by less than 0.011 points and changes no conclusion. The original split is retained.
2. **GlobalPointer is not comparable to CRF.** Its token-span mapping drops 50 / 5 / 7 gold mentions from
   the CLUENER train/dev/test splits (3,065 vs 3,072 supports), and the ICHNER seed-123 native metrics
   differ slightly from its character-level export. GlobalPointer rows are descriptive references and are
   excluded from the paired tests.
3. **The retrieval prior was selected on the evaluation split.** The best recorded setting (F1 83.55,
   +0.14) is a best-on-test figure and is reported as exploratory, not as a final-test estimate.
4. **Boundary diagnostics use unequal denominators.** The auxiliary head is scored at all gold starts while
   the decoder is scored only where a decoded entity begins. The two accuracies are therefore not reported
   as a comparison. The deployment decrease (F1 83.41 to 82.90, 20 fewer correct mentions) is independent
   of this issue and is verified from saved predictions.

---

## License

Code in this repository is released under the MIT License; see `LICENSE`.

Data files derived from ICHNER and CLUENER retain their original licenses and are included only as the
frozen partitions used in the paper. If you redistribute them, check the terms of the original releases.

---

## Citation

If you use this archive, please cite the manuscript. A machine-readable citation will be added at
publication.