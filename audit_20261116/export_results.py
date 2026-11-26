"""Export documentation and compact supplements from the read-only archive audit."""
import argparse
import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {
    "ICHNER": [
        "bert_crf", "bert_bilstm_crf", "bert_pinyin_crf", "bert_radical_crf",
        "bert_pinyin_radical_crf", "RoBERTa-large",
    ],
    "CLUENER": [
        "cluener_bert_crf", "cluener_bert_pinyin_crf", "cluener_bert_radical_crf",
        "cluener_concat_pinyin_radical", "cluener_ln_concat_pinyin_radical",
        "cluener_gate_pinyin_radical",
    ],
}
LABELS = {
    "bert_crf": "BERT-CRF", "bert_bilstm_crf": "BERT-BiLSTM-CRF",
    "bert_pinyin_crf": "BERT-Pinyin-CRF", "bert_radical_crf": "BERT-Radical-CRF",
    "bert_pinyin_radical_crf": "Gated fusion", "RoBERTa-large": "RoBERTa-large",
    "cluener_bert_crf": "BERT-CRF", "cluener_bert_pinyin_crf": "BERT-Pinyin-CRF",
    "cluener_bert_radical_crf": "BERT-Radical-CRF",
    "cluener_concat_pinyin_radical": "Concat",
    "cluener_ln_concat_pinyin_radical": "LN-Concat",
    "cluener_gate_pinyin_radical": "Gated fusion",
}


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(audit_path, output):
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    root = Path(report["archive"])
    output.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 已核对的实验结果",
        "",
        "2026年11月16日按本归档重算。分数单位为百分数，差值单位为百分点。",
        "CRF先从逐句预测计算未舍入P/R/F1，再算均值、样本标准差和检验，最后舍入。",
        "与旧版从4位小数指标再次计算的结果相比，部分显示值相差0.01；不是重新训练。",
        "",
        "主比较为36次CRF运行，每个语料6配置、3seed。另6次GP仅作非统一评估口径的历史参考。",
        "四份单seed辅助记录单独列示。没有把单seed的标准差写作0。",
        "",
    ]
    sensitivity = []
    for corpus, models in MODELS.items():
        lines += [
            "## " + corpus + " 主CRF对照",
            "",
            "| 配置 | P均值 | R均值 | F1均值 ± 样本SD | 123 / 456 / 789 | 差值 | 原始p | Holm p |",
            "|---|---:|---:|---:|---|---:|---:|---:|",
        ]
        for model in models:
            entry = report["comparisons"][corpus][model]
            runs = sorted(
                [r for r in report["runs"] if r["corpus"] == corpus and r["model"] == model],
                key=lambda r: r["seed"],
            )
            assert len(runs) == 3 and all(r["gold_text_alignment"] is True for r in runs)
            p, r = [
                statistics.mean(x["recomputed"][metric] for x in runs) * 100
                for metric in ("precision", "recall")
            ]
            seeds = " / ".join(f"{v:.2f}" for v in entry["f1_exact_percent"])
            difference = f"{entry['difference_vs_baseline']:+.2f}" if "difference_vs_baseline" in entry else "--"
            raw_p = f"{entry['paired_p_exact_or_counts']:.5f}" if "holm_p" in entry else "--"
            holm_p = f"{entry['holm_p']:.5f}" if "holm_p" in entry else "--"
            lines.append(
                f"| {LABELS[model]} | {p:.2f} | {r:.2f} | "
                f"{entry['mean']:.2f} ± {entry['sample_sd']:.2f} | {seeds} | "
                f"{difference} | {raw_p} | {holm_p} |"
            )
            if corpus == "ICHNER":
                reduced = entry["overlap_exclusion"]
                sensitivity.append({
                    "model": model, "original_mean_f1_percent": entry["mean"],
                    "excluded_mean_f1_percent": reduced["mean"],
                    "change_percentage_points": reduced["mean"] - entry["mean"],
                    "original_holm_p": entry.get("holm_p", ""),
                    "excluded_holm_p": reduced.get("holm_p_among_available", ""),
                    "excluded_f1_seed_123": reduced["f1_percent"][0],
                    "excluded_f1_seed_456": reduced["f1_percent"][1],
                    "excluded_f1_seed_789": reduced["f1_percent"][2],
                    "remaining_raw_texts": 743, "remaining_segments": 753,
                    "remaining_gold": 2110,
                })
        lines += [""]
    lines += [
        "每个语料有5项与基线的两侧配对t检验（df=2），Holm在各自的5项检验族内校正。",
        "未检出显著正向差异；非显著不能解释为等效。3seed的方差和p值均不稳定。",
        "固定测试集上的跨seed检验不包含测试文本抽样的不确定性。",
        "",
        "## GlobalPointer历史参考",
        "",
        "| 数据 | 原归档P均值 | 原归档R均值 | 原归档F1均值 ± 样本SD | 123 / 456 / 789 | 有效gold |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for corpus in MODELS:
        runs = sorted(
            [r for r in report["runs"] if r["corpus"] == corpus and r["model"] == "GlobalPointer"],
            key=lambda r: r["seed"],
        )
        p, r = [
            statistics.mean(x["stored_metrics"][metric] for x in runs) * 100
            for metric in ("precision", "recall")
        ]
        entry = report["comparisons"][corpus]["GlobalPointer"]
        seeds = " / ".join(f"{v:.2f}" for v in entry["f1_exact_percent"])
        lines.append(
            f"| {corpus} | {p:.2f} | {r:.2f} | {entry['mean']:.2f} ± "
            f"{entry['sample_sd']:.2f} | {seeds} | {runs[0]['stored_support']} |"
        )
    lines += [
        "",
        "这些是保留的原生token-span结果，不与CRF填写差值或p值，也不用于宣称解码器优劣。",
        "CLUENER的GP映射丢弃train/dev/test的50/5/7个gold，test支持数3065而非CRF的3072。",
        "ICHNER GP123原生TP/FP/FN为1746/340/371，而字符预测导出重算为1747/341/370。",
        "两者不混为一个三seed统计口径。其余5份GP预测缺失，本归档也未提供恢复所需权重。",
        "",
        "## 单seed辅助记录",
        "",
        "| 数据 | 记录 | seed | P | R | F1 | 标准差 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    auxiliary = [r for r in report["runs"] if r["model"].startswith("scratch") or r["model"] == "Boundary head"]
    assert len(auxiliary) == 4
    for run in auxiliary:
        metrics = run["recomputed"]
        lines.append(
            f"| {run['corpus']} | `{run['model']}` | {run['seed']} | "
            f"{metrics['precision'] * 100:.2f} | {metrics['recall'] * 100:.2f} | "
            f"{metrics['f1'] * 100:.2f} | 不可估计 |"
        )
    lines += [
        "",
        "`scratch_fusion`只是一份额外归档记录，不是主对照，也不等同于启用音形特征的配置。",
        "scratch比较同时改变架构、容量和学习率，不是只去掉预训练的因果干预。",
        "边界干预F1下降已由预测核对；91.2%与93.9%的诊断准确率分母不一致，不能直接比较。",
        "检索最优83.55来自15个已记录设置中的test选优，不是dev选参后的独立测试成绩。",
        "",
        "## 重复文本敏感性",
        "",
        "统一剔除ICHNER唯一train/test同文异标的测试原文。18份主CRF预测均用相同规则处理。",
        "剩余743原文、753段、2110实体，配置平均F1变化均小于0.011个百分点，主要结论未变。",
        "原训练数据和原结果保留；这项检查不能将原始划分称为严格无泄漏。",
        "",
        "| 配置 | 原始F1均值 | 剔除后F1均值 | 变化 |",
        "|---|---:|---:|---:|",
    ]
    for row in sensitivity:
        lines.append(
            f"| {LABELS[row['model']]} | {row['original_mean_f1_percent']:.5f} | "
            f"{row['excluded_mean_f1_percent']:.5f} | {row['change_percentage_points']:+.5f} |"
        )
    lines += [
        "",
        "详细数值见 `audit_20261116/duplicate_sensitivity.csv` 和 `final_archive_audit.json`。",
        "",
        "## 逐run来源",
        "",
        "| 数据 | 记录 | seed | 指标来源 | 目录 |",
        "|---|---|---:|---|---|",
    ]
    manifest = []
    for run in report["runs"]:
        historical = run["model"] == "GlobalPointer"
        relative = Path(run["path"]).parent.relative_to(root).as_posix()
        lines.append(
            f"| {run['corpus']} | `{run['model']}` | {run['seed']} | "
            f"{'原生token-span' if historical else '字符预测重算'} | `{relative}` |"
        )
        if "training_log_args" in run:
            manifest.append({
                "corpus": run["corpus"], "model": run["model"], "seed": run["seed"],
                "metrics_path": run["path"], "metrics_sha256": run["sha256"],
                "training_log": run["training_log"],
                "training_log_sha256": run["training_log_sha256"],
                "argument_source": "last completed training-log section matching current test P/R/F1",
                "training_args": run["training_log_args"],
                "saved_vs_log_differences": run.get("saved_vs_log_differences", {}),
            })
    assert len(manifest) == 40
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(output / "duplicate_sensitivity.csv", list(sensitivity[0]), sensitivity)
    (output / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Exported RESULTS.md, duplicate_sensitivity.csv and training_manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=HERE / "final_archive_audit.json")
    parser.add_argument("--output_dir", type=Path, default=HERE)
    args = parser.parse_args()
    main(args.audit, args.output_dir)
