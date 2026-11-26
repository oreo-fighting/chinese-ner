"""Read the frozen archive without importing training code or changing results."""
import argparse
import collections
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository root
OUT = Path(__file__).resolve().parent
SEEDS = (123, 456, 789)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def entities(row, key):
    result = set()
    for kind, surface, start in row[key]:
        start = int(start)
        assert surface and row["text"][start:start + len(surface)] == surface
        result.add((kind, start, start + len(surface)))
    return result


def score(rows):
    counts = collections.Counter()
    typed = collections.defaultdict(collections.Counter)
    exact = 0
    for row in rows:
        gold, pred = entities(row, "gold"), entities(row, "pred")
        exact += gold == pred
        for name, values in (("tp", gold & pred), ("fp", pred - gold), ("fn", gold - pred)):
            counts[name] += len(values)
            for kind, _, _ in values:
                typed[kind][name] += 1
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return dict(
        tp=tp, fp=fp, fn=fn, support=tp + fn,
        precision=tp / (tp + fp) if tp + fp else 0,
        recall=tp / (tp + fn) if tp + fn else 0,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        sent_total=len(rows), sent_exact=exact,
        sent_em=exact / len(rows) if rows else 0,
        per_type={k: dict(v) for k, v in typed.items()},
    )


def map_rows(rows, raw):
    """Verify ordered segments against raw text and character-offset gold."""
    mapping = []
    raw_index = offset = 0
    for row in rows:
        source = raw[raw_index]
        text = row["text"]
        assert source["text"][offset:offset + len(text)] == text, (raw_index, offset)
        expected = {
            (label[1], label[2] - offset, label[3] - offset)
            for label in source["labels"]
            if offset <= label[2] and label[3] <= offset + len(text)
        }
        assert expected == entities(row, "gold"), ("gold mismatch", raw_index, offset)
        assert not any(
            label[2] < offset + len(text) < label[3] for label in source["labels"]
        ), ("entity crosses segment", raw_index)
        mapping.append((raw_index, offset))
        offset += len(text)
        if offset == len(source["text"]):
            raw_index += 1
            offset = 0
    assert raw_index == len(raw) and offset == 0, (raw_index, len(raw))
    return mapping


def paired_p(values, reference):
    differences = [a - b for a, b in zip(values, reference)]
    sd = statistics.stdev(differences)
    if sd == 0:
        return 1.0 if statistics.mean(differences) == 0 else 0.0
    assert len(differences) == 3
    t = abs(statistics.mean(differences)) / (sd / math.sqrt(3))
    # Exact two-sided t-distribution survival probability for df=2.
    return 1 - t / math.sqrt(2 + t * t)


def holm(values):
    ordered = sorted(values, key=values.get)
    result = {}
    previous = 0
    for i, key in enumerate(ordered):
        previous = max(previous, min(1, (len(ordered) - i) * values[key]))
        result[key] = previous
    return result


def log_args(path, stored):
    if not path or not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    marker = "args: "
    positions = [m.end() for m in re.finditer(re.escape(marker), text)]
    decoder = json.JSONDecoder()
    candidates = []
    for i, pos in enumerate(positions):
        args, _ = decoder.raw_decode(text[pos:])
        section = text[pos:positions[i + 1] if i + 1 < len(positions) else len(text)]
        tests = re.findall(
            r"\[test\] precision=([\d.]+) recall=([\d.]+) micro_f1=([\d.]+)", section)
        matches = any(
            tuple(float(v) for v in result) == tuple(stored[k] for k in
                                                    ("precision", "recall", "f1"))
            for result in tests
        )
        if matches and args.get("only_eval") == "False" and "训练结束" in section:
            candidates.append(args)
    return candidates[-1] if candidates else None


def get_log(metric_path, corpus):
    model = metric_path.parent.name
    run = metric_path.parent.parent.name
    if corpus == "CLUENER":
        return ROOT / "cluener/logs_cluener" / run / (model + ".log")
    repo = metric_path.parents[3]
    return repo / "logs" / run / (model + ".log")


def data_audit(folder):
    rows = {s: read(folder / (s + ".json")) for s in ("train", "dev", "test")}
    stats = {}
    for split, examples in rows.items():
        overlaps = 0
        for row in examples:
            for _, _, start, end, surface in row["labels"]:
                assert row["text"][start:end] == surface
            ordered = sorted((x[2], x[3]) for x in row["labels"])
            overlaps += sum(a[0] < b[1] and b[0] < a[1]
                            for i, a in enumerate(ordered) for b in ordered[i + 1:])
        stats[split] = {
            "path": str(folder / (split + ".json")),
            "sha256": digest(folder / (split + ".json")),
            "texts": len(examples),
            "entities": sum(len(x["labels"]) for x in examples),
            "overlapping_pairs": overlaps,
            "duplicate_text_rows": len(examples) - len({x["text"] for x in examples}),
        }
    intersections = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        common = {x["text"] for x in rows[a]} & {x["text"] for x in rows[b]}
        intersections[a + "/" + b] = [
            {"text": text, a: [x for x in rows[a] if x["text"] == text],
             b: [x for x in rows[b] if x["text"] == text]}
            for text in sorted(common)
        ]
    return rows, {"splits": stats, "text_overlap": intersections}


def main():
    report = {"archive": str(ROOT), "data": {}, "runs": [], "comparisons": {},
              "knn_sweep": [], "missing": [], "mismatches": [], "data_copies": []}
    raw = {}
    for corpus, folder in (
        ("ICHNER", ROOT / "ichner/_fixed_mid_data"),
        ("CLUENER", ROOT / "cluener/data/cluener/mid_data"),
    ):
        raw[corpus], report["data"][corpus] = data_audit(folder)
    for corpus, sub in (("ICHNER", "ichner"), ("CLUENER", "cluener")):
        for folder in sorted((ROOT / sub).glob("pytorch*/data/*/mid_data")):
            if not all((folder / (s + ".json")).exists() for s in ("train", "dev", "test")):
                continue
            status = {}
            for split in ("train", "dev", "test"):
                contents = read(folder / (split + ".json"))
                status[split] = contents == raw[corpus][split]
            report["data_copies"].append({"path": str(folder), "matches": status})
    for corpus, sub in (("ICHNER", "ichner"), ("CLUENER", "cluener")):
        duplicates = {x["text"] for x in report["data"][corpus]["text_overlap"]["train/test"]}
        for path in sorted((ROOT / sub).rglob("metrics_test.json")):
            stored = read(path)
            is_gp = "GlobalPointer" in str(path)
            run_name = path.parent.name if is_gp else path.parent.parent.name
            seed = int(run_name.rsplit("_", 1)[-1])
            model = "GlobalPointer" if is_gp else path.parent.name
            if run_name.startswith("large_"):
                model = "RoBERTa-large"
            elif run_name.startswith("bnd_"):
                model = "Boundary head"
            item = {
                "corpus": corpus, "model": model, "seed": seed, "path": str(path),
                "sha256": digest(path), "stored_metrics": stored,
            }
            prediction_path = path.with_name("predictions_test.json")
            if prediction_path.exists():
                item["prediction_sha256"] = digest(prediction_path)
                rows = read(prediction_path)
                try:
                    mapping = map_rows(rows, raw[corpus]["test"])
                    item["gold_text_alignment"] = True
                except AssertionError as exc:
                    mapping = None
                    item["gold_text_alignment"] = str(exc)
                    report["mismatches"].append({"path": str(path), "alignment": str(exc)})
                metrics = score(rows)
                item["recomputed"] = metrics
                for key in ("precision", "recall", "f1", "sent_em"):
                    if key in stored and round(metrics[key], 4) != stored[key]:
                        report["mismatches"].append(
                            {"path": str(path), "metric": key, "stored": stored[key],
                             "recomputed": metrics[key]})
                if mapping is not None:
                    drop = [i for i, (j, _) in enumerate(mapping)
                            if raw[corpus]["test"][j]["text"] in duplicates]
                    drop_set = set(drop)
                    item["overlap_exclusion"] = {
                        "dropped_prediction_rows": drop,
                        "dropped_raw_indices": sorted({mapping[i][0] for i in drop}),
                        "removed_gold": sum(len(entities(rows[i], "gold")) for i in drop),
                        "metrics": score([x for i, x in enumerate(rows) if i not in drop_set]),
                    }
                baseline_copy = prediction_path.with_name("predictions_test_baseline.json")
                if baseline_copy.exists():
                    item["separate_baseline_prediction"] = {
                        "path": str(baseline_copy),
                        "identical_to_active": read(baseline_copy) == rows,
                        "metrics": score(read(baseline_copy)),
                    }
            else:
                report["missing"].append(str(prediction_path))
            args_path = path.with_name("args.json")
            if args_path.exists():
                item["saved_args"] = read(args_path)
                item["saved_args_sha256"] = digest(args_path)
            log_path = get_log(path, corpus) if not is_gp else None
            args = log_args(log_path, stored)
            if args is not None:
                item["training_log"] = str(log_path)
                item["training_log_sha256"] = digest(log_path)
                item["training_log_args"] = args
                if "saved_args" in item:
                    item["saved_vs_log_differences"] = {
                        k: {"log": args.get(k), "saved": item["saved_args"].get(k)}
                        for k in args.keys() | item["saved_args"].keys()
                        if args.get(k) != item["saved_args"].get(k)
                    }
            if is_gp:
                item["stored_support"] = stored["tp"] + stored["fn"]
                item["raw_support"] = sum(len(x["labels"]) for x in raw[corpus]["test"])
                if item["stored_support"] != item["raw_support"]:
                    report["mismatches"].append({
                        "path": str(path), "issue": "GP effective gold support differs",
                        "raw": item["raw_support"], "stored": item["stored_support"],
                    })
            report["runs"].append(item)
    grouped = collections.defaultdict(list)
    for run in report["runs"]:
        if run["model"].startswith("scratch") or run["model"] == "Boundary head":
            continue
        grouped[run["corpus"], run["model"]].append(run)
    for corpus in ("ICHNER", "CLUENER"):
        base_model = "bert_crf" if corpus == "ICHNER" else "cluener_bert_crf"
        baseline = sorted(grouped[corpus, base_model], key=lambda x: x["seed"])
        tests = {}
        excluded_tests = {}
        result = {}
        for (name, model), runs in grouped.items():
            if name != corpus:
                continue
            runs = sorted(runs, key=lambda x: x["seed"])
            assert [x["seed"] for x in runs] == list(SEEDS)
            full = [(x["stored_metrics"] if model == "GlobalPointer" else
                     x["recomputed"])["f1"] * 100 for x in runs]
            recorded = [x["stored_metrics"]["f1"] * 100 for x in runs]
            entry = {
                "f1_exact_percent": full, "mean": statistics.mean(full),
                "sample_sd": statistics.stdev(full),
                "mean_from_recorded_rounded": statistics.mean(recorded),
                "sd_from_recorded_rounded": statistics.stdev(recorded),
            }
            if model != base_model and model != "GlobalPointer":
                ref = [x.get("recomputed", x["stored_metrics"])["f1"] * 100 for x in baseline]
                entry["difference_vs_baseline"] = statistics.mean(full) - statistics.mean(ref)
                entry["paired_p_exact_or_counts"] = paired_p(full, ref)
                entry["paired_p_recorded_rounded"] = paired_p(
                    recorded, [x["stored_metrics"]["f1"] * 100 for x in baseline])
                tests[model] = entry["paired_p_exact_or_counts"]
            elif model == "GlobalPointer":
                entry["status"] = "archived non-harmonized reference; not a primary test"
            if all("overlap_exclusion" in x for x in runs):
                reduced = [x["overlap_exclusion"]["metrics"]["f1"] * 100 for x in runs]
                entry["overlap_exclusion"] = {
                    "f1_percent": reduced, "mean": statistics.mean(reduced),
                    "sample_sd": statistics.stdev(reduced),
                }
                if model != base_model:
                    ref = [x["overlap_exclusion"]["metrics"]["f1"] * 100 for x in baseline]
                    entry["overlap_exclusion"]["difference_vs_baseline"] = (
                        statistics.mean(reduced) - statistics.mean(ref))
                    entry["overlap_exclusion"]["paired_p"] = paired_p(reduced, ref)
                    excluded_tests[model] = paired_p(reduced, ref)
            result[model] = entry
        adjustments = holm(tests)
        excluded_adjustments = holm(excluded_tests)
        for model, entry in result.items():
            if model in adjustments:
                entry["holm_p"] = adjustments[model]
            if model in excluded_adjustments:
                entry["overlap_exclusion"]["holm_p_among_available"] = excluded_adjustments[model]
        report["comparisons"][corpus] = result
    knn_root = ROOT / "ichner/pytorch_bert_bilstm_crf_ner-bert/logs"
    pattern = re.compile(
        r"\[kNN k=(\d+) lam=([\d.]+) tau=([\d.]+)\] P=([\d.]+) R=([\d.]+) F1=([\d.]+)")
    for path in sorted(knn_root.glob("knn*/*.log")):
        for k, lam, tau, p, r, f1 in pattern.findall(path.read_text(encoding="utf-8")):
            report["knn_sweep"].append({
                "path": str(path), "k": int(k), "lambda": float(lam), "tau": float(tau),
                "precision": float(p), "recall": float(r), "f1": float(f1),
                "selection_split": "test",
            })
    (OUT / "final_archive_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ("corpus", "model", "seed", "score_basis", "support", "precision", "recall", "f1",
              "character_export_support", "character_export_f1",
              "filtered_support", "filtered_f1", "epoch", "lr", "path")
    with (OUT / "verified_runs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for run in report["runs"]:
            historical = run["model"] == "GlobalPointer"
            metrics = run["stored_metrics"] if historical else run["recomputed"]
            reduced = run.get("overlap_exclusion", {}).get("metrics", {})
            args = run.get("training_log_args", run.get("saved_args", {}))
            writer.writerow({
                **{k: run[k] for k in ("corpus", "model", "seed", "path")},
                "score_basis": "archived_token_span" if historical else "recomputed_character_span",
                **{k: metrics.get(k, run.get("stored_support", "")) for k in
                   ("support", "precision", "recall", "f1")},
                "character_export_support": run.get("recomputed", {}).get("support", ""),
                "character_export_f1": run.get("recomputed", {}).get("f1", ""),
                "filtered_support": reduced.get("support", ""),
                "filtered_f1": reduced.get("f1", ""),
                "epoch": args.get("epoch", args.get("config", {}).get("hyper_parameters", {}).get("epochs", "")),
                "lr": args.get("lr", args.get("config", {}).get("hyper_parameters", {}).get("lr", "")),
            })
    print("Runs:", len(report["runs"]), "prediction files:", len(report["runs"]) - len(report["missing"]))
    print("MISMATCHES", json.dumps(report["mismatches"], ensure_ascii=False))
    print("NONMATCHING DATA COPIES", [x for x in report["data_copies"] if not all(x["matches"].values())])
    for corpus, entries in report["comparisons"].items():
        print(corpus)
        for model, values in entries.items():
            print(model, json.dumps(values, ensure_ascii=False))
    print("KNN trials:", len(report["knn_sweep"]))
    print("Saved", OUT / "final_archive_audit.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output_dir", type=Path, default=OUT)
    args = parser.parse_args()
    ROOT = args.root.resolve()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    main()
