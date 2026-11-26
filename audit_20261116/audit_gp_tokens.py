"""Reproduce archived GP entity-to-WordPiece alignment without model inference."""
import argparse
import json
import os
from pathlib import Path

from tokenizers import BertWordPieceTokenizer

ROOT = Path(__file__).resolve().parent.parent  # repository root
OUT = Path(__file__).resolve().parent
# Encoder vocabulary is not archived; point VOCAB at your local copy if needed.
VOCAB = Path(os.environ.get("VOCAB", ROOT / "model_hub" / "chinese-bert-wwm-ext" / "vocab.txt"))


def main():
    tokenizer = BertWordPieceTokenizer(str(VOCAB), lowercase=False)
    report = {"vocab": str(VOCAB), "splits": {}}
    for corpus, name in (("ichner", "ich_ner"), ("cluener", "cluener")):
        folder = ROOT / corpus / "GlobalPointer_pytorch-main/datasets" / name
        for split in ("train", "dev", "test"):
            rows = [json.loads(s) for s in (folder / (split + "_gp.jsonl")).read_text(
                encoding="utf-8").splitlines() if s.strip()]
            total = 0
            lost = []
            mapped = 0
            for index, row in enumerate(rows):
                encoded = tokenizer.encode(row["text"])
                tokens, offsets = encoded.tokens, encoded.offsets
                for kind, by_text in row["label"].items():
                    for surface, spans in by_text.items():
                        for start, end in spans:
                            total += 1
                            actual_surface = row["text"][start:end + 1]
                            assert surface == actual_surface
                            ent = tokenizer.encode(actual_surface, add_special_tokens=False)
                            starts = [i for i, token in enumerate(tokens)
                                      if token == ent.tokens[0] and offsets[i][0] == start]
                            ends = [i for i, token in enumerate(tokens)
                                    if token == ent.tokens[-1] and offsets[i][1] - 1 == end]
                            if not starts or not ends:
                                lost.append({
                                    "index": index, "text": row["text"], "kind": kind,
                                    "surface": surface, "start": start, "end_inclusive": end,
                                    "entity_tokens": ent.tokens, "text_tokens": tokens,
                                    "direct_offset_start": [i for i, x in enumerate(offsets)
                                                            if x[0] == start and x[1] > x[0]],
                                    "direct_offset_end": [i for i, x in enumerate(offsets)
                                                          if x[1] - 1 == end and x[1] > x[0]],
                                })
                            else:
                                mapped += 1
            report["splits"][corpus + "/" + split] = {
                "texts": len(rows), "raw_entities": total,
                "mapped_entities": mapped, "dropped": lost,
            }
            print(corpus, split, total, mapped, "dropped", len(lost))
    (OUT / "gp_token_alignment_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--vocab", type=Path, default=VOCAB)
    parser.add_argument("--output_dir", type=Path, default=OUT)
    args = parser.parse_args()
    ROOT = args.root.resolve()
    VOCAB = args.vocab.resolve()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    main()
