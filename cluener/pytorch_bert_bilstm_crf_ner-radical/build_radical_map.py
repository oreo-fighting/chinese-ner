import json

dict_path = "data/ich_ner/mid_data/Dictionary_radical_simplified.json"
out_char2radical = "data/char2radical.json"
out_radical2id = "data/radical2id.json"

with open(dict_path, "r", encoding="utf-8") as f:
    dic = json.load(f)

char2radical = {}
radicals = set()

for ch, info in dic.items():
    radical = info.get("radical", "")
    if radical:
        char2radical[ch] = radical
        radicals.add(radical)

radical2id = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[CLS]": 2,
    "[SEP]": 3,
}

for r in sorted(radicals):
    if r not in radical2id:
        radical2id[r] = len(radical2id)

with open(out_char2radical, "w", encoding="utf-8") as f:
    json.dump(char2radical, f, ensure_ascii=False, indent=2)

with open(out_radical2id, "w", encoding="utf-8") as f:
    json.dump(radical2id, f, ensure_ascii=False, indent=2)

print("char2radical:", len(char2radical))
print("radical2id:", len(radical2id))