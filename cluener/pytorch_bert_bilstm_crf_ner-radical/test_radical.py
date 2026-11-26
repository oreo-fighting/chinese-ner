import json

with open("data/ich_ner/mid_data/Dictionary_radical_simplified.json", "r", encoding="utf-8") as f:
    dic = json.load(f)

for ch in ["蜀", "锦", "织", "造", "技", "艺", "姚"]:
    info = dic.get(ch)
    if info is None:
        print(ch, "未找到")
    else:
        print(ch, info.get("radical"))