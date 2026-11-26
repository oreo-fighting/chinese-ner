# =============================================拼音表======================================
from pypinyin import pinyin, Style
import json
import os

# 读取所有汉字
chars = set()
for file_name in ['train.txt', 'dev.txt']:
    file_path = os.path.join('data/ich_ner/raw_data', file_name)
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                chars.add(parts[0])

# 转拼音
pinyin_set = set()
for char in chars:
    py = pinyin(char, style=Style.NORMAL)[0][0]
    pinyin_set.add(py)

# 生成映射
pinyin2id = {"<PAD>": 0, "<UNK>": 1}
for i, py in enumerate(sorted(pinyin_set)):
    pinyin2id[py] = i + 2

# 保存
save_path = 'data/ich_ner/mid_data/pinyin2id.json'
with open(save_path, 'w', encoding='utf-8') as f:
    json.dump(pinyin2id, f, ensure_ascii=False, indent=2)

print(f"拼音总数: {len(pinyin2id)}")
print(f"保存到: {save_path}")

# ============================================================部首表====================================
#
# from pypinyin import pinyin, Style
# import json
# import os
#
# chars = set()
# for file_name in ['train.txt', 'dev.txt']:
#     file_path = os.path.join('data/ich_ner/raw_data', file_name)
#     with open(file_path, 'r', encoding='utf-8') as f:
#         for line in f:
#             parts = line.strip().split()
#             if len(parts) >= 2:
#                 chars.add(parts[0])
#
# radical_set = set()
# for char in chars:
#     try:
#         rad = pinyin(char, style=Style.RADICALS)[0][0]
#         radical_set.add(rad)
#     except:
#         radical_set.add("UNK")
#
# radical2id = {"<PAD>": 0, "<UNK>": 1}
# for i, rad in enumerate(sorted(radical_set)):
#     radical2id[rad] = i + 2
#
# save_path = 'data/ich_ner/mid_data/radical2id.json'
# with open(save_path, 'w', encoding='utf-8') as f:
#     json.dump(radical2id, f, ensure_ascii=False, indent=2)
#
# print(f"部首总数: {len(radical2id)}")
# print(f"保存到: {save_path}")