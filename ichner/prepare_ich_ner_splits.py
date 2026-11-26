import json
import os
import pickle
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SEED = 2026
TRAIN_RATIO = 0.8
DEV_RATIO = 0.1
MAX_SEQ_LEN_CRF = 128

CRF_MODEL_DIRS = [
    "pytorch_bert_bilstm_crf_ner-main",
    "pytorch_bert_bilstm_crf_ner-bert",
    "pytorch_bert_bilstm_crf_ner-pinyin",
    "pytorch_bert_bilstm_crf_ner-radical",
    "pytorch_bert_bilstm_crf_ner-pinyin-radical",
]

CANONICAL_MID_DIR = ROOT / "pytorch_bert_bilstm_crf_ner-main" / "data" / "ich_ner" / "mid_data"
GLOBAL_POINTER_DIR = ROOT / "GlobalPointer_pytorch-main" / "GlobalPointer_pytorch-main"
GLOBAL_POINTER_DATA_DIR = GLOBAL_POINTER_DIR / "datasets" / "ich_ner"


class BaseFeature:
    pass


class BertFeature:
    pass


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def item_key(item):
    labels = [(label[1], label[2], label[3], label[4]) for label in item.get("labels", [])]
    return json.dumps([item["text"], labels], ensure_ascii=False, sort_keys=True)


def normalize_item(item, idx):
    labels = []
    for label_idx, label in enumerate(item.get("labels", [])):
        labels.append([f"T{label_idx}", label[1], int(label[2]), int(label[3]), label[4]])
    return {"id": idx, "text": item["text"], "labels": labels}


def load_and_split():
    source_files = ["train.json", "dev.json"]
    if (CANONICAL_MID_DIR / "test.json").exists():
        source_files.append("test.json")
    original = []
    for source_file in source_files:
        original.extend(read_json(CANONICAL_MID_DIR / source_file))

    seen = set()
    deduped = []
    for item in original:
        key = item_key(item)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    rng = random.Random(SEED)
    # 先按内容排序再打乱：这样「同样的句子集合」一定得到「同样的分片」，
    # 与输入文件里句子的先后顺序无关。原来直接 shuffle，把已经切好的数据再切一遍
    # 会得到完全不同的划分（同一个 seed 也不行），非常危险。
    deduped.sort(key=item_key)
    rng.shuffle(deduped)

    train_end = int(len(deduped) * TRAIN_RATIO)
    dev_end = train_end + int(len(deduped) * DEV_RATIO)
    splits = {
        "train": deduped[:train_end],
        "dev": deduped[train_end:dev_end],
        "test": deduped[dev_end:],
    }

    normalized = {}
    for split_name, items in splits.items():
        normalized[split_name] = [normalize_item(item, idx) for idx, item in enumerate(items)]
    return normalized, len(original), len(deduped)


def entity_counts(items):
    counter = Counter()
    for item in items:
        for label in item.get("labels", []):
            counter[label[1]] += 1
    return dict(sorted(counter.items()))


def bio_lines(items):
    lines = []
    for item in items:
        tags = ["O"] * len(item["text"])
        for label in item.get("labels", []):
            ent_type = label[1]
            start = int(label[2])
            end = int(label[3])
            if start < 0 or end <= start or end > len(tags):
                raise ValueError(f"Bad span in item {item['id']}: {label}")
            tags[start] = f"B-{ent_type}"
            for pos in range(start + 1, end):
                tags[pos] = f"I-{ent_type}"
        for char, tag in zip(item["text"], tags):
            lines.append(f"{char} {tag}")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_crf_json_and_raw(splits):
    for model_dir in CRF_MODEL_DIRS:
        data_dir = ROOT / model_dir / "data" / "ich_ner"
        mid_dir = data_dir / "mid_data"
        raw_dir = data_dir / "raw_data"
        mid_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        for split_name, items in splits.items():
            write_json(mid_dir / f"{split_name}.json", items)
            (raw_dir / f"{split_name}.txt").write_text(bio_lines(items), encoding="utf-8")


def to_global_pointer_item(item):
    label_dict = {}
    for label in item.get("labels", []):
        ent_type = label[1]
        start = int(label[2])
        end_inclusive = int(label[3]) - 1
        ent_text = label[4]
        label_dict.setdefault(ent_type, {}).setdefault(ent_text, []).append([start, end_inclusive])
    return {"text": item["text"], "label": label_dict}


def write_global_pointer_data(splits):
    GLOBAL_POINTER_DATA_DIR.mkdir(parents=True, exist_ok=True)

    labels = read_json(CANONICAL_MID_DIR / "labels.json")
    existing_ent2id = GLOBAL_POINTER_DATA_DIR / "ent2id.json"
    if existing_ent2id.exists():
        ent2id = read_json(existing_ent2id)
    else:
        ent2id = {label: idx for idx, label in enumerate(labels)}
    missing = set(labels) - set(ent2id)
    if missing:
        next_id = max(ent2id.values(), default=-1) + 1
        for label in labels:
            if label in missing:
                ent2id[label] = next_id
                next_id += 1
    write_json(GLOBAL_POINTER_DATA_DIR / "ent2id.json", ent2id)

    for split_name, items in splits.items():
        write_json(GLOBAL_POINTER_DATA_DIR / f"{split_name}.json", items)
        gp_items = [to_global_pointer_item(item) for item in items]
        write_json(GLOBAL_POINTER_DATA_DIR / f"{split_name}_gp.json", gp_items)
        with (GLOBAL_POINTER_DATA_DIR / f"{split_name}_gp.jsonl").open("w", encoding="utf-8") as f:
            for gp_item in gp_items:
                f.write(json.dumps(gp_item, ensure_ascii=False) + "\n")


def cut_sentences_v1(sent):
    sent = re.sub(r"([。！？\?])([^”’])", r"\1\n\2", sent)
    sent = re.sub(r"(\.{6})([^”’])", r"\1\n\2", sent)
    sent = re.sub(r"(\…{2})([^”’])", r"\1\n\2", sent)
    sent = re.sub(r"([。！？\?][”’])([^，。！？\?])", r"\1\n\2", sent)
    return sent.split("\n")


def cut_sentences_v2(sent):
    sent = re.sub(r"([；;])([^”’])", r"\1\n\2", sent)
    return sent.split("\n")


def cut_sent_for_bert(text, max_seq_len):
    sentences = []
    for sent_v1 in cut_sentences_v1(text):
        if len(sent_v1) > max_seq_len - 2:
            sentences.extend(cut_sentences_v2(sent_v1))
        else:
            sentences.append(sent_v1)
    if "".join(sentences) != text:
        raise ValueError("Sentence cutting changed the source text.")

    merged = []
    start_index = 0
    while start_index < len(sentences):
        tmp_text = sentences[start_index]
        end_index = start_index + 1
        while end_index < len(sentences) and len(tmp_text) + len(sentences[end_index]) <= max_seq_len - 2:
            tmp_text += sentences[end_index]
            end_index += 1
        start_index = end_index
        merged.append(tmp_text)
    return merged


def refactor_labels(sent, labels, start_index):
    new_labels = []
    end_index = start_index + len(sent)
    for label in labels:
        if start_index <= label[2] <= label[3] <= end_index:
            new_offset = label[2] - start_index
            if sent[new_offset:new_offset + len(label[-1])] != label[-1]:
                continue
            new_labels.append((label[1], label[-1], new_offset))
        elif label[2] < end_index < label[3]:
            raise RuntimeError(f"{sent}, {label}")
    return new_labels


def load_vocab():
    vocab_path = ROOT / "model_hub" / "chinese-bert-wwm-ext" / "vocab.txt"
    vocab = {}
    with vocab_path.open("r", encoding="utf-8") as f:
        for idx, token in enumerate(line.rstrip("\n") for line in f):
            vocab[token] = idx
    return vocab


def encode_chars(text, vocab, max_seq_len):
    token_ids = [vocab["[CLS]"]]
    for char in text[:max_seq_len - 2]:
        token_ids.append(vocab.get(char, vocab["[UNK]"]))
    token_ids.append(vocab["[SEP]"])
    attention_masks = [1] * len(token_ids)
    token_type_ids = [0] * len(token_ids)
    pad_len = max_seq_len - len(token_ids)
    if pad_len > 0:
        token_ids.extend([vocab["[PAD]"]] * pad_len)
        attention_masks.extend([0] * pad_len)
        token_type_ids.extend([0] * pad_len)
    return token_ids[:max_seq_len], attention_masks[:max_seq_len], token_type_ids[:max_seq_len]


def load_old_pinyin_char_map():
    char_to_pinyin_id = {}
    for model_dir in ["pytorch_bert_bilstm_crf_ner-pinyin", "pytorch_bert_bilstm_crf_ner-pinyin-radical"]:
        final_dir = ROOT / model_dir / "data" / "ich_ner" / "final_data"
        for split_name in ["train", "dev"]:
            pkl_path = final_dir / f"{split_name}.pkl"
            if not pkl_path.exists():
                continue
            with pkl_path.open("rb") as f:
                features, callback_info = pickle.load(f)
            for feature, callback in zip(features, callback_info):
                if not hasattr(feature, "pinyin_ids") or feature.pinyin_ids is None:
                    continue
                text = callback[0]
                for char, pinyin_id in zip(text, feature.pinyin_ids[1:1 + len(text)]):
                    char_to_pinyin_id.setdefault(char, pinyin_id)
    return char_to_pinyin_id


def build_label_ids(text, entities, ent2id, max_seq_len):
    label_ids = [0] * len(text)
    for ent_type, ent_text, ent_start in entities:
        ent_end = ent_start + len(ent_text) - 1
        if ent_start >= len(label_ids):
            continue
        if ent_start == ent_end:
            label_ids[ent_start] = ent2id[f"S-{ent_type}"]
        else:
            label_ids[ent_start] = ent2id[f"B-{ent_type}"]
            if ent_end < len(label_ids):
                label_ids[ent_end] = ent2id[f"E-{ent_type}"]
            for pos in range(ent_start + 1, min(ent_end, len(label_ids))):
                label_ids[pos] = ent2id[f"I-{ent_type}"]
    label_ids = label_ids[:max_seq_len - 2]
    label_ids = [0] + label_ids + [0]
    label_ids.extend([0] * (max_seq_len - len(label_ids)))
    return label_ids[:max_seq_len]


def build_pinyin_ids(text, char_to_pinyin_id, pinyin2id, max_seq_len):
    unk_id = pinyin2id.get("<UNK>", 1)
    pinyin_ids = [char_to_pinyin_id.get(char, unk_id) for char in text[:max_seq_len - 2]]
    pinyin_ids = [0] + pinyin_ids + [0]
    pinyin_ids.extend([0] * (max_seq_len - len(pinyin_ids)))
    return pinyin_ids[:max_seq_len]


def build_radical_ids(text, char2radical, radical2id, max_seq_len):
    unk_id = radical2id["[UNK]"]
    radical_ids = [
        radical2id.get(char2radical.get(char, "[UNK]"), unk_id)
        for char in text[:max_seq_len - 2]
    ]
    radical_ids = [radical2id["[CLS]"]] + radical_ids + [radical2id["[SEP]"]]
    radical_ids.extend([radical2id["[PAD]"]] * (max_seq_len - len(radical_ids)))
    return radical_ids[:max_seq_len]


def get_examples(items, max_seq_len):
    examples = []
    for item in items:
        start_index = 0
        for sent in cut_sent_for_bert(item["text"], max_seq_len):
            labels = refactor_labels(sent, item["labels"], start_index)
            start_index += len(sent)
            examples.append((sent, labels))
    return examples


def write_cut_file(path, features, callback_info, id2ent):
    with path.open("w", encoding="utf-8") as f:
        for feature, callback in zip(features, callback_info):
            text = callback[0]
            for char, label_id in zip(text, feature.labels[1:len(text) + 1]):
                f.write(f"{char} {id2ent[label_id]}\n")
            f.write("\n")


def can_use_project_preprocess():
    try:
        import transformers  # noqa: F401
        import pypinyin  # noqa: F401
    except ImportError:
        return False
    return True


def generate_crf_pkls_with_project_preprocess():
    code = r"""
import contextlib
import json
import os
import preprocess_ich as p
import config

args = config.Args().get_parser()
args.bert_dir = '../model_hub/chinese-bert-wwm-ext/'
args.data_dir = './data/ich_ner'
args.max_seq_len = 128
os.makedirs(args.log_dir, exist_ok=True)

mid_data_path = os.path.join(args.data_dir, 'mid_data')
labels = json.load(open(os.path.join(mid_data_path, 'labels.json'), encoding='utf-8'))
ent2id = json.load(open(os.path.join(mid_data_path, 'nor_ent2id.json'), encoding='utf-8'))
id2ent = {v: k for k, v in ent2id.items()}
processor = p.NerProcessor(cut_sent=True, cut_sent_len=args.max_seq_len)

model_dir = os.path.basename(os.getcwd())
kwargs = {}
if 'pinyin' in model_dir:
    kwargs['pinyin2id'] = json.load(open(os.path.join(mid_data_path, 'pinyin2id.json'), encoding='utf-8'))
if 'radical' in model_dir:
    kwargs['radical2id'] = json.load(open(os.path.join(mid_data_path, 'radical2id.json'), encoding='utf-8'))
    char2radical_path = os.path.join(mid_data_path, 'char2radical.json')
    if not os.path.exists(char2radical_path):
        char2radical_path = os.path.join(os.getcwd(), 'char2radical.json')
    kwargs['char2radical'] = json.load(open(char2radical_path, encoding='utf-8'))

with open(os.devnull, 'w', encoding='utf-8') as devnull, contextlib.redirect_stdout(devnull):
    for split_name in ('train', 'dev', 'test'):
        if 'pinyin' in model_dir and 'radical' in model_dir:
            data = p.get_data(processor, mid_data_path, split_name + '.json', split_name, ent2id, labels, args,
                              kwargs['pinyin2id'], kwargs['radical2id'], kwargs['char2radical'])
        elif 'pinyin' in model_dir:
            data = p.get_data(processor, mid_data_path, split_name + '.json', split_name, ent2id, labels, args,
                              kwargs['pinyin2id'])
        elif 'radical' in model_dir:
            data = p.get_data(processor, mid_data_path, split_name + '.json', split_name, ent2id, labels, args,
                              kwargs['radical2id'], kwargs['char2radical'])
        else:
            data = p.get_data(processor, mid_data_path, split_name + '.json', split_name, ent2id, labels, args)
        if split_name == 'train':
            p.save_file(os.path.join(mid_data_path, 'ich_ner_{}_cut.txt'.format(args.max_seq_len)), data, id2ent)
        print(model_dir, split_name, len(data[0]))
"""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    for model_dir in CRF_MODEL_DIRS:
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT / model_dir,
            check=True,
            env=env,
        )


def generate_crf_pkls_without_project_deps():
    sys.path.insert(0, str(ROOT / CRF_MODEL_DIRS[0]))
    from feature_types import BertFeature as PickleBertFeature

    vocab = load_vocab()
    char_to_pinyin_id = load_old_pinyin_char_map()

    for model_dir in CRF_MODEL_DIRS:
        data_dir = ROOT / model_dir / "data" / "ich_ner"
        mid_dir = data_dir / "mid_data"
        final_dir = data_dir / "final_data"
        final_dir.mkdir(parents=True, exist_ok=True)

        labels = read_json(mid_dir / "labels.json")
        ent2id = read_json(mid_dir / "nor_ent2id.json")
        id2ent = {v: k for k, v in ent2id.items()}

        pinyin2id = read_json(mid_dir / "pinyin2id.json") if "pinyin" in model_dir else None
        radical2id = read_json(mid_dir / "radical2id.json") if "radical" in model_dir else None
        char2radical = None
        if "radical" in model_dir:
            char2radical_path = mid_dir / "char2radical.json"
            if not char2radical_path.exists():
                char2radical_path = ROOT / model_dir / "char2radical.json"
            char2radical = read_json(char2radical_path)

        for split_name in ["train", "dev", "test"]:
            items = read_json(mid_dir / f"{split_name}.json")
            examples = get_examples(items, MAX_SEQ_LEN_CRF)
            features = []
            callback_info = []
            for text, entities in examples:
                token_ids, attention_masks, token_type_ids = encode_chars(text, vocab, MAX_SEQ_LEN_CRF)
                label_ids = build_label_ids(text, entities, ent2id, MAX_SEQ_LEN_CRF)
                callback_labels = {label: [] for label in ["O"] + labels}
                for ent_type, ent_text, ent_start in entities:
                    callback_labels[ent_type].append((ent_text, ent_start))
                feature = PickleBertFeature(
                    token_ids=token_ids,
                    attention_masks=attention_masks,
                    token_type_ids=token_type_ids,
                    pinyin_ids=build_pinyin_ids(text, char_to_pinyin_id, pinyin2id, MAX_SEQ_LEN_CRF)
                    if pinyin2id is not None else None,
                    radical_ids=build_radical_ids(text, char2radical, radical2id, MAX_SEQ_LEN_CRF)
                    if radical2id is not None else None,
                    labels=label_ids,
                )
                features.append(feature)
                callback_info.append((text, callback_labels))

            with (final_dir / f"{split_name}.pkl").open("wb") as f:
                pickle.dump((features, callback_info), f)
            if split_name == "train":
                write_cut_file(mid_dir / f"ich_ner_{MAX_SEQ_LEN_CRF}_cut.txt", features, callback_info, id2ent)
            print(model_dir, split_name, len(features))


def generate_crf_pkls():
    """这个脚本不再自己生成 final_data/*.pkl。

    原因：它内部有一套自己实现的特征编码（逐字查拼音、id 从 4 开始但用 len(vocab)
    累加），和 preprocess_ich.py 已经**不是同一套逻辑**了。两套实现并存时，
    谁后跑谁生效，很容易出现「代码改了但 pkl 是旧逻辑生成的」这种问题。
    现在统一由 preprocess_ich.py 负责，这里只跳过。
    """
    print("[skip] final_data/*.pkl 由各模型目录下的 preprocess_ich.py 生成"
          "（main.py 会自动调用，无需手动跑）")


def main():
    resplit = "--resplit" in sys.argv
    existing = {name: CANONICAL_MID_DIR / ("%s.json" % name) for name in ("train", "dev", "test")}
    if not resplit and all(path.exists() for path in existing.values()):
        # 已经切好了就直接复用。重跑切分只会换一种随机排列，把特征和数据弄错位。
        splits = {name: read_json(path) for name, path in existing.items()}
        total = sum(len(items) for items in splits.values())
        print("[skip] 检测到已切分好的数据（%d 条），直接复用。" % total)
        print("       要强制重新切分请加 --resplit（会覆盖 five 个目录的 mid_data）。")
        original_count = deduped_count = total
    else:
        splits, original_count, deduped_count = load_and_split()
        write_crf_json_and_raw(splits)
        write_global_pointer_data(splits)
        generate_crf_pkls()

    stats = {
        "seed": SEED,
        "source_count": original_count,
        "deduped_count": deduped_count,
        "ratios": {"train": TRAIN_RATIO, "dev": DEV_RATIO, "test": 1 - TRAIN_RATIO - DEV_RATIO},
        "splits": {
            name: {
                "samples": len(items),
                "entities": entity_counts(items),
                "max_text_len": max(len(item["text"]) for item in items),
            }
            for name, items in splits.items()
        },
    }
    write_json(ROOT / "ich_ner_split_stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
