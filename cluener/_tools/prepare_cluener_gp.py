# coding=utf-8
"""把 CLUENER 的 mid_data 转成 GlobalPointer 需要的 *_gp.jsonl。

GP 的输入格式（一行一条，end 是闭区间）：
    {"text": "辑里湖丝的制作技艺…", "label": {"HeriName": {"辑里湖丝": [[0, 3]]}}}

本项目 mid_data 的格式（end 是开区间）：
    {"id": 0, "text": "...", "labels": [["T0", "HeriName", 0, 4, "辑里湖丝"]]}

切分直接取自 mid_data（train 9674 / dev 1074 / test 1343），
这样 GP 和那五组 CRF 用的是同一个切分，结果可以直接并到一张表里。

用法：
    python _tools/prepare_cluener_gp.py
    python _tools/prepare_cluener_gp.py --data ./data/cluener --out ./GlobalPointer_pytorch-main/GlobalPointer_pytorch-main/datasets/cluener
"""
import argparse
import json
import os


def convert(mid_dir, split, out_path):
    with open(os.path.join(mid_dir, '%s.json' % split), 'r', encoding='utf-8') as f:
        items = json.load(f)

    n_ent = 0
    with open(out_path, 'w', encoding='utf-8') as f:
        for item in items:
            label = {}
            for ent in item['labels']:
                ent_type, text = ent[1], ent[4]
                start, end = int(ent[2]), int(ent[3]) - 1        # 开区间 → 闭区间
                label.setdefault(ent_type, {}).setdefault(text, []).append([start, end])
                n_ent += 1
            f.write(json.dumps({'text': item['text'], 'label': label},
                               ensure_ascii=False) + '\n')
    print('%-6s %5d 句  %5d 实体  -> %s' % (split, len(items), n_ent, os.path.basename(out_path)))
    return len(items), n_ent


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=os.path.join(here, 'data', 'cluener'))
    parser.add_argument('--out', default=os.path.join(
        here, 'GlobalPointer_pytorch-main', 'GlobalPointer_pytorch-main', 'datasets', 'cluener'))
    args = parser.parse_args()

    mid = os.path.join(args.data, 'mid_data')
    os.makedirs(args.out, exist_ok=True)

    for split in ('train', 'dev', 'test'):
        convert(mid, split, os.path.join(args.out, '%s_gp.jsonl' % split))

    # ent2id：顺序跟 labels.json 一致，GP 只拿它当类型列表用
    with open(os.path.join(mid, 'labels.json'), 'r', encoding='utf-8') as f:
        labels = json.load(f)
    ent2id = {t: i for i, t in enumerate(labels)}
    with open(os.path.join(args.out, 'ent2id.json'), 'w', encoding='utf-8') as f:
        json.dump(ent2id, f, ensure_ascii=False, indent=2)
    print('类型 %d 个 -> ent2id.json' % len(ent2id))

    # 自检：读回一条，确认 end 是闭区间、文本对得上
    with open(os.path.join(args.out, 'test_gp.jsonl'), 'r', encoding='utf-8') as f:
        first = json.loads(f.readline())
    ok = 0
    bad = 0
    for t, d in first['label'].items():
        for txt, spans in d.items():
            for s, e in spans:
                if first['text'][s:e + 1] == txt:
                    ok += 1
                else:
                    bad += 1
    print('自检第一条：%d 个实体边界正确，%d 个错误' % (ok, bad))
    print('输出目录：%s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()