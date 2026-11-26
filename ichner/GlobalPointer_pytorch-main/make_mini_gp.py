import json
import os

data_dir = r'datasets/ich_ner'


def make_mini(input_file, output_file, mini_size):
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
            if len(data) >= mini_size:
                break

    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"生成 {output_file}，共 {len(data)} 条数据")


make_mini(
    os.path.join(data_dir, 'train_gp.jsonl'),
    os.path.join(data_dir, 'mini_train_gp.jsonl'),
    200
)
make_mini(
    os.path.join(data_dir, 'dev_gp.jsonl'),
    os.path.join(data_dir, 'mini_dev_gp.jsonl'),
    50
)