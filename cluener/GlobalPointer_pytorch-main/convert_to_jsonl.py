import json


def json_to_jsonl(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"转换完成: {output_file}，共 {len(data)} 条数据")


if __name__ == '__main__':
    import os

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'ich_ner')

    for split_name in ['train', 'dev', 'test']:
        json_to_jsonl(
            os.path.join(data_dir, f'{split_name}_gp.json'),
            os.path.join(data_dir, f'{split_name}_gp.jsonl')
        )
