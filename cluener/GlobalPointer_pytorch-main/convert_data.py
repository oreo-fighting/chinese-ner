import json
import os


def convert_to_globalpointer_format(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    result = []
    for item in data:
        text = item['text']
        labels = item['labels']

        label_dict = {}
        for ent in labels:
            ent_type = ent[1]
            start = ent[2]
            end = ent[3] - 1
            ent_text = ent[4]

            if ent_type not in label_dict:
                label_dict[ent_type] = {}

            if ent_text not in label_dict[ent_type]:
                label_dict[ent_type][ent_text] = []

            label_dict[ent_type][ent_text].append([start, end])

        result.append({
            "text": text,
            "label": label_dict
        })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"转换完成: {output_file}，共 {len(result)} 条数据")


if __name__ == '__main__':
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets', 'ich_ner')

    for split_name in ['train', 'dev', 'test']:
        convert_to_globalpointer_format(
            os.path.join(data_dir, f'{split_name}.json'),
            os.path.join(data_dir, f'{split_name}_gp.json')
        )

    # 生成 ent2id.json
    ent2id = {
        "Person": 0,
        "Nation": 1,
        "Craftsmanship": 2,
        "HeriName": 3,
        "Organization": 4,
        "Time": 5,
        "Material": 6,
        "Location": 7
    }
    with open(os.path.join(data_dir, 'ent2id.json'), 'w', encoding='utf-8') as f:
        json.dump(ent2id, f, ensure_ascii=False, indent=2)

    print("ent2id.json 也生成好了")
