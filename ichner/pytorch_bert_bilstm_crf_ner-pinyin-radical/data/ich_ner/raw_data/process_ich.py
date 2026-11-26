import os
import re
import json


def preprocess(input_path, save_path, mode):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    data_path = os.path.join(save_path, mode + ".json")
    labels = set()
    result = []

    with open(input_path, 'r', encoding='utf-8') as fp:
        lines = fp.readlines()
        texts = []
        entities = []
        words = []
        entity_tmp = []
        entities_tmp = []
        entity_type = ""  # 新增：记录当前实体的类型

        for line in lines:
            line = line.strip().replace('\t', ' ').split()
            if len(line) >= 2:
                word = line[0]
                label = line[1]
                words.append(word)

                if label.startswith("B-"):
                    # 如果之前有未结束的实体，先存起来
                    if len(entity_tmp) > 0:
                        if ("".join(entity_tmp), entity_type) not in entities_tmp:
                            entities_tmp.append(("".join(entity_tmp), entity_type))
                    entity_tmp = [word]
                    entity_type = label.split("-")[-1]  # 记录类型
                    labels.add(entity_type)
                elif label.startswith("I-"):
                    entity_tmp.append(word)
                else:  # 遇到 O 标签，说明实体结束
                    if len(entity_tmp) > 0:
                        if ("".join(entity_tmp), entity_type) not in entities_tmp:
                            entities_tmp.append(("".join(entity_tmp), entity_type))
                        entity_tmp = []
                        entity_type = ""
            else:
                # 遇到空行，说明一句话结束
                if len(words) > 0:
                    # 处理句子结尾可能存在的实体
                    if len(entity_tmp) > 0:
                        if ("".join(entity_tmp), entity_type) not in entities_tmp:
                            entities_tmp.append(("".join(entity_tmp), entity_type))
                    texts.append("".join(words))
                    entities.append(entities_tmp)
                words = []
                entity_tmp = []
                entities_tmp = []
                entity_type = ""

        # 处理文件末尾的最后一句
        if len(words) > 0:
            if len(entity_tmp) > 0:
                if ("".join(entity_tmp), entity_type) not in entities_tmp:
                    entities_tmp.append(("".join(entity_tmp), entity_type))
            texts.append("".join(words))
            entities.append(entities_tmp)

    # =======找出句子中实体的位置=======
    i = 0
    for text, entity in zip(texts, entities):
        tmp = {'id': i, 'text': text, 'labels': []}
        if entity:
            ltmp = []
            for ent, type in entity:
                for span in re.finditer(re.escape(ent), text):
                    start = span.start()
                    end = span.end()
                    ltmp.append((type, start, end, ent))
            ltmp = sorted(ltmp, key=lambda x: (x[1], x[2]))
            for j in range(len(ltmp)):
                tmp['labels'].append(["T{}".format(str(j)), ltmp[j][0], ltmp[j][1], ltmp[j][2], ltmp[j][3]])

        result.append(tmp)
        i += 1

    with open(data_path, 'w', encoding='utf-8') as fp:
        fp.write(json.dumps(result, ensure_ascii=False))

    if mode == "train":
        label_path = os.path.join(save_path, "labels.json")
        with open(label_path, 'w', encoding='utf-8') as fp:
            fp.write(json.dumps(list(labels), ensure_ascii=False))


if __name__ == "__main__":
    preprocess("train.txt", '../mid_data', "train")
    preprocess("dev.txt", '../mid_data', "dev")

    labels_path = os.path.join('../mid_data/labels.json')
    with open(labels_path, 'r', encoding='utf-8') as fp:
        labels = json.load(fp)

    tmp_labels = []
    tmp_labels.append('O')
    for label in labels:
        tmp_labels.append('B-' + label)
        tmp_labels.append('I-' + label)
        tmp_labels.append('E-' + label)
        tmp_labels.append('S-' + label)

    label2id = {}
    for k, v in enumerate(tmp_labels):
        label2id[v] = k

    with open(os.path.join('../mid_data', "nor_ent2id.json"), 'w', encoding='utf-8') as fp:
        fp.write(json.dumps(label2id, ensure_ascii=False))

    print("数据处理完成！请检查 mid_data 文件夹。")
    print(f"标签总数 (num_tags): {len(label2id)}")
    print(f"你的实体类别有: {labels}")