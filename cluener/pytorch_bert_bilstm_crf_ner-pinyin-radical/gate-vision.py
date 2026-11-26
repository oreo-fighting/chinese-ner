# -*- coding: utf-8 -*-
"""
门控权重可视化脚本
用法：
    python visualize_gates.py --model_path ./checkpoints/bert_crf_ich_ner/model.pt
"""
import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager

# 中文字体（防止画图时中文乱码）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

from transformers import BertTokenizer
from pypinyin import pinyin, Style

import config
import bert_ner_model


# ==================== 1. 生成拼音/部首 id（和 predict 一致） ====================
def build_pinyin_ids(raw_text, pinyin2id, max_seq_len):
    ids = []
    for ch in raw_text:
        py = pinyin(ch, style=Style.NORMAL)[0][0]
        ids.append(pinyin2id.get(py, pinyin2id["<UNK>"]))
    if len(ids) > max_seq_len - 2:
        ids = ids[:max_seq_len - 2]
    ids = [0] + ids + [0]
    if len(ids) < max_seq_len:
        ids += [0] * (max_seq_len - len(ids))
    return ids


def build_radical_ids(raw_text, char2radical, radical2id, max_seq_len):
    ids = []
    for ch in raw_text:
        rad = char2radical.get(ch, '[UNK]')
        ids.append(radical2id.get(rad, radical2id['[UNK]']))
    if len(ids) > max_seq_len - 2:
        ids = ids[:max_seq_len - 2]
    ids = [radical2id['[CLS]']] + ids + [radical2id['SEP']]
    if len(ids) < max_seq_len:
        ids += [radical2id['PAD']] * (max_seq_len - len(ids))
    return ids


# ==================== 2. 加载模型和数据 ====================
def load_model(args, model_path):
    model = bert_ner_model.BertNerModel(args)
    state_dict = torch.load(model_path, map_location='cpu')
    # 兼容 DataParallel 保存的 key
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    return model


def load_vocabs(args):
    with open(os.path.join(args.data_dir, 'mid_data', 'pinyin2id.json'), 'r', encoding='utf-8') as f:
        pinyin2id = json.load(f)
    with open(os.path.join(args.data_dir, 'mid_data', 'radical2id.json'), 'r', encoding='utf-8') as f:
        radical2id = json.load(f)
    # char2radical 在项目根目录
    with open('char2radical.json', 'r', encoding='utf-8') as f:
        char2radical = json.load(f)
    return pinyin2id, radical2id, char2radical


# ==================== 3. 前向传播拿 gates ====================
def get_gates(model, args, raw_text, tokenizer, pinyin2id, radical2id, char2radical, device):
    tokens = [i for i in raw_text]
    encode_dict = tokenizer.encode_plus(
        text=tokens, max_length=args.max_seq_len, padding='max_length',
        truncation='longest_first', is_pretokenized=True,
        return_token_type_ids=True, return_attention_mask=True
    )
    token_ids = torch.tensor(encode_dict['input_ids']).long().unsqueeze(0).to(device)
    attention_masks = torch.tensor(encode_dict['attention_mask']).long().unsqueeze(0).to(device)
    token_type_ids = torch.tensor(encode_dict['token_type_ids']).long().unsqueeze(0).to(device)

    pinyin_ids = torch.tensor(
        build_pinyin_ids(raw_text, pinyin2id, args.max_seq_len)
    ).long().unsqueeze(0).to(device)

    radical_ids = torch.tensor(
        build_radical_ids(raw_text, char2radical, radical2id, args.max_seq_len)
    ).long().unsqueeze(0).to(device)

    with torch.no_grad():
        _ = model(token_ids, attention_masks, token_type_ids,
                  pinyin_ids, radical_ids, None)

    # 读取模型保存的 gates：[1, L, 3]
    gates = model.last_gates[0].numpy()
    # 取正文部分：从 index=1 开始，长度 = len(raw_text)
    gates = gates[1:1 + len(raw_text)]
    return gates


# ==================== 4. 画热力图 ====================
def plot_heatmap(raw_text, gates, save_path='gate_heatmap.png'):
    """
    gates: [L, 3]  L=len(raw_text), 3=[bert, pinyin, radical]
    """
    chars = list(raw_text)
    data = gates.T   # [3, L]

    fig, ax = plt.subplots(figsize=(max(8, len(chars) * 0.4), 2.2))
    im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(chars)))
    ax.set_xticklabels(chars, fontsize=12)
    ax.set_yticks(np.arange(3))
    ax.set_yticklabels(['BERT', '拼音', '部首'], fontsize=12)
    ax.set_title('门控权重可视化（不同字符对不同特征的依赖）', fontsize=13)

    # 在格子里标数值
    for i in range(3):
        for j in range(len(chars)):
            ax.text(j, i, f'{data[i, j]:.2f}',
                    ha='center', va='center', color='black', fontsize=8)

    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[保存] {save_path}')


# ==================== 5. 画折线图 ====================
def plot_lines(raw_text, gates, save_path='gate_lines.png'):
    chars = list(raw_text)
    L = len(chars)
    x = np.arange(L)

    plt.figure(figsize=(max(8, L * 0.4), 3.5))
    plt.plot(x, gates[:, 0], marker='o', label='BERT', linewidth=2)
    plt.plot(x, gates[:, 1], marker='s', label='拼音', linewidth=2)
    plt.plot(x, gates[:, 2], marker='^', label='部首', linewidth=2)

    plt.xticks(x, chars, fontsize=12)
    plt.ylim(0, 1.05)
    plt.xlabel('字符', fontsize=12)
    plt.ylabel('门控权重', fontsize=12)
    plt.title('门控权重随字符变化', fontsize=13)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[保存] {save_path}')


# ==================== 6. 按实体类别统计平均门控 ====================
def plot_by_entity_type(model, args, tokenizer, pinyin2id, radical2id,
                        char2radical, device, dev_pkl_path,
                        id2label, save_path='gate_by_entity.png'):
    """
    遍历 dev 集，统计每类实体的平均门控权重
    """
    import pickle
    with open(dev_pkl_path, 'rb') as f:
        data = pickle.load(f)
    features = data[0]   # BertFeature 列表

    # 累积：[类别 id][bert, pinyin, radical]
    num_labels = len(id2label)
    sum_gates = np.zeros((num_labels, 3))
    count = np.zeros(num_labels)

    with torch.no_grad():
        for feat in features[:200]:   # 只跑前 200 条，够用
            raw_text = ''.join([tokenizer.decode([tid]) for tid in feat.token_ids
                                if tid not in (tokenizer.cls_token_id,
                                               tokenizer.sep_token_id,
                                               tokenizer.pad_token_id)])
            if not raw_text:
                continue
            try:
                g = get_gates(model, args, raw_text, tokenizer,
                              pinyin2id, radical2id, char2radical, device)
            except Exception:
                continue

            # 用 labels 里非 O 的位置统计
            labels = feat.labels[1:1 + len(raw_text)]
            for i, lab in enumerate(labels):
                if lab == 0 or i >= len(g):
                    continue
                sum_gates[lab] += g[i]
                count[lab] += 1

    # 求平均
    avg = sum_gates / np.maximum(count[:, None], 1)

    # 画图
    entity_names = [id2label[i] for i in range(num_labels) if count[i] > 0]
    entity_ids = [i for i in range(num_labels) if count[i] > 0]
    avg_plot = avg[entity_ids]   # [k, 3]

    x = np.arange(len(entity_ids))
    width = 0.25

    plt.figure(figsize=(max(10, len(entity_ids) * 0.5), 4))
    plt.bar(x - width, avg_plot[:, 0], width, label='BERT', color='#4472C4')
    plt.bar(x,         avg_plot[:, 1], width, label='拼音', color='#ED7D31')
    plt.bar(x + width, avg_plot[:, 2], width, label='部首', color='#70AD47')

    plt.xticks(x, entity_names, rotation=45, ha='right', fontsize=10)
    plt.ylabel('平均门控权重', fontsize=12)
    plt.title('不同实体类别的平均门控权重', fontsize=13)
    plt.legend(fontsize=11)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'[保存] {save_path}')


# ==================== 主函数 ====================
def main():
    parser = config.Args().parse()
    parser = config.Args().initialize(parser)
    parser.add_argument('--model_path', type=str, required=True,
                        help='训练好的模型路径，如 ./checkpoints/bert_crf_ich_ner/model.pt')
    args = parser.parse_args()

    # 兜底
    args.data_dir = './data/ich_ner'
    args.bert_dir = '../model_hub/chinese-bert-wwm-ext/'
    args.max_seq_len = 128
    args.num_tags = 33

    device = torch.device('cpu')

    print('[1/4] 加载词表...')
    pinyin2id, radical2id, char2radical = load_vocabs(args)

    print('[2/4] 加载模型...')
    model = load_model(args, args.model_path)
    model.to(device)

    tokenizer = BertTokenizer(os.path.join(args.bert_dir, 'vocab.txt'))

    # ========== 场景 1：非遗领域的典型句子 ==========
    print('\n[3/4] 生成单句可视化...')

    sentences = [
        "杨柳青木版年画是中国传统民间艺术",
        "昆曲又被称为百戏之祖",
        "景德镇手工制瓷技艺是国家级非物质文化遗产",
    ]

    for idx, sent in enumerate(sentences):
        print(f'\n句子 {idx+1}: {sent}')
        gates = get_gates(model, args, sent, tokenizer,
                          pinyin2id, radical2id, char2radical, device)
        plot_heatmap(sent, gates, save_path=f'gate_heatmap_{idx+1}.png')
        plot_lines(sent, gates, save_path=f'gate_lines_{idx+1}.png')

    # ========== 场景 2：按实体类别统计 ==========
    print('\n[4/4] 生成按实体类别的统计图...')
    # 加载 id2label
    labels_path = os.path.join(args.data_dir, 'mid_data', 'labels.json')
    with open(labels_path, 'r', encoding='utf-8') as f:
        label_list = json.load(f)
    id2label = {0: 'O'}
    for k, v in enumerate(label_list):
        id2label[k + 1] = v

    dev_pkl = os.path.join(args.data_dir, 'final_data', 'dev.pkl')
    if os.path.exists(dev_pkl):
        plot_by_entity_type(model, args, tokenizer, pinyin2id, radical2id,
                            char2radical, device, dev_pkl, id2label)
    else:
        print(f'[跳过] 未找到 {dev_pkl}')

    print('\n完成！所有图片已保存在当前目录。')


if __name__ == '__main__':
    main()
