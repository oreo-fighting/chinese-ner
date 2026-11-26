# coding=utf-8
"""导出 GlobalPointer 的逐样本预测，格式与 CRF 模型的 predictions_test.json 一模一样。

为什么要它：分层评测脚本 stratified_eval.py 读的是
    [{"index":0, "text":"...", "gold":[["HeriName","辑里湖丝",0], ...], "pred":[...]}, ...]
GlobalPointer 训练时只写 metrics_test.json（汇总数），没落逐样本预测，
所以要在同一套分层口径下比较 GP 和 CRF，就得先把预测导出来。

用法（在本目录下执行，即 GlobalPointer_pytorch-main/GlobalPointer_pytorch-main）：

    # ICH
    python predict_gp.py --seed_dir outputs/ich_ner/seed_123 \
        --out outputs/ich_ner/seed_123/predictions_test.json

    # CLUENER
    python predict_gp.py --exp_name cluener --seed_dir outputs/cluener/seed_123 \
        --out outputs/cluener/seed_123/predictions_test.json

不需要重新训练，只是把最好的 checkpoint 再跑一遍测试集（几百句，1~2 分钟）。
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertModel, BertTokenizerFast

import config as gp_config
from models.GlobalPointer import DataMaker, GlobalPointer, MyDataset

parser = argparse.ArgumentParser()
parser.add_argument('--exp_name', default=None, help='数据集名，默认用 config 里的 ich_ner')
parser.add_argument('--seed_dir', required=True, help='例如 outputs/ich_ner/seed_123')
parser.add_argument('--split', default='test', choices=['test', 'valid'])
parser.add_argument('--out', default=None, help='默认写到 <seed_dir>/predictions_<split>.json')
parser.add_argument('--batch_size', type=int, default=16)
args = parser.parse_args()

config = gp_config.train_config
if args.exp_name:
    config['exp_name'] = args.exp_name
hp = config['hyper_parameters']
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

tokenizer = BertTokenizerFast.from_pretrained(
    config['bert_path'], add_special_tokens=True, do_lower_case=False)

data_dir = os.path.join(config['data_home'], config['exp_name'])
ent2id = json.load(open(os.path.join(data_dir, config['ent2id']), encoding='utf-8'))
id2ent = {v: k for k, v in ent2id.items()}

fname = config['test_data'] if args.split == 'test' else config['valid_data']
data_path = os.path.join(data_dir, fname)
datas = []
with open(data_path, encoding='utf-8') as f:
    for line in f:
        line = json.loads(line)
        ents = []
        for etype, by_text in (line.get('label') or {}).items():
            for spans in by_text.values():
                for s, e in spans:
                    ents.append((s, e, etype))
        datas.append({'text': line['text'], 'entity_list': ents})

# 和训练时一致的 max_seq_len 口径
max_tok = max(len(tokenizer(s['text'])['input_ids']) for s in datas)
max_seq_len = min(max_tok, hp['max_seq_len'])
print('[info] %s: %d 句, max_seq_len=%d, 实体 %d 个'
      % (args.split, len(datas), max_seq_len, sum(len(d['entity_list']) for d in datas)))

data_maker = DataMaker(tokenizer)
loader = DataLoader(MyDataset(datas), batch_size=args.batch_size, shuffle=False, num_workers=0,
                    collate_fn=lambda x: data_maker.generate_batch(x, max_seq_len, ent2id))

encoder = BertModel.from_pretrained(config['bert_path'])
model = GlobalPointer(encoder, len(ent2id), 64)

ckpt = os.path.join(args.seed_dir, 'best_model_state_dict.pt')
if not os.path.exists(ckpt):
    import glob
    cands = sorted(glob.glob(os.path.join(args.seed_dir, 'model_state_dict_*.pt')),
                   key=lambda p: os.path.getmtime(p))
    if not cands:
        raise SystemExit('在 %s 里找不到 best_model_state_dict.pt 或 model_state_dict_*.pt' % args.seed_dir)
    ckpt = cands[-1]
    print('[warn] 没有 best_model_state_dict.pt，退回最近的 %s' % ckpt)
else:
    print('[info] 使用 %s' % ckpt)

model.load_state_dict(torch.load(ckpt, map_location=device))
model.to(device).eval()

rows = []
total_pred = 0
with torch.no_grad():
    for batch in loader:
        samples, ids, msk, tt, _ = batch
        logits = model(ids.to(device), msk.to(device), tt.to(device))
        pred_mat = (logits > 0).cpu().numpy()
        for i, sample in enumerate(samples):
            text = sample['text']
            offs = tokenizer(text, return_offsets_mapping=True)['offset_mapping']
            gold = [[etype, text[s:e + 1], int(s)] for s, e, etype in sample['entity_list']]
            pred = []
            for tid, st, en in zip(*np.where(pred_mat[i])):
                if int(en) >= len(offs):
                    continue
                cs, ce = int(offs[st][0]), int(offs[en][1])
                if ce <= cs:
                    continue
                pred.append([id2ent[int(tid)], text[cs:ce], cs])
            total_pred += len(pred)
            rows.append({'index': len(rows), 'text': text, 'gold': gold, 'pred': pred})

out = args.out or os.path.join(args.seed_dir, 'predictions_%s.json' % args.split)
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
with open(out, 'w', encoding='utf-8') as f:
    json.dump(rows, f, ensure_ascii=False)

n_gold = sum(len(r['gold']) for r in rows)
print('[done] %d 句, gold %d 个, pred %d 个 -> %s' % (len(rows), n_gold, total_pred, out))
print('[done] 可以直接喂给 _tools/stratified_eval.py 了')