# coding=utf-8
"""训练 GlobalPointer + 拼音/部首门控融合模型（2×2 矩阵的最后一格）。

和 train.py 的区别只有一个：编码器输出先过三路门控融合，再进 span 头。
其它（损失函数、CAWR 学习率、RoPE、mask、评估口径）全部一致，
所以「GP」和「GP+融合」的对比是干净的。

前置：把三个词表文件放到 --vocab_dir（默认 datasets/<exp_name>/）
    pinyin2id.json      ICH 是 402 个音
    radical2id.json     ICH 是 211 个部首
    char2radical.json   8 万字的字→部首映射
（都在 CRF 工作区的 data/ich_ner/mid_data/ 里，直接 cp 过去即可）

用法（在 GlobalPointer_pytorch-main/GlobalPointer_pytorch-main 下执行）：

    # 融合版（门控）
    python -u train_fused.py --seed 123 --exp_name ich_ner \
        --output_suffix seed_123 --epochs 15

    # 门控消融（直接拼接，不加门控）
    python -u train_fused.py --seed 123 --no_gate \
        --output_suffix seed_123_concat --epochs 15

    # 3 个 seed 连跑
    for s in 123 456 789; do
      python -u train_fused.py --seed $s --output_suffix seed_$s --epochs 15
    done
"""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertModel, BertTokenizerFast

import config as gp_config
from common.utils import multilabel_categorical_crossentropy
from models.GlobalPointer import MetricsCalculator, MyDataset
from models.GlobalPointerFused import FusedDataMaker, GlobalPointerFused

parser = argparse.ArgumentParser(description='GlobalPointer + pinyin/radical fusion')
parser.add_argument('--seed', type=int, default=123)
parser.add_argument('--epochs', type=int, default=15)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--lr', type=float, default=2e-5)
parser.add_argument('--exp_name', default=None)
parser.add_argument('--output_suffix', default=None)
parser.add_argument('--log_every', type=int, default=10)
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--vocab_dir', default=None)
parser.add_argument('--no_gate', action='store_true', help='门控消融：直接拼接三路')
parser.add_argument('--gate_hidden', type=int, default=128)
parser.add_argument('--pinyin_embed_dim', type=int, default=64)
parser.add_argument('--radical_embed_dim', type=int, default=32)
parser.add_argument('--dropout', type=float, default=0.1)
parser.add_argument('--max_seq_len', type=int, default=512)
parser.add_argument('--max_steps', type=int, default=0,
                    help='每个 epoch 最多跑多少步（0=不限），仅用于本地冒烟')
parser.add_argument('--limit', type=int, default=0,
                    help='只用前 N 条数据（0=全用），仅用于本地冒烟')
args = parser.parse_args()

config = gp_config.train_config
if args.exp_name:
    config['exp_name'] = args.exp_name
config['num_workers'] = args.num_workers

hp = dict(config['hyper_parameters'])
hp.update(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

run_dir = args.output_suffix or time.strftime('%Y-%m-%d_%H.%M.%S', time.localtime())
out_dir = os.path.join(config['path_to_save_model'], config['exp_name'], run_dir)
os.makedirs(out_dir, exist_ok=True)

data_dir = os.path.join(config['data_home'], config['exp_name'])
vocab_dir = args.vocab_dir or data_dir


def read_jsonl(path, with_labels=True):
    datas = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = json.loads(line)
            ents = []
            if with_labels:
                for etype, by_text in (line.get('label') or {}).items():
                    for spans in by_text.values():
                        for s, e in spans:
                            ents.append((s, e, etype))
            datas.append({'text': line['text'], 'entity_list': ents})
    return datas


ent2id = json.load(open(os.path.join(data_dir, config['ent2id']), encoding='utf-8'))
id2ent = {v: k for k, v in ent2id.items()}
pinyin2id = json.load(open(os.path.join(vocab_dir, 'pinyin2id.json'), encoding='utf-8'))
radical2id = json.load(open(os.path.join(vocab_dir, 'radical2id.json'), encoding='utf-8'))
char2radical = json.load(open(os.path.join(vocab_dir, 'char2radical.json'), encoding='utf-8'))

train_data = read_jsonl(os.path.join(data_dir, config['train_data']))
valid_data = read_jsonl(os.path.join(data_dir, config['valid_data']))
test_data = read_jsonl(os.path.join(data_dir, config['test_data']))
if args.limit:
    train_data = train_data[:args.limit]
    valid_data = valid_data[:args.limit]
    test_data = test_data[:args.limit]
    print('[warn] --limit %d：只用了前 %d 条，仅供冒烟测试' % (args.limit, args.limit))

tokenizer = BertTokenizerFast.from_pretrained(
    config['bert_path'], add_special_tokens=True, do_lower_case=False)

max_tok = max(len(tokenizer(d['text'])['input_ids']) for d in train_data + valid_data + test_data)
max_seq_len = min(max_tok, args.max_seq_len)


def make_loader(datas, shuffle, with_labels=True):
    maker = FusedDataMaker(tokenizer, pinyin2id, radical2id, char2radical)
    return DataLoader(
        MyDataset(datas), batch_size=hp['batch_size'], shuffle=shuffle,
        num_workers=config['num_workers'], drop_last=False,
        collate_fn=lambda x: maker.generate_batch(
            x, max_seq_len, ent2id, 'train' if with_labels else 'predict'))


print('[info] exp=%s device=%s max_seq_len=%d 拼音词表=%d 部首词表=%d 门控=%s'
      % (config['exp_name'], device, max_seq_len, len(pinyin2id), len(radical2id),
         not args.no_gate), flush=True)
print('[info] train/valid/test = %d/%d/%d 句' % (len(train_data), len(valid_data), len(test_data)),
      flush=True)

train_loader = make_loader(train_data, True)
valid_loader = make_loader(valid_data, False)

encoder = BertModel.from_pretrained(config['bert_path'])
model = GlobalPointerFused(
    encoder, len(ent2id), 64,
    pinyin_vocab=len(pinyin2id), radical_vocab=len(radical2id),
    pinyin_embed_dim=args.pinyin_embed_dim, radical_embed_dim=args.radical_embed_dim,
    gate_hidden=args.gate_hidden, dropout=args.dropout, use_gate=not args.no_gate)
model.to(device)

n_params = sum(p.numel() for p in model.parameters())
ber = sum(p.numel() for p in encoder.parameters())
print('[info] 参数量 %.2f M（BERT %.2f M，新增 +%.2f M）'
      % (n_params / 1e6, ber / 1e6, (n_params - ber) / 1e6), flush=True)

optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'])
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, len(train_loader) * hp.get('rewarm_epoch_num', 2),
    hp.get('T_mult', 1))


def loss_fun(y_true, y_pred):
    batch_size, ent_type_size = y_pred.shape[:2]
    y_true = y_true.reshape(batch_size * ent_type_size, -1)
    y_pred = y_pred.reshape(batch_size * ent_type_size, -1)
    return multilabel_categorical_crossentropy(y_true, y_pred)


metrics_calc = MetricsCalculator()


def run_eval(dataloader, split, save_rows=False, extra=None):
    model.eval()
    tp = fp = fn = 0
    rows = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating', disable=split == 'valid'):
            samples, ids, msk, ttype, labels, py, rd = batch
            ids, msk, ttype, labels = ids.to(device), msk.to(device), ttype.to(device), labels.to(device)
            logits = model(ids, msk, ttype, py.to(device), rd.to(device))
            pred = (logits > 0).cpu().numpy()
            true = (labels > 0).cpu().numpy()
            tp += int((pred & true).sum())
            fp += int((pred & ~true).sum())
            fn += int((~pred & true).sum())

            if save_rows:
                for i, sample in enumerate(samples):
                    text = sample['text']
                    offs = tokenizer(text, return_offsets_mapping=True)['offset_mapping']
                    gold = [[etype, text[s:e + 1], int(s)] for s, e, etype in sample['entity_list']]
                    plist = []
                    for tid, st, en in zip(*np.where(pred[i])):
                        if int(en) >= len(offs):
                            continue
                        cs, ce = int(offs[st][0]), int(offs[en][1])
                        if ce <= cs:
                            continue
                        plist.append([id2ent[int(tid)], text[cs:ce], cs])
                    rows.append({'index': len(rows), 'text': text, 'gold': gold, 'pred': plist})

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print('[%s] precision=%.4f recall=%.4f micro_f1=%.4f (tp=%d fp=%d fn=%d)'
          % (split, precision, recall, f1, tp, fp, fn), flush=True)

    result = {'split': split, 'precision': round(precision, 4), 'recall': round(recall, 4),
              'f1': round(f1, 4), 'tp': tp, 'fp': fp, 'fn': fn}
    if extra:
        result.update(extra)
    return result, rows


best_f1 = -1.0
best_path = os.path.join(out_dir, 'best_model_state_dict.pt')

for epoch in range(hp['epochs']):
    model.train()
    total_loss = 0.0
    started = time.time()
    pbar = tqdm(enumerate(train_loader), total=len(train_loader))
    for batch_ind, batch in pbar:
        samples, ids, msk, ttype, labels, py, rd = batch
        ids, msk, ttype, labels = ids.to(device), msk.to(device), ttype.to(device), labels.to(device)
        logits = model(ids, msk, ttype, py.to(device), rd.to(device))
        loss = loss_fun(labels, logits)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        avg = total_loss / (batch_ind + 1)
        pbar.set_description('epoch %d/%d' % (epoch + 1, hp['epochs']))
        pbar.set_postfix(loss=avg, lr=optimizer.param_groups[0]['lr'])
        if (batch_ind + 1) % max(args.log_every, 1) == 0 or batch_ind == len(train_loader) - 1:
            print('[train] epoch %d/%d step %d/%d loss %.4f lr %.2e'
                  % (epoch + 1, hp['epochs'], batch_ind + 1, len(train_loader),
                     avg, optimizer.param_groups[0]['lr']), flush=True)
        if args.max_steps and batch_ind + 1 >= args.max_steps:
            print('[warn] --max_steps %d：本 epoch 提前结束（仅冒烟用）' % args.max_steps, flush=True)
            break

    valid_result, _ = run_eval(valid_loader, 'valid')
    valid_f1 = valid_result['f1']
    if valid_f1 > best_f1:
        best_f1 = valid_f1
        torch.save(model.state_dict(), best_path)
        torch.save(model.state_dict(),
                   os.path.join(out_dir, 'model_state_dict_%d.pt' % epoch))
        print('[best] epoch %d/%d dev_f1=%.4f *' % (epoch + 1, hp['epochs'], valid_f1), flush=True)
    else:
        print('[best] epoch %d/%d dev_f1=%.4f best=%.4f' % (epoch + 1, hp['epochs'], valid_f1, best_f1),
              flush=True)
    with open(os.path.join(out_dir, 'dev_history.json'), 'w', encoding='utf-8') as f:
        json.dump({'best_dev_f1': best_f1, 'last_epoch': epoch + 1}, f, indent=2)
    print('[epoch] done in %.1f min' % ((time.time() - started) / 60), flush=True)

# 用最好的 checkpoint 评测试集
if os.path.exists(best_path):
    model.load_state_dict(torch.load(best_path, map_location=device))
    print('[test] loading best checkpoint %s' % best_path, flush=True)

test_loader = make_loader(test_data, False)
test_result, rows = run_eval(test_loader, 'test', save_rows=True,
                             extra={'best_valid_f1': round(best_f1, 4),
                                    'use_gate': not args.no_gate,
                                    'seed': args.seed})
with open(os.path.join(out_dir, 'metrics_test.json'), 'w', encoding='utf-8') as f:
    json.dump(test_result, f, ensure_ascii=False, indent=2)
with open(os.path.join(out_dir, 'predictions_test.json'), 'w', encoding='utf-8') as f:
    json.dump(rows, f, ensure_ascii=False)

if model.gate is not None and model.last_gate is not None:
    g = model.last_gate.reshape(-1, 3)
    print('[gate] 均值 %.4f / %.4f / %.4f  标准差 %.4f / %.4f / %.4f'
          % (g[:, 0].mean(), g[:, 1].mean(), g[:, 2].mean(),
             g[:, 0].std(), g[:, 1].std(), g[:, 2].std()), flush=True)

print('[done] %s' % out_dir, flush=True)
print('[done] P=%.4f R=%.4f F1=%.4f' % (test_result['precision'], test_result['recall'],
                                        test_result['f1']), flush=True)