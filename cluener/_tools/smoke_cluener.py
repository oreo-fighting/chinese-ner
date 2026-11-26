# coding=utf-8
"""CLUENER 工作区的离线自检（不训练，只读真实特征 + 建模型 + 前向一步）。

检查六件事：
    1. data/cluener 的特征缓存版本与代码一致，能直接复用（不重建）
    2. pkl 里三路 id 都在合法范围内（标签 < 41，拼音 < 402，部首 < 211）
    3. 三种融合方式（门控 / 归一化拼接 / 直接拼接）都能建起来并前向一次
    4. 分类头输入维度都是 864，只有开 concat_norm 时才有 concat_norms
    5. 损失是有限值
    6. GP 侧的 cluener jsonl 能解析，类型数是 10

用法：
    python _tools/smoke_cluener.py
"""
import json
import os
import pickle
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_DIR = os.path.join(ROOT, 'pytorch_bert_bilstm_crf_ner-pinyin-radical')
GP_DIR = os.path.join(ROOT, 'GlobalPointer_pytorch-main', 'GlobalPointer_pytorch-main')

CASES = [
    ('gate（本文）', ['--use_gate', 'True', '--concat_norm', 'False']),
    ('LN + concat', ['--use_gate', 'False', '--concat_norm', 'True']),
    ('raw concat', ['--use_gate', 'False', '--concat_norm', 'False']),
]

BASE_ARGV = [
    '--data_dir', '../data/cluener', '--data_name', 'cluener',
    '--num_workers', '0', '--use_pinyin', 'True', '--use_radical', 'True',
]


def check_features(args, preprocess_ich):
    """复用已有特征；不一致会抛异常，这里原样暴露。"""
    pinyin_vocab, radical_vocab = preprocess_ich.ensure_features(args)
    meta_path = os.path.join(args.data_dir, 'final_data', 'feature_meta.json')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    print('[1] 特征复用 ok：version=%s  num_tags=%d  pinyin=%d  radical=%d'
          % (meta['version'], meta['num_tags'], pinyin_vocab, radical_vocab))
    print('    train/dev/test = %d / %d / %d'
          % (meta['train_size'], meta['dev_size'], meta['test_size']))
    return meta, pinyin_vocab, radical_vocab


def check_ranges(args, meta, pinyin_vocab, radical_vocab):
    path = os.path.join(args.data_dir, 'final_data', 'test.pkl')
    with open(path, 'rb') as f:
        features = pickle.load(f)
    if isinstance(features, tuple):
        features = features[0]
    bad = 0
    max_lab = max_py = max_rad = 0
    for ft in features:
        max_lab = max(max_lab, max(ft.labels))
        if getattr(ft, 'pinyin_ids', None) is not None:
            max_py = max(max_py, max(ft.pinyin_ids))
        if getattr(ft, 'radical_ids', None) is not None:
            max_rad = max(max_rad, max(ft.radical_ids))
    ok = True
    if max_lab >= meta['num_tags']:
        print('[2] FAIL 标签越界：max=%d >= num_tags=%d' % (max_lab, meta['num_tags']))
        ok = False
    if max_py >= pinyin_vocab:
        print('[2] FAIL 拼音 id 越界：max=%d >= 词表=%d' % (max_py, pinyin_vocab))
        ok = False
    if max_rad >= radical_vocab:
        print('[2] FAIL 部首 id 越界：max=%d >= 词表=%d' % (max_rad, radical_vocab))
        ok = False
    if ok:
        print('[2] id 范围 ok：标签 max=%d(<%d)  拼音 max=%d(<%d)  部首 max=%d(<%d)'
              % (max_lab, meta['num_tags'], max_py, pinyin_vocab, max_rad, radical_vocab))
    print('    test 条数 = %d' % len(features))
    return ok, features


def collate(batch):
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch])
    return out


def check_models(args_cls, features, pinyin_vocab, radical_vocab, BertNerModel):
    from torch.utils.data import DataLoader
    import dataset as ds_mod

    idx = list(range(min(4, len(features))))
    samples = [features[i] for i in idx]
    loader = DataLoader(ds_mod.NerDataset(samples), batch_size=4, shuffle=False,
                        num_workers=0)
    batch = next(iter(loader))

    print('\n[3] 三种融合方式（真实 cluener 数据，batch=4）')
    print('    %-14s %10s %10s %8s %8s %10s' %
          ('融合方式', '参数量M', '头输入维', 'gate', 'norms', 'loss'))
    ok = True
    for name, argv in CASES:
        a = args_cls().get_parser(BASE_ARGV + argv)
        a.pinyin_vocab_size = pinyin_vocab
        a.radical_vocab_size = radical_vocab
        model = BertNerModel(a)
        model.eval()

        head_in = model.mid_linear[0].in_features
        has_norms = hasattr(model, 'concat_norms')
        n_param = sum(p.numel() for p in model.parameters()) / 1e6

        with torch.no_grad():
            (loss, _dec), gate = model(
                batch['token_ids'], batch['attention_masks'], batch['token_type_ids'],
                batch.get('pinyin_ids'), batch.get('radical_ids'), batch['labels'],
                return_gate=True)
        loss_val = float(loss)

        print('    %-14s %10.2f %10d %8s %8s %10.4f' %
              (name, n_param, head_in,
               'yes' if gate is not None else '-',
               'yes' if has_norms else '-', loss_val))

        if head_in != 864:
            print('      FAIL 头输入应为 864，实际 %d' % head_in); ok = False
        if not torch.isfinite(loss):
            print('      FAIL 损失不是有限值'); ok = False
        if name.startswith('LN') and not has_norms:
            print('      FAIL 开了 concat_norm 却无 concat_norms'); ok = False
        if name.startswith('raw') and has_norms:
            print('      FAIL 未开 concat_norm 却有 concat_norms'); ok = False
    return ok


def check_gp():
    d = os.path.join(GP_DIR, 'datasets', 'cluener')
    print('\n[4] GP 侧数据')
    ok = True
    with open(os.path.join(d, 'ent2id.json'), 'r', encoding='utf-8') as f:
        ent2id = json.load(f)
    if len(ent2id) != 10:
        print('    FAIL 类型数应为 10，实际 %d' % len(ent2id)); ok = False
    for split in ('train', 'dev', 'test'):
        p = os.path.join(d, '%s_gp.jsonl' % split)
        if not os.path.exists(p):
            print('    FAIL 缺 %s_gp.jsonl' % split); ok = False
            continue
        n = 0
        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    json.loads(line)
                    n += 1
        print('    %-5s %d 句' % (split, n))
    print('    类型数 = %d  %s' % (len(ent2id), 'ok' if ok else 'FAIL'))
    return ok


def main():
    os.chdir(MODEL_DIR)
    sys.path.insert(0, MODEL_DIR)

    from config import Args                    # noqa: E402
    from bert_ner_model import BertNerModel    # noqa: E402
    import preprocess_ich                      # noqa: E402

    torch.manual_seed(0)
    args = Args().get_parser(
        ['--data_dir', '../data/cluener', '--data_name', 'cluener',
         '--num_workers', '0', '--use_pinyin', 'True', '--use_radical', 'True'])

    meta, pv, rv = check_features(args, preprocess_ich)
    ok2, features = check_ranges(args, meta, pv, rv)
    ok3 = check_models(Args, features, pv, rv, BertNerModel)
    ok4 = check_gp()

    all_ok = ok2 and ok3 and ok4
    print('\n结论：%s' % ('全部通过' if all_ok else '有失败项'))
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())