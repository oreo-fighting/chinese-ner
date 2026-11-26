# coding=utf-8
"""concat_norm 分支的离线自检（不训练，只建模型 + 前向）。

检查三件事：
    1. 三种融合方式建出来的模型，分类头输入维度都是 864（768+64+32）
    2. 只有开 --concat_norm 时才存在 self.concat_norms
    3. 前向能跑通，损失是有限值
用法：
    python _tools/smoke_concat.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(os.path.dirname(HERE), 'pytorch_bert_bilstm_crf_ner-pinyin-radical')
os.chdir(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)

from config import Args                    # noqa: E402
from bert_ner_model import BertNerModel    # noqa: E402

CASES = [
    ('gate（本文）', ['--variant_file', 'variant.json']),
    ('LN + concat', ['--variant_file', 'variant.json', '--use_gate', 'False',
                     '--concat_norm', 'True']),
    ('raw concat', ['--variant_file', 'variant.json', '--use_gate', 'False',
                    '--concat_norm', 'False']),
]


def main():
    torch.manual_seed(0)
    B, L = 2, 16
    tok = torch.randint(100, 20000, (B, L))
    mask = torch.ones(B, L, dtype=torch.long)
    tt = torch.zeros(B, L, dtype=torch.long)
    py = torch.randint(4, 394, (B, L))
    rad = torch.randint(4, 212, (B, L))
    py[:, -4:] = 0
    rad[:, -4:] = 0
    labels = torch.randint(0, 33, (B, L))

    print('%-14s %10s %10s %8s %8s %8s' %
          ('融合方式', '参数量M', '头输入维', 'gate', 'norms', 'loss'))
    ok = True
    for name, argv in CASES:
        args = Args().get_parser(argv)
        args.pinyin_vocab_size = 394
        args.radical_vocab_size = 212
        model = BertNerModel(args)
        model.eval()

        head_in = model.mid_linear[0].in_features
        has_norms = hasattr(model, 'concat_norms')
        n_param = sum(p.numel() for p in model.parameters()) / 1e6

        with torch.no_grad():
            (loss, _decoded), gate = model(tok, mask, tt, py, rad, labels, return_gate=True)

        loss_val = float(loss)
        print('%-14s %10.2f %10d %8s %8s %8.4f' %
              (name, n_param, head_in,
               'yes' if gate is not None else '-',
               'yes' if has_norms else '-', loss_val))

        if head_in != 864:
            print('  [FAIL] 分类头输入维度应为 864，实际 %d' % head_in)
            ok = False
        if not torch.isfinite(loss):
            print('  [FAIL] 损失不是有限值')
            ok = False
        if name.startswith('LN') and not has_norms:
            print('  [FAIL] 开了 concat_norm 却没有 concat_norms')
            ok = False
        if name.startswith('raw') and has_norms:
            print('  [FAIL] 没开 concat_norm 却建了 concat_norms')
            ok = False

    print('\n结论：%s' % ('全部通过' if ok else '有失败项'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())