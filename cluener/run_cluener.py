# coding=utf-8
"""在 CLUENER 2020 上跑六组消融，并汇总结果。

前提：`data/cluener/` 已经放好（mid_data + final_data 或让对方自动重建）。
代码只用 `pytorch_bert_bilstm_crf_ner-pinyin-radical` 这一个目录，
靠命令行覆盖 variant.json 切换结构，所以六个变体的代码完全一致。

每个 seed 的输出落在 checkpoints_cluener/seed_<seed>/ 下，
所以三个 seed 可以同时起三个进程并行跑，互不覆盖。

用法：
    python run_cluener.py                      # 跑全部六组（seed 123）
    python run_cluener.py --seeds 123 456 789  # 一次跑三个 seed（串行）
    python run_cluener.py --seeds 456 --epoch 10   # 只跑一个 seed
    python run_cluener.py --only gate          # 只跑名字里含 gate 的那组
    python run_cluener.py --dry_run            # 只打印命令
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
WORKDIR = os.path.join(ROOT, 'pytorch_bert_bilstm_crf_ner-pinyin-radical')
DATA_DIR = '../data/cluener'
# 注意：main.py 的 ckpt_dir 是 output_dir/model_name，不含 seed。
# 所以每个 seed 必须给独立的 output_dir / log_dir，否则多个 seed 会互相覆盖。
OUT_TMPL = '../checkpoints_cluener/seed_%d/'
LOG_TMPL = '../logs_cluener/seed_%d/'


def out_dir(seed):
    return OUT_TMPL % seed


def log_dir(seed):
    return LOG_TMPL % seed

# (model_name, use_pinyin, use_radical, use_gate, 说明)
CONDITIONS = [
    ('cluener_bert_crf',                 'False', 'False', 'False', '① BERT+CRF（主基线）'),
    ('cluener_bert_pinyin_crf',          'True',  'False', 'False', '② BERT+拼音'),
    ('cluener_bert_radical_crf',         'False', 'True',  'False', '③ BERT+部首'),
    ('cluener_concat_pinyin_radical',    'True',  'True',  'False', '④ 拼音+部首直接拼（去门控）'),
    ('cluener_ln_concat_pinyin_radical', 'True',  'True',  'False', '⑥ 拼音+部首 归一化后拼接'),
    ('cluener_gate_pinyin_radical',      'True',  'True',  'True',  '⑤ 拼音+部首+门控（我们的）'),
]

# 需要额外加 --concat_norm True 的组（与 ICH 侧的消融口径一致）
CONCAT_NORM = {'cluener_ln_concat_pinyin_radical'}


def build_cmd(name, use_py, use_rad, use_gate, seed, epoch, extra):
    cmd = [
        sys.executable, '-u', 'main.py',
        '--data_dir', DATA_DIR, '--data_name', 'cluener',
        '--log_dir', log_dir(seed), '--output_dir', out_dir(seed),
        '--model_name', name, '--seed', str(seed),
        '--use_pinyin', use_py, '--use_radical', use_rad, '--use_gate', use_gate,
        '--epoch', str(epoch), '--num_workers', '0',
    ]
    if name in CONCAT_NORM:
        cmd += ['--concat_norm', 'True']
    return cmd + extra


def collect(seeds):
    rows = []
    for name, _, _, _, desc in CONDITIONS:
        for seed in seeds:
            ckpt = os.path.join(ROOT, 'checkpoints_cluener', 'seed_%d' % seed, name)
            path = os.path.join(ckpt, 'metrics_test.json')
            if not os.path.exists(path):
                continue
            with open(path, 'r', encoding='utf-8') as f:
                m = json.load(f)
            rows.append({
                'model': name, 'desc': desc, 'seed': seed,
                'precision': m.get('precision'), 'recall': m.get('recall'),
                'f1': m.get('f1'), 'sent_em': m.get('sent_em'),
            })
    return rows


def write_summary(rows, seeds=None):
    if not rows:
        print('没有找到 metrics_test.json，无法汇总')
        return
    header = ['model', 'seed', 'P', 'R', 'F1', 'sent_em', '说明']
    lines = ['| ' + ' | '.join(header) + ' |',
             '|' + '|'.join(['---'] * len(header)) + '|']
    for r in rows:
        lines.append('| %s | %d | %.4f | %.4f | %.4f | %.4f | %s |' % (
            r['model'], r['seed'], r['precision'], r['recall'],
            r['f1'], r['sent_em'], r['desc']))
    md = '\n'.join(lines)
    tag = '_'.join(str(s) for s in seeds) if seeds else 'all'
    path = os.path.join(ROOT, 'summary_cluener_seed%s.md' % tag)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(md + '\n')
    print('\n' + md)
    print('\n已写入 %s' % path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[123])
    parser.add_argument('--epoch', type=int, default=10,
                        help='CLUENER 上 10 个 epoch 足够（605 batch/epoch）')
    parser.add_argument('--only', default=None, help='只跑名字含该字符串的那组')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--extra', nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()

    if not os.path.isdir(os.path.join(ROOT, 'data', 'cluener', 'mid_data')):
        raise SystemExit('找不到 data/cluener/mid_data，先把数据放好')

    started = time.time()
    for seed in args.seeds:
        for name, use_py, use_rad, use_gate, desc in CONDITIONS:
            if args.only and args.only not in name:
                continue
            cmd = build_cmd(name, use_py, use_rad, use_gate, seed, args.epoch, args.extra)
            print('\n>>> [%s] seed=%d  %s' % (name, seed, desc), flush=True)
            if args.dry_run:
                print('    ' + ' '.join(cmd))
                continue
            t0 = time.time()
            ret = subprocess.run(cmd, cwd=WORKDIR)
            print('<<< [%s] 用时 %.1f 分钟，退出码 %d'
                  % (name, (time.time() - t0) / 60, ret.returncode), flush=True)

    if not args.dry_run:
        print('\n总用时 %.1f 分钟' % ((time.time() - started) / 60))
        write_summary(collect(args.seeds), args.seeds)


if __name__ == '__main__':
    main()