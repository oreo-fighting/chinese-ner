# coding=utf-8
"""一键训练 + 汇总。

用法（在仓库根目录下）：
    python run_all.py                      # 5 个 CRF + GlobalPointer，seed=123
    python run_all.py --seeds 123 456 789  # 每个模型跑 3 个 seed，并汇总 mean±std
    python run_all.py --only bert_crf      # 只跑某个
    python run_all.py --only global_pointer # 只跑 GlobalPointer
    python run_all.py --skip_gp            # 只跑 5 个 CRF
    python run_all.py --variant variant_fromscratch.json   # 从零训练的版本
    python run_all.py --dry_run            # 只打印命令

CRF 会写到 checkpoints/seed_<seed>/<name>/，GlobalPointer 会写到
GlobalPointer.../outputs/ich_ner/seed_<seed>/，最后汇总成 summary.csv / summary.md。
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import math
from statistics import mean, stdev

ROOT = os.path.dirname(os.path.abspath(__file__))

CRF_MODELS = [
    ('pytorch_bert_bilstm_crf_ner-bert', 'bert_crf', 'BERT + CRF（基线）'),
    ('pytorch_bert_bilstm_crf_ner-main', 'bert_bilstm_crf', 'BERT + BiLSTM + CRF'),
    ('pytorch_bert_bilstm_crf_ner-pinyin', 'bert_pinyin_crf', 'BERT + 拼音 + CRF'),
    ('pytorch_bert_bilstm_crf_ner-radical', 'bert_radical_crf', 'BERT + 部首 + CRF'),
    ('pytorch_bert_bilstm_crf_ner-pinyin-radical', 'bert_pinyin_radical_crf',
     'BERT + 拼音 + 部首 + 门控 + CRF（我的）'),
]

GP_DIR = os.path.join('GlobalPointer_pytorch-main', 'GlobalPointer_pytorch-main')
GP_MODEL = (GP_DIR, 'global_pointer', 'GlobalPointer（可处理重叠实体）')


def run_crf(python, model_dir, variant_file, seed, extra_args):
    workdir = os.path.join(ROOT, model_dir)
    cmd = [
        python, '-u', 'main.py',
        '--variant_file', variant_file,
        '--seed', str(seed),
        '--output_dir', os.path.join('.', 'checkpoints', 'seed_%s' % seed),
        '--log_dir', os.path.join('.', 'logs', 'seed_%s' % seed),
    ] + extra_args
    print('\n>>> [%s] seed=%s' % (model_dir, seed), flush=True)
    print('    ' + ' '.join(cmd), flush=True)
    started = time.time()
    env = os.environ.copy()
    env.setdefault('PYTHONUNBUFFERED', '1')
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    result = subprocess.run(cmd, cwd=workdir, env=env)
    print('    returncode=%d, %.1f min' % (result.returncode, (time.time() - started) / 60),
          flush=True)
    return result.returncode


def run_gp(python, seed):
    workdir = os.path.join(ROOT, GP_DIR)
    cmd = [python, '-u', 'train.py', '--seed', str(seed), '--output_suffix', 'seed_%s' % seed]
    print('\n>>> [%s] seed=%s' % (GP_DIR, seed), flush=True)
    print('    ' + ' '.join(cmd), flush=True)
    started = time.time()
    env = os.environ.copy()
    env.setdefault('PYTHONUNBUFFERED', '1')
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    result = subprocess.run(cmd, cwd=workdir, env=env)
    print('    returncode=%d, %.1f min' % (result.returncode, (time.time() - started) / 60),
          flush=True)
    return result.returncode


def collect_crf(rows, seeds, jobs):
    for seed in seeds:
        for model_dir, name, desc in jobs:
            ckpt = os.path.join(ROOT, model_dir, 'checkpoints', 'seed_%s' % seed,
                                name, 'metrics_test.json')
            if not os.path.exists(ckpt):
                continue
            with open(ckpt, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
            rows.append({
                'model': name,
                'desc': desc,
                'seed': seed,
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'f1': metrics['f1'],
                'sent_em': metrics.get('sent_em', ''),
                'dev_best': (metrics.get('best_dev') or {}).get('f1', ''),
            })


def collect_gp(rows, seeds, include_gp):
    if not include_gp:
        return
    for seed in seeds:
        ckpt = os.path.join(ROOT, GP_DIR, 'outputs', 'ich_ner',
                            'seed_%s' % seed, 'metrics_test.json')
        if not os.path.exists(ckpt):
            continue
        with open(ckpt, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
        rows.append({
            'model': GP_MODEL[1],
            'desc': GP_MODEL[2],
            'seed': seed,
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'sent_em': '',
            'dev_best': metrics.get('best_valid_f1', ''),
        })


def _as_float(value):
    try:
        if value == '':
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean_std(values):
    nums = [_as_float(v) for v in values]
    nums = [v for v in nums if v is not None and math.isfinite(v)]
    if not nums:
        return ''
    if len(nums) == 1:
        return '%.4f' % nums[0]
    return '%.4f±%.4f' % (mean(nums), stdev(nums))


def add_mean_std_rows(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row['model'], []).append(row)
    summary_rows = []
    for model, items in grouped.items():
        if len(items) <= 1:
            continue
        summary_rows.append({
            'model': model,
            'desc': items[0]['desc'],
            'seed': 'mean±std',
            'precision': _mean_std([x['precision'] for x in items]),
            'recall': _mean_std([x['recall'] for x in items]),
            'f1': _mean_std([x['f1'] for x in items]),
            'sent_em': _mean_std([x['sent_em'] for x in items]),
            'dev_best': _mean_std([x['dev_best'] for x in items]),
        })
    rows.extend(summary_rows)


def write_summary(rows):
    if not rows:
        print('没有找到 metrics_test.json，无法汇总')
        return
    csv_path = os.path.join(ROOT, 'summary.csv')
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = ['| 模型 | seed | P | R | F1 | 句级全对 | dev 最高 |', '|---|---|---|---|---|---|---|']
    for row in rows:
        lines.append('| %s | %s | %s | %s | **%s** | %s | %s |'
                     % (row['desc'], row['seed'], row['precision'], row['recall'],
                        row['f1'], row['sent_em'], row['dev_best']))
    md = '\n'.join(lines)
    with open(os.path.join(ROOT, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(md + '\n')
    print('\n' + md)
    print('\n已写入 summary.csv / summary.md')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=[123])
    parser.add_argument('--only', default=None, help='只跑名字包含该字符串的模型')
    parser.add_argument('--variant', default='variant.json')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--skip_gp', action='store_true',
                        help='只跑 5 个 CRF，不跑 GlobalPointer')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--extra', nargs=argparse.REMAINDER, default=[],
                        help='透传给 main.py 的其它参数，例如 --extra --epoch 5')
    args = parser.parse_args()

    crf_jobs = [m for m in CRF_MODELS if args.only is None or args.only in m[1] or args.only in m[0]]
    include_gp = (not args.skip_gp and
                  (args.only is None or args.only in GP_MODEL[1] or args.only in GP_MODEL[0]))
    if not crf_jobs and not include_gp:
        choices = [m[1] for m in CRF_MODELS] + [GP_MODEL[1]]
        print('没有匹配的模型，可选：%s' % ', '.join(choices))
        return

    failed = []
    for seed in args.seeds:
        for model_dir, name, desc in crf_jobs:
            if args.dry_run:
                print('[dry] %s  seed=%s  variant=%s' % (model_dir, seed, args.variant),
                      flush=True)
                continue
            code = run_crf(args.python, model_dir, args.variant, seed, args.extra)
            if code != 0:
                failed.append((model_dir, seed, code))
                print('!!! %s seed=%s 失败（returncode=%d），继续下一个' % (model_dir, seed, code))
        if include_gp:
            if args.dry_run:
                print('[dry] %s  seed=%s' % (GP_DIR, seed), flush=True)
            else:
                code = run_gp(args.python, seed)
                if code != 0:
                    failed.append((GP_DIR, seed, code))
                    print('!!! %s seed=%s 失败（returncode=%d），继续下一个' % (GP_DIR, seed, code))

    if args.dry_run:
        return
    rows = []
    collect_crf(rows, args.seeds, crf_jobs)
    collect_gp(rows, args.seeds, include_gp)
    add_mean_std_rows(rows)
    write_summary(rows)
    if failed:
        print('\n以下任务失败，需要检查：')
        for item in failed:
            print('  - %s seed=%s rc=%d' % item)


if __name__ == '__main__':
    main()
