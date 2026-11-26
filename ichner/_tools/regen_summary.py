# coding=utf-8
"""从磁盘上已有的 metrics_test.json 重新生成 summary.csv / summary.md。

为什么需要这个
--------------
run_all.py 最后的汇总只覆盖「本次实际跑的模型」：
用 `--only global_pointer --seeds 789` 单独补跑 GP 时，crf_jobs 是空的，
汇总里就只剩 GP 那一行，把之前 15 行的 summary.csv / summary.md 覆盖掉了。

这个脚本不看「本次跑了什么」，而是扫描磁盘上所有模型、所有 seed 的
metrics_test.json，所以任何时候都能把完整的表还原出来。

输出格式直接复用 run_all.py 里的函数，与它自己写的完全一致
（同样的列序、同样的 mean±std 行、同样写到 summary.csv / summary.md）。

用法（在 ~/new_model 下）
------------------------
    python _tools/regen_summary.py                    # 自动发现所有 seed
    python _tools/regen_summary.py --seeds 123 456 789
    python _tools/regen_summary.py --dry_run          # 只打印，不覆盖文件
    python _tools/regen_summary.py --out_dir /tmp/x   # 写到别处（备份用）
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run_all  # noqa: E402  复用它的 collect_* / add_mean_std_rows / write_summary


class _TolerantJson(object):
    """json 的替身：只重写 load，容忍带 BOM 的文件。

    run_all 里写死了 open(..., encoding='utf-8')，遇到 BOM 会抛
    "Unexpected UTF-8 BOM"。正常跑出来的 metrics_test.json 没有 BOM，
    但手工编辑/工具改写过就可能带上，恢复脚本不该因此失败。
    """

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def load(self, fp):
        return self._real.loads(fp.read().lstrip(u'\ufeff'))


run_all.json = _TolerantJson(json)


def discover_seeds():
    """扫出磁盘上实际存在的 seed，避免指定了不存在的 seed 导致表格缺行。"""
    seeds = set()
    for model_dir, name, _desc in run_all.CRF_MODELS:
        base = os.path.join(ROOT, model_dir, 'checkpoints')
        if not os.path.isdir(base):
            continue
        for d in os.listdir(base):
            if d.startswith('seed_') and d[5:].isdigit():
                if os.path.exists(os.path.join(base, d, name, 'metrics_test.json')):
                    seeds.add(int(d[5:]))
    gp_base = os.path.join(ROOT, run_all.GP_DIR, 'outputs', 'ich_ner')
    if os.path.isdir(gp_base):
        for d in os.listdir(gp_base):
            if d.startswith('seed_') and d[5:].isdigit():
                if os.path.exists(os.path.join(gp_base, d, 'metrics_test.json')):
                    seeds.add(int(d[5:]))
    return sorted(seeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=None,
                        help='不指定就自动扫描磁盘上所有存在的 seed')
    parser.add_argument('--dry_run', action='store_true', help='只打印，不写文件')
    parser.add_argument('--out_dir', default=None, help='写到这个目录，默认写回 ~/new_model')
    args = parser.parse_args()

    seeds = args.seeds if args.seeds else discover_seeds()
    if not seeds:
        print('没找到任何 metrics_test.json，检查一下路径')
        return 1
    print('扫描到的 seed：%s' % ', '.join(str(s) for s in seeds))

    rows = []
    run_all.collect_crf(rows, seeds, run_all.CRF_MODELS)
    run_all.collect_gp(rows, seeds, True)
    if not rows:
        print('没有可汇总的结果')
        return 1
    run_all.add_mean_std_rows(rows)

    # write_summary 只认 run_all.ROOT，所以临时改一下它指向哪里
    original_root = run_all.ROOT
    tmp_dir = None
    try:
        if args.out_dir:
            run_all.ROOT = os.path.abspath(args.out_dir)
            os.makedirs(run_all.ROOT, exist_ok=True)
        elif args.dry_run:
            tmp_dir = tempfile.mkdtemp(prefix='summary_')
            run_all.ROOT = tmp_dir
        run_all.write_summary(rows)
    finally:
        run_all.ROOT = original_root
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if args.dry_run:
        print('\n[--dry_run] 上面的表没有写进磁盘，summary.csv / summary.md 保持原样')
    else:
        print('\n已写入 %s' % os.path.join(run_all.ROOT, 'summary.csv'))
        print('已写入 %s' % os.path.join(run_all.ROOT, 'summary.md'))
    return 0


if __name__ == '__main__':
    sys.exit(main())