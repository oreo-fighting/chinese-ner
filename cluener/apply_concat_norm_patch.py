# coding=utf-8
"""给已有的模型代码打 concat 消融补丁（原地修改，不覆盖整文件）。

为什么不直接覆盖 config.py / bert_ner_model.py：
    这些文件在不同副本上可能已经各自改过（路径、其他修复），整文件覆盖会把
    别处的改动冲掉。这里只在指定位置插几行，插完自动做语法检查，
    失败会明确报出是哪个锚点没找到。

改动内容（幂等，跑两次不会重复插）：
    config.py
        1. BOOL_ARGS 里加 'concat_norm'
        2. 加 --concat_norm 参数（插在 --gate_hidden 前面）
    bert_ner_model.py
        3. __init__ 里加 concat_norm 分支的 LayerNorm 列表（插在 gated_fusion 之后）
        4. encode() 里加「先归一化再拼接」分支（插在 return torch.cat 之前）

语义：
    --use_gate True                      逐流 LayerNorm + 门控加权（本文方法）
    --use_gate False --concat_norm True  逐流 LayerNorm + 直接拼接（公平对照）
    --use_gate False --concat_norm False 直接拼接（会被 768 维 BERT 淹没）

用法：
    cd ~/new_model
    python apply_concat_norm_patch.py --check     # 只看状态，不改
    python apply_concat_norm_patch.py             # 打补丁
    python apply_concat_norm_patch.py --revert    # 撤销（从 .bak_concat_norm 恢复）
"""
import argparse
import glob
import os
import py_compile
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIR_PATTERN = 'pytorch_bert_bilstm_crf_ner-*'
BAK_SUFFIX = '.bak_concat_norm'

ARG_BLOCK = """        parser.add_argument('--concat_norm', default='False', type=str,
                            help='use_gate=False 时是否先对每一路做 LayerNorm 再拼接；'
                                 '门控内部自带 LayerNorm，不打开这个开关，'
                                 '64/32 维的拼音/部首嵌入会被 768 维 BERT 输出淹没')
"""

INIT_BLOCK = """        # 消融用的「归一化 + 直接拼接」：和门控走同样的 LayerNorm，
        # 只把「三路逐元素加权」换成恒等 1，这样 gate vs concat 的差异只来自门控
        self.concat_norm = ((not self.use_gate)
                            and getattr(args, 'concat_norm', 'False') == 'True'
                            and len(dims) > 1)
        if self.concat_norm:
            self.concat_norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
"""

ENCODE_BLOCK = """        if getattr(self, 'concat_norm', False):
            streams = [norm(x) for norm, x in zip(self.concat_norms, streams)]
"""


def read_text(path):
    with open(path, 'rb') as f:
        raw = f.read()
    bom = raw.startswith(b'\xef\xbb\xbf')
    text = raw.decode('utf-8-sig')
    return text, bom


def write_text(path, text, bom):
    if os.path.exists(path + BAK_SUFFIX) is False:
        shutil.copy2(path, path + BAK_SUFFIX)
    with open(path, 'w', encoding='utf-8-sig' if bom else 'utf-8', newline='') as f:
        f.write(text)


def patch_config(path, glue):
    """返回 (状态, 说明)。glue 是换行符（'\n' 或 '\r\n'）。"""
    text, bom = read_text(path)
    t = text.replace('\r\n', '\n')
    notes = []

    if 'concat_norm' in t and "'concat_norm'," in t:
        return 'skip', 'config.py 已打过补丁'

    old = "    'use_pinyin', 'use_radical', 'use_gate',\n)"
    new = "    'use_pinyin', 'use_radical', 'use_gate', 'concat_norm',\n)"
    if old in t:
        t = t.replace(old, new, 1)
        notes.append("BOOL_ARGS 已加入 'concat_norm'")
    elif "'use_pinyin', 'use_radical', 'use_gate', 'concat_norm'" not in t:
        return 'fail', "config.py: 找不到 BOOL_ARGS 那一行（'use_pinyin', 'use_radical', 'use_gate',）"

    anchor = "        parser.add_argument('--gate_hidden', default=128, type=int)\n"
    if "--concat_norm" not in t:
        if anchor not in t:
            return 'fail', "config.py: 找不到 --gate_hidden 那一行，无法定位插入点"
        t = t.replace(anchor, ARG_BLOCK + anchor, 1)
        notes.append('已加入 --concat_norm 参数')

    if glue == '\r\n':
        t = t.replace('\n', '\r\n')
    write_text(path, t, bom)
    return 'ok', 'config.py: ' + '；'.join(notes)


def patch_model(path, glue):
    text, bom = read_text(path)
    t = text.replace('\r\n', '\n')
    notes = []

    if 'concat_norms' in t:
        return 'skip', 'bert_ner_model.py 已打过补丁'

    marker = ("            self.gated_fusion = GatedFusion(dims, hidden=args.gate_hidden,\n"
              "                                            dropout=args.dropout)\n")
    if marker in t:
        t = t.replace(marker, marker + INIT_BLOCK, 1)
        notes.append('已加入 concat_norm 分支的 LayerNorm')
    else:
        import re
        m = re.search(r'( *)self\.gated_fusion = GatedFusion\((?:[^()]|\([^()]*\))*\)\n', t)
        if not m:
            return 'fail', 'bert_ner_model.py: 找不到 self.gated_fusion = GatedFusion(...)'
        t = t[:m.end()] + INIT_BLOCK + t[m.end():]
        notes.append('已加入 concat_norm 分支的 LayerNorm（正则定位）')

    tail = "        return torch.cat(streams, dim=-1), None\n"
    if tail not in t:
        return 'fail', "bert_ner_model.py: 找不到 'return torch.cat(streams, dim=-1), None'"
    t = t.replace(tail, ENCODE_BLOCK + tail, 1)
    notes.append('encode() 已加入「先归一化再拼接」分支')

    if glue == '\r\n':
        t = t.replace('\n', '\r\n')
    write_text(path, t, bom)
    return 'ok', 'bert_ner_model.py: ' + '；'.join(notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='只检查状态，不修改')
    ap.add_argument('--revert', action='store_true', help='从 .bak_concat_norm 恢复')
    ap.add_argument('--root', default=HERE, help='工作区根目录（默认脚本所在目录）')
    ap.add_argument('--only', default=None,
                    help='只处理名字包含该子串的目录，例如 pinyin-radical')
    args = ap.parse_args()

    dirs = sorted(glob.glob(os.path.join(args.root, DIR_PATTERN)))
    dirs = [d for d in dirs if os.path.isdir(d)]
    if args.only:
        dirs = [d for d in dirs if args.only in os.path.basename(d)]
    if not dirs:
        print("[fail] 在 %s 下没找到匹配的目录" % args.root)
        return 2

    print('工作区：%s' % args.root)
    print('待处理 %d 个目录\n' % len(dirs))

    if args.revert:
        for d in dirs:
            for name in ('config.py', 'bert_ner_model.py'):
                p = os.path.join(d, name)
                if os.path.exists(p + BAK_SUFFIX):
                    shutil.move(p + BAK_SUFFIX, p)
                    print('  [revert] %s' % os.path.relpath(p, args.root))
        print('\n已恢复原文件。')
        return 0

    n_ok = n_skip = n_fail = 0
    for d in dirs:
        print(os.path.basename(d))
        for name, fn in (('config.py', patch_config), ('bert_ner_model.py', patch_model)):
            p = os.path.join(d, name)
            if not os.path.exists(p):
                print('  [fail] %s 不存在' % name)
                n_fail += 1
                continue

            if args.check:
                text, _ = read_text(p)
                done = ('--concat_norm' in text) if name == 'config.py' else ('concat_norms' in text)
                print('  [%s] %s' % ('已打补丁' if done else '未打补丁', name))
                n_ok += 1 if done else 0
                n_skip += 0 if done else 1
                continue

            raw = open(p, 'rb').read()
            glue = '\r\n' if b'\r\n' in raw else '\n'
            status, msg = fn(p, glue)
            if status == 'fail':
                print('  [FAIL] %s' % msg)
                n_fail += 1
                continue
            if status == 'skip':
                print('  [skip] %s' % msg)
                n_skip += 1
            else:
                print('  [ok] %s' % msg)
                n_ok += 1

    if args.check:
        print('\n%d 个文件已打补丁，%d 个未打。' % (n_ok, n_skip))
        return 0 if n_fail == 0 and n_skip == 0 else 1

    print('\n语法检查：')
    bad = 0
    for d in dirs:
        for name in ('config.py', 'bert_ner_model.py'):
            p = os.path.join(d, name)
            try:
                py_compile.compile(p, doraise=True)
            except py_compile.PyCompileError as exc:
                print('  [FAIL] %s: %s' % (os.path.relpath(p, args.root), exc))
                bad += 1
    if bad == 0:
        print('  全部通过')

    print('\n结果：%d 处修改，%d 处跳过，%d 处失败' % (n_ok, n_skip, n_fail))
    if n_ok:
        print('原文件已备份为 *.bak_concat_norm，撤销用 --revert')
    if n_fail or bad:
        print('\n有失败项，先别跑训练。把上面的 [FAIL] 行贴出来。')
        return 1
    print('\n下一步：bash run_concat_ablation.sh')
    return 0


if __name__ == '__main__':
    sys.exit(main())