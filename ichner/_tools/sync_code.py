# coding=utf-8
"""把参考目录里的代码同步到另外四个模型目录。

五个目录的代码必须完全一致，只有 variant.json（以及 variant_fromscratch.json）不同。
改代码只在 pytorch_bert_bilstm_crf_ner-pinyin-radical 里改，然后跑这个脚本。

用法： python _tools/sync_code.py [--check]
"""
import filecmp
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = 'pytorch_bert_bilstm_crf_ner-pinyin-radical'

CODE_FILES = [
    'config.py',
    'bert_base_model.py',
    'bert_ner_model.py',
    'dataset.py',
    'feature_types.py',
    'preprocess_ich.py',
    'main.py',
    'predict.py',
    'utils/__init__.py',
    'utils/commonUtils.py',
    'utils/metricsUtils.py',
    'utils/trainUtils.py',
    'utils/decodeUtils.py',
    'utils/cutSentences.py',
]

TARGETS = [
    'pytorch_bert_bilstm_crf_ner-bert',
    'pytorch_bert_bilstm_crf_ner-main',
    'pytorch_bert_bilstm_crf_ner-pinyin',
    'pytorch_bert_bilstm_crf_ner-radical',
]

SHARED_DATA = ['char2radical.json']


def main():
    check_only = '--check' in sys.argv
    ref = os.path.join(ROOT, REFERENCE)
    problems = []

    for target in TARGETS:
        dst_dir = os.path.join(ROOT, target)
        for rel in CODE_FILES:
            src = os.path.join(ref, rel)
            dst = os.path.join(dst_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if check_only:
                if not os.path.exists(dst) or not filecmp.cmp(src, dst, shallow=False):
                    problems.append('%s/%s 不一致' % (target, rel))
                continue
            shutil.copy2(src, dst)
        for rel in SHARED_DATA:
            src = os.path.join(ref, rel)
            dst = os.path.join(dst_dir, rel)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)

    if check_only:
        if problems:
            print('代码不一致：')
            for item in problems:
                print('  -', item)
            sys.exit(1)
        print('五个目录的代码完全一致。')
        return
    print('已同步 %d 个目录 × %d 个文件。' % (len(TARGETS), len(CODE_FILES)))


if __name__ == '__main__':
    main()