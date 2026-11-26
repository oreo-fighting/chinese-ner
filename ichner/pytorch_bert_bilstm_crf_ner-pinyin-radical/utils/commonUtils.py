# coding=utf-8
"""杂项工具。

修复：
1. `timer` 用了 `functools` 却没 import，一调用就 NameError（顺手补上）。
2. `set_seed` 只设了 4 个种子，没管 cudnn / PYTHONHASHSEED，
   同一份代码两次训练结果不可复现。现在补齐。
3. `set_logger` 重复调用会重复加 handler 的判断是好的，但日志文件目录不存在时
   会抛 FileNotFoundError，现在自动建目录。
4. `set_logger` 判断"有没有控制台 handler"时用的是 `isinstance(h, StreamHandler)`，
   而 `FileHandler` 正是 `StreamHandler` 的子类 —— 加完文件 handler 后这个判断就为真，
   控制台 handler 永远加不上，**终端一行日志都看不到**（看起来像训练卡死）。
   现在改成 `type(h) is logging.StreamHandler` 精确判断。
"""
import functools
import json
import logging
import os
import pickle
import random
import sys
import time

import numpy as np
import torch


def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print('{} 共耗时约 {:.4f} 秒'.format(func.__name__, end - start))
        return result

    return wrapper


def set_seed(seed=123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_logger(log_path):
    log_dir = os.path.dirname(os.path.abspath(log_path))
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    # Linux 服务器上 LANG 经常是 C/POSIX，stdout 会按 ASCII 编码，
    # 一打印中文参数就 UnicodeEncodeError。这里直接改成 utf-8。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8')
        except (AttributeError, ValueError):
            pass

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if not any(isinstance(handler, logging.FileHandler) for handler in logger.handlers):
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(levelname)s - %(filename)s - %(funcName)s - %(lineno)d - %(message)s'))
        logger.addHandler(file_handler)

    # 注意：FileHandler 是 StreamHandler 的子类。这里必须用 type(...) is 精确判断，
    # 否则上面刚加完 FileHandler，isinstance 检查就会认为"已经有控制台输出"，
    # 结果日志全部写进文件、终端一行都看不到（看起来像卡死）。
    if not any(type(handler) is logging.StreamHandler for handler in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(stream_handler)
    return logger


def save_json(data_dir, data, desc):
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, '{}.json'.format(desc)), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(data_dir, desc):
    with open(os.path.join(data_dir, '{}.json'.format(desc)), 'r', encoding='utf-8') as f:
        return json.load(f)


def save_pkl(data_dir, data, desc):
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, '{}.pkl'.format(desc)), 'wb') as f:
        pickle.dump(data, f)


def read_pkl(data_dir, desc):
    with open(os.path.join(data_dir, '{}.pkl'.format(desc)), 'rb') as f:
        return pickle.load(f)


def fine_grade_tokenize(raw_text, tokenizer):
    """char-level tokenize：空格换 [BLANK]，词表里没有的字换 [INV]。"""
    tokens = []
    for char in raw_text:
        if char in [' ', '\t', '\n']:
            tokens.append('[BLANK]')
        elif not len(tokenizer.tokenize(char)):
            tokens.append('[INV]')
        else:
            tokens.append(char)
    return tokens