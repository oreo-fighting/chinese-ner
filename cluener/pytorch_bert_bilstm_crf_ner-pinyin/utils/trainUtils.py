# coding=utf-8
"""优化器 / 调度器 / 权重存取。

修复：
1. 分组学习率里 CRF 的 no_decay 组错用了 `other_lr`（应为 `crf_lr`）；
   CRF 的 transitions 没有 bias，这组其实是空的，但一旦以后加了 bias 就会悄悄用错学习率。
2. `load_model_and_parallel` 只处理 `_orig_mod.` 前缀（torch.compile），
   没处理 `module.`（DataParallel）；现在都剥掉。
3. `torch.load` 在新版 torch 里默认 `weights_only=True`，老 checkpoint 会报错；
   这里做兼容处理。
"""
import logging
import os

import torch
from transformers import AdamW, get_linear_schedule_with_warmup

logger = logging.getLogger(__name__)


def _split_params(module):
    no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias']
    bert_params, crf_params, other_params = [], [], []
    for name, para in module.named_parameters():
        if not para.requires_grad:
            continue
        head = name.split('.')[0]
        if head in ('bert_module', 'bert'):
            bert_params.append((name, para))
        elif head == 'crf':
            crf_params.append((name, para))
        else:
            other_params.append((name, para))
    return bert_params, crf_params, other_params, no_decay


def build_optimizer_and_scheduler(args, model, t_total):
    module = model.module if hasattr(model, 'module') else model
    bert_params, crf_params, other_params, no_decay = _split_params(module)

    grouped = [
        {'params': [p for n, p in bert_params if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay, 'lr': args.lr},
        {'params': [p for n, p in bert_params if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0, 'lr': args.lr},
        {'params': [p for n, p in crf_params if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay, 'lr': args.crf_lr},
        {'params': [p for n, p in crf_params if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0, 'lr': args.crf_lr},
        {'params': [p for n, p in other_params if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay, 'lr': args.other_lr},
        {'params': [p for n, p in other_params if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0, 'lr': args.other_lr},
    ]
    grouped = [g for g in grouped if g['params']]

    optimizer = AdamW(grouped, lr=args.lr, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup_proportion * t_total),
        num_training_steps=max(t_total, 1))
    return optimizer, scheduler


def safe_torch_load(path, map_location='cpu'):
    try:
        return torch.load(path, map_location=map_location)
    except TypeError:
        return torch.load(path, map_location=map_location, weights_only=False)


def _strip_prefixes(state_dict):
    for prefix in ('module.', '_orig_mod.'):
        if any(key.startswith(prefix) for key in state_dict):
            state_dict = {key[len(prefix):] if key.startswith(prefix) else key: value
                          for key, value in state_dict.items()}
    return state_dict


def save_model(args, model, model_name, global_step=None):
    output_dir = os.path.join(args.output_dir, '{}'.format(model_name))
    os.makedirs(output_dir, exist_ok=True)
    model_to_save = model.module if hasattr(model, 'module') else model
    logger.info('Saving model checkpoint to %s (step=%s)', output_dir, global_step)
    torch.save(model_to_save.state_dict(), os.path.join(output_dir, 'model.pt'))
    return output_dir


def load_model_and_parallel(model, gpu_ids, ckpt_path=None, strict=True):
    gpu_ids = str(gpu_ids).split(',')
    # 原实现只看 gpu_ids 是不是 -1：在没有 CUDA 的机器上用默认值 0 会直接
    # AssertionError("Torch not compiled with CUDA enabled")。这里自动退回 CPU。
    if gpu_ids[0] == '-1':
        device = torch.device('cpu')
    elif not torch.cuda.is_available():
        logger.warning('gpu_ids=%s 但本机没有可用 CUDA，自动使用 CPU', gpu_ids[0])
        device = torch.device('cpu')
        gpu_ids = ['-1']
    else:
        device = torch.device('cuda:' + gpu_ids[0])

    if ckpt_path is not None:
        logger.info('Load ckpt from %s', ckpt_path)
        state_dict = safe_torch_load(ckpt_path, map_location=torch.device('cpu'))
        state_dict = _strip_prefixes(state_dict)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if strict and (missing or unexpected):
            raise RuntimeError('checkpoint 与模型结构不一致：missing=%s unexpected=%s'
                               % (missing[:5], unexpected[:5]))

    model.to(device)
    if len(gpu_ids) > 1 and device.type == 'cuda':
        gpu_ids = [int(x) for x in gpu_ids]
        logger.info('Use multi gpus in: %s', gpu_ids)
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
    else:
        logger.info('Use single gpu in: %s', gpu_ids)
    return model, device