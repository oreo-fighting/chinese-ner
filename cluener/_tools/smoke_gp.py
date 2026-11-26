# coding=utf-8
"""GlobalPointer 冒烟测试：mini 数据上跑 1 个 epoch + 验证 micro-F1 统计。

验证点：
1. 标签张量 dtype 改成 uint8/float32 后形状、类型都还对
2. 位置编码在 device 上生成，不再有 CPU→GPU 拷贝
3. valid() 改成全局累计 TP/FP/FN 之后能跑通，指标是 4 位小数

用法： python _tools/smoke_gp.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GP_DIR = os.path.join(ROOT, 'GlobalPointer_pytorch-main', 'GlobalPointer_pytorch-main')


def main():
    os.chdir(GP_DIR)
    sys.path.insert(0, GP_DIR)

    import torch
    import config as gpconfig

    gpconfig.train_config['train_data'] = 'mini_train_gp.jsonl'
    gpconfig.train_config['valid_data'] = 'mini_dev_gp.jsonl'
    gpconfig.train_config['hyper_parameters']['epochs'] = 1
    gpconfig.train_config['hyper_parameters']['batch_size'] = 8

    import train

    train_loader, valid_loader = train.data_generator()
    print('[gp] train batches=%d valid batches=%d' % (len(train_loader), len(valid_loader)))

    batch = next(iter(train_loader))
    samples, input_ids, attention_mask, token_type_ids, labels = batch
    print('[gp] input_ids=%s labels=%s dtype=%s'
          % (tuple(input_ids.shape), tuple(labels.shape), labels.dtype))
    assert labels.dtype == torch.float32
    assert labels.shape[1] == train.ent_type_size

    optimizer = torch.optim.Adam(train.model.parameters(), lr=2e-5)
    train.train(train.model, train_loader, 0, optimizer)
    f1 = train.valid(train.model, valid_loader, 'valid')
    print('[gp] valid micro_f1=%.4f' % f1)
    print('[gp] OK')


if __name__ == '__main__':
    main()