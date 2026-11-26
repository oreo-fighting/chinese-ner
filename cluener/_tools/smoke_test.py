# coding=utf-8
"""冒烟测试：在真实数据的一个小子集上把「建模型 → 前向/反向 → 评估 → 存档 → 预测」跑一遍。

用法：  python _tools/smoke_test.py <模型目录名>
例如：  python _tools/smoke_test.py pytorch_bert_bilstm_crf_ner-pinyin-radical

它不训练到收敛，只验证代码能跑通、维度对得上、门控有梯度、指标文件能落盘。
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    sys.argv_orig = list(sys.argv)
    model_dir = sys.argv[1]
    workdir = os.path.join(ROOT, model_dir)
    os.chdir(workdir)
    sys.path.insert(0, workdir)

    import torch
    from torch.utils.data import DataLoader, RandomSampler

    import config
    import dataset
    import main as train_main
    import preprocess_ich
    from utils import commonUtils, trainUtils

    sys.argv = ['main.py', '--epoch', '1', '--train_batch_size', '4',
                '--eval_batch_size', '8', '--eval_steps', '2', '--num_workers', '0']
    if len(sys.argv_orig) > 2:
        sys.argv += ['--variant_file', sys.argv_orig[2]]
    args = config.Args().get_parser()
    os.makedirs(args.log_dir, exist_ok=True)
    commonUtils.set_logger(os.path.join(args.log_dir, 'smoke.log'))
    commonUtils.set_seed(args.seed)

    print('[smoke] variant=%s use_bert=%s use_lstm=%s pinyin=%s radical=%s gate=%s'
          % (args.model_name, args.use_bert, args.use_lstm,
             args.use_pinyin, args.use_radical, args.use_gate))

    pinyin_vocab, radical_vocab = preprocess_ich.ensure_features(args)
    args.pinyin_vocab_size = pinyin_vocab
    args.radical_vocab_size = radical_vocab

    mid_dir = os.path.join(args.data_dir, 'mid_data')
    nor_ent2id = commonUtils.read_json(mid_dir, 'nor_ent2id')
    label_list = commonUtils.read_json(mid_dir, 'labels')
    args.num_tags = len(nor_ent2id)
    args.ent2id = nor_ent2id
    args.label_list = label_list
    id2tag = {int(v): k for k, v in nor_ent2id.items()}

    data_path = os.path.join(args.data_dir, 'final_data')
    train_features, train_cb = commonUtils.read_pkl(data_path, 'train')
    dev_features, dev_cb = commonUtils.read_pkl(data_path, 'dev')
    test_features, test_cb = commonUtils.read_pkl(data_path, 'test')
    train_features, train_cb = train_features[:12], train_cb[:12]
    dev_features, dev_cb = dev_features[:16], dev_cb[:16]
    test_features, test_cb = test_features[:16], test_cb[:16]

    loaders = (
        DataLoader(dataset.NerDataset(train_features), batch_size=args.train_batch_size,
                   sampler=RandomSampler(dataset.NerDataset(train_features)), num_workers=0),
        DataLoader(dataset.NerDataset(dev_features), batch_size=args.eval_batch_size,
                   num_workers=0),
        DataLoader(dataset.NerDataset(test_features), batch_size=args.eval_batch_size,
                   num_workers=0),
    )

    model = train_main.build_model(args)
    model, device = trainUtils.load_model_and_parallel(model, '-1')
    n_params = sum(p.numel() for p in model.parameters())
    print('[smoke] params=%.2fM device=%s' % (n_params / 1e6, device))

    trainer = train_main.Trainer(args, model, loaders, id2tag, label_list, dev_cb)
    trainer.pinyin2id = commonUtils.read_json(mid_dir, 'pinyin2id') if args.use_pinyin == 'True' else None
    trainer.radical2id = commonUtils.read_json(mid_dir, 'radical2id') if args.use_radical == 'True' else None
    trainer.char2radical = preprocess_ich.load_char2radical(args)[0]

    trainer.train()
    stats = trainer.probe_gate(loaders[1])
    if stats:
        for row in stats:
            assert row['std'] > 0, '门控退化成常数了：%s' % row
    metrics = trainer.run_test(test_cb)
    print('[smoke] test F1=%.4f  files=%s'
          % (metrics['f1'], sorted(os.listdir(trainer.ckpt_dir))))
    entities = trainer.predict('景德镇手工制瓷技艺是国家级非物质文化遗产')
    print('[smoke] predict ->', json.dumps(entities, ensure_ascii=False))
    print('[smoke] OK  %s' % model_dir)


if __name__ == '__main__':
    main()