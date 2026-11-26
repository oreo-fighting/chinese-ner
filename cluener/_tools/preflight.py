# coding=utf-8
"""上传到服务器后、正式训练前，先跑这个。

2 分钟内检查：环境版本、CUDA 是否真的能用、模型文件在不在、特征是否完整、
能不能真的做一次前向+反向。任何一项不过，都别开始几小时的训练。

用法：
    python _tools/preflight.py                  # 检查全部模型目录
    python _tools/preflight.py pytorch_bert_bilstm_crf_ner-pinyin-radical
    python _tools/preflight.py --data_dir ../data/cluener --data_name cluener   # 换数据集
"""
import importlib
import json
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 允许 --data_dir / --data_name 透传给 config，其余参数当作要检查的目录名
DATA_ARGS = []

MODELS = [
    'pytorch_bert_bilstm_crf_ner-bert',
    'pytorch_bert_bilstm_crf_ner-main',
    'pytorch_bert_bilstm_crf_ner-pinyin',
    'pytorch_bert_bilstm_crf_ner-radical',
    'pytorch_bert_bilstm_crf_ner-pinyin-radical',
]

OK, FAIL, WARN = '[OK]  ', '[FAIL]', '[WARN]'


def check_deps():
    print('\n=== 1. 依赖 ===')
    problems = 0
    for name in ('torch', 'transformers', 'torchcrf', 'pypinyin', 'numpy', 'tqdm'):
        try:
            mod = importlib.import_module(name)
            print('%s %-14s %s' % (OK, name, getattr(mod, '__version__', '?')))
        except ImportError:
            print('%s %-14s 未安装' % (FAIL, name))
            problems += 1
    if problems:
        print('\n缺少依赖，先执行： pip install -r requirements.txt')
    return problems == 0


def check_cuda():
    print('\n=== 2. 计算设备 ===')
    import torch
    if not torch.cuda.is_available():
        print('%s 没有检测到可用 CUDA，训练会跑在 CPU 上（BERT 训练会非常慢）' % WARN)
        print('       如果是无 GPU 的机器可以忽略；有 GPU 请检查驱动和 torch 版本是否匹配')
        return 'cpu'
    index = 0
    prop = torch.cuda.get_device_properties(index)
    vram = prop.total_memory / 1024 ** 3
    print('%s CUDA 可用，共 %d 张卡' % (OK, torch.cuda.device_count()))
    print('       0 号卡：%s，显存 %.1f GB' % (prop.name, vram))
    if vram < 12:
        print('%s 显存不足 12GB，建议 --train_batch_size 8 或更小' % WARN)
    return 'cuda'


def check_model_hub():
    print('\n=== 3. 预训练模型 ===')
    hub = os.path.join(ROOT, 'model_hub', 'chinese-bert-wwm-ext')
    need = ['config.json', 'vocab.txt', 'pytorch_model.bin']
    if not os.path.isdir(hub):
        print('%s 找不到 %s' % (FAIL, hub))
        return False
    missing = [f for f in need if not os.path.exists(os.path.join(hub, f))]
    if missing:
        # 新型号可能只带 model.safetensors
        if 'pytorch_model.bin' in missing and os.path.exists(os.path.join(hub, 'model.safetensors')):
            missing.remove('pytorch_model.bin')
    if missing:
        print('%s 缺少文件：%s' % (FAIL, missing))
        return False
    size = sum(os.path.getsize(os.path.join(hub, f)) for f in os.listdir(hub)
               if os.path.isfile(os.path.join(hub, f)))
    print('%s %s（%.0f MB）' % (OK, hub, size / 1024 ** 2))
    return True


def check_tokenizer(model_dir):
    print('\n=== 4. 分词器与特征 ===')
    import torch
    from transformers import BertTokenizer

    sys.path.insert(0, os.path.join(ROOT, model_dir))
    bert_dir = os.path.join(ROOT, 'model_hub', 'chinese-bert-wwm-ext')
    try:
        tokenizer = BertTokenizer(os.path.join(bert_dir, 'vocab.txt'))
        text = '景德镇手工制瓷技艺'
        ids = tokenizer.convert_tokens_to_ids(list(text))
        back = tokenizer.convert_ids_to_tokens(ids)
        assert back == list(text), (back, text)
        print('%s 逐字编码正常：%s -> %s' % (OK, text, ids[:4]))
    except Exception as exc:
        print('%s 分词器异常：%s' % (FAIL, exc))
        traceback.print_exc()
        return False, None

    # 数据目录优先用 --data_dir 指定的（相对 ROOT 或模型目录），否则退回 ./data/ich_ner
    data_dir = None
    if '--data_dir' in DATA_ARGS:
        cand = DATA_ARGS[DATA_ARGS.index('--data_dir') + 1]
        for base in (os.path.join(ROOT, model_dir), ROOT):
            p = os.path.normpath(os.path.join(base, cand))
            if os.path.isdir(os.path.join(p, 'mid_data')):
                data_dir = p
                break
    if data_dir is None:
        data_dir = os.path.join(ROOT, model_dir, 'data', 'ich_ner')
    final_dir = os.path.join(data_dir, 'final_data')
    meta_path = os.path.join(final_dir, 'feature_meta.json')
    if not os.path.exists(meta_path):
        print('%s 特征还没生成：%s' % (WARN, meta_path))
        print('       首次运行 main.py 会自动生成（约 1-2 分钟）')
        return True, None
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    stats = meta.get('stats', {})
    print('%s 特征版本 %s，train/dev/test = %s/%s/%s，拼音覆盖率 %.2f%%，部首覆盖率 %.2f%%'
          % (OK, meta.get('version'), meta.get('train_size'), meta.get('dev_size'),
             meta.get('test_size'),
             100 * (1 - stats.get('pinyin_unk_rate', 0)),
             100 * (1 - stats.get('radical_unk_rate', 0))))
    return True, meta


def check_one_model(model_dir, device_kind):
    """在真实数据上搭模型、跑一次前向 + 反向，确认显存和梯度都正常。"""
    print('\n=== 5. 模型前向/反向（%s）===' % model_dir)
    import torch
    from torch.utils.data import DataLoader

    workdir = os.path.join(ROOT, model_dir)
    os.chdir(workdir)
    sys.path.insert(0, workdir)
    for name in list(sys.modules):
        if name in ('config', 'main', 'dataset', 'feature_types', 'preprocess_ich',
                    'bert_ner_model', 'bert_base_model'):
            del sys.modules[name]

    try:
        import config
        import dataset
        import main as runner
        import preprocess_ich
        from utils import commonUtils

        args = config.Args().get_parser(DATA_ARGS)
        pinyin_vocab, radical_vocab = preprocess_ich.ensure_features(args)
        if args.use_pinyin == 'True':
            args.pinyin_vocab_size = pinyin_vocab
        if args.use_radical == 'True':
            args.radical_vocab_size = radical_vocab

        mid_dir = os.path.join(args.data_dir, 'mid_data')
        nor_ent2id = commonUtils.read_json(mid_dir, 'nor_ent2id')
        args.num_tags = len(nor_ent2id)
        args.ent2id = nor_ent2id

        features, _ = commonUtils.read_pkl(os.path.join(args.data_dir, 'final_data'), 'train')
        loader = DataLoader(dataset.NerDataset(features[:64]),
                            batch_size=min(args.train_batch_size, 16))
        model = runner.build_model(args)
        device = torch.device('cuda:0' if device_kind == 'cuda' else 'cpu')
        model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print('%s 参数量 %.2f M，跑一个 batch 的前向+反向' % (OK, n_params / 1e6))

        batch = next(iter(loader))
        token_ids, masks, ttype, pinyin_ids, radical_ids, labels = runner.build_inputs(batch, device)
        output = model(token_ids, masks, ttype, pinyin_ids, radical_ids, labels)
        loss = output[0] if isinstance(output, tuple) else output
        loss.backward()
        grad_norm = sum(p.grad.norm().item() ** 2 for p in model.parameters()
                        if p.grad is not None) ** 0.5
        print('%s loss=%.4f 梯度范数=%.3f' % (OK, float(loss), grad_norm))
        if grad_norm == 0:
            print('%s 梯度全为 0，模型不可能学到东西' % FAIL)
            return False
        if device_kind == 'cuda':
            print('       本 batch 峰值显存 %.2f GB' % (torch.cuda.max_memory_allocated() / 1024 ** 3))
        return True
    except Exception as exc:
        print('%s 前向/反向失败：%s' % (FAIL, exc))
        traceback.print_exc()
        return False


def estimate(meta, model_dir):
    if not meta:
        return
    batch = 16
    steps = int(meta['train_size'] / batch) + 1
    print('       每个 epoch 约 %d 步，20 个 epoch 约 %d 步（这也是你判断耗时的依据）'
          % (steps, steps * 20))


def main():
    global DATA_ARGS
    raw = sys.argv[1:]
    skipped = set()
    for flag in ('--data_dir', '--data_name'):
        if flag in raw:
            i = raw.index(flag)
            if i + 1 >= len(raw):
                print('%s 缺少取值' % flag)
                sys.exit(2)
            DATA_ARGS += [flag, raw[i + 1]]
            skipped.update({i, i + 1})
    targets = [a for i, a in enumerate(raw) if i not in skipped] or MODELS
    print('工作目录：%s' % ROOT)
    print('Python：%s' % sys.version.split()[0])

    ok = check_deps()
    device_kind = check_cuda()
    hub_ok = check_model_hub()
    if not ok or not hub_ok:
        print('\n环境有问题，先解决上面的 [FAIL] 再训练。')
        sys.exit(1)

    all_ok = True
    for model_dir in targets:
        if not os.path.isdir(os.path.join(ROOT, model_dir)):
            print('%s 目录不存在：%s' % (FAIL, model_dir))
            all_ok = False
            continue
        tok_ok, meta = check_tokenizer(model_dir)
        if not tok_ok:
            all_ok = False
            continue
        all_ok = check_one_model(model_dir, device_kind) and all_ok
        estimate(meta, model_dir)

    print('\n' + '=' * 60)
    if all_ok:
        print('全部通过，可以开始训练：')
        print('  python run_all.py --seeds 123')
    else:
        print('有检查未通过，先按上面的 [FAIL] 修，别急着开训练。')
        sys.exit(1)


if __name__ == '__main__':
    main()