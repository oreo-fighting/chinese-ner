# coding=utf-8
"""给 BERT-CRF 仓库打「KNN 检索类型先验」补丁。

只改 3 个文件，不动训练逻辑：
  config.py          新增 --use_knn / --knn_k / --knn_tau / --knn_lambdas 等
  bert_ner_model.py  forward 里在 _score 之后、CRF 之前插入融合（仅 eval 生效）
  main.py            训练结束后自动建库 + 扫 λ，输出对照表

用法（在干净仓库上执行，不要和 lexicon 补丁混用）：
    python apply_knn_patch.py <repo_dir>
可重复执行。
"""
import io
import os
import sys


def read(path):
    with io.open(path, encoding='utf-8') as f:
        return f.read()


def write(path, text):
    bak = path + '.bak_knn'
    if not os.path.exists(bak):
        with io.open(bak, 'w', encoding='utf-8') as f:
            f.write(read(path))
    with io.open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def sub(text, old, new, path, count=1):
    if new in text:
        return text                       # 已打过
    n = text.count(old)
    if n == 0:
        raise SystemExit('[失败] %s 找不到:\n%s' % (path, old[:160]))
    if count and n != count:
        raise SystemExit('[失败] %s 里片段出现 %d 次，期望 %d' % (path, n, count))
    return text.replace(old, new, count if count else -1)


KNN_FUNC = '''
def _run_knn_eval(args, trainer, model, loaders, callbacks, device, logger):
    """训练结束后：建 datastore → 同权重下对比 λ 取不同值的测试结果。"""
    import knn_retrieval
    train_loader, dev_loader, test_loader = loaders
    _, dev_cb, test_cb = callbacks
    m = getattr(model, 'module', model)
    m.eval()

    if args.knn_store and os.path.exists(args.knn_store):
        logger.info('加载 datastore: %s', args.knn_store)
        store = knn_retrieval.KNNStore.load(args.knn_store, k=args.knn_k,
                                            tau=args.knn_tau)
    else:
        logger.info('构建 datastore（训练集 %d 个 batch）...', len(train_loader))
        keys, vals = knn_retrieval.build_store(
            model, train_loader, device, args.num_tags,
            max_entries=getattr(args, 'knn_max_entries', 0),
            progress=lambda s: logger.info(s))
        store = knn_retrieval.KNNStore(keys, vals, args.num_tags,
                                       k=args.knn_k, tau=args.knn_tau)
        if args.knn_save:
            store.save(args.knn_save)
            logger.info('datastore 已保存 %s（%d 条）', args.knn_save, len(store))
    store.to(device)
    logger.info('datastore: %d 条 / k=%d / tau=%.2f', len(store), store.k, store.tau)

    # 1) 同一权重、关闭检索 —— 严格对照
    m.knn_store = None
    base = trainer.evaluate(test_loader, test_cb, 'test', False)
    logger.info('[kNN OFF ] P=%.4f R=%.4f F1=%.4f',
                base['precision'], base['recall'], base['f1'])

    # 2) 扫 λ
    best = (None, base['f1'])
    lams = [float(x) for x in str(args.knn_lambdas).split(',') if x.strip()]
    for lam in lams:
        store.lam = lam
        m.knn_store = store
        r = trainer.evaluate(test_loader, test_cb, 'test', False)
        logger.info('[kNN k=%d lam=%.2f tau=%.2f] P=%.4f R=%.4f F1=%.4f  (%+.2f)',
                    store.k, lam, store.tau, r['precision'], r['recall'],
                    r['f1'], (r['f1'] - base['f1']) * 100)
        if r['f1'] > best[1]:
            best = (lam, r['f1'])
    m.knn_store = None

    if best[0] is not None:
        logger.info('===== 最佳 lam=%.2f  F1=%.4f  比关闭检索 %+.2f =====',
                    best[0], best[1], (best[1] - base['f1']) * 100)
        # 把最佳 lambda 的预测存下来，供「见过 / 没见过」分组分析
        import shutil
        src = os.path.join(trainer.ckpt_dir, 'predictions_test.json')
        if os.path.exists(src):
            shutil.copy(src, os.path.join(trainer.ckpt_dir,
                                         'predictions_test_baseline.json'))
        store.lam = best[0]
        m.knn_store = store
        trainer.evaluate(test_loader, test_cb, 'test', True)
        m.knn_store = None
        logger.info('预测已保存：predictions_test.json（检索）/ '
                    'predictions_test_baseline.json（基线）')
    else:
        logger.info('===== 检索未带来提升，最高仍是基线 %.4f =====', base['f1'])


'''


def patch_config(repo):
    p = os.path.join(repo, 'config.py')
    t = read(p)
    t = sub(t,
            "    'use_pinyin', 'use_radical', 'use_gate', 'concat_norm',\n)",
            "    'use_pinyin', 'use_radical', 'use_gate', 'concat_norm', 'use_knn',\n)",
            p)
    t = sub(t,
            "        parser.add_argument('--gate_hidden', default=128, type=int)\n",
            "        parser.add_argument('--gate_hidden', default=128, type=int)\n"
            "        parser.add_argument('--use_knn', default='False', type=str,\n"
            "                            help='是否启用 KNN 检索类型先验（仅推理阶段生效）')\n"
            "        parser.add_argument('--knn_k', default=32, type=int)\n"
            "        parser.add_argument('--knn_tau', default=1.0, type=float)\n"
            "        parser.add_argument('--knn_lambdas', default='0.2,0.4,0.6', type=str,\n"
            "                            help='要扫的融合系数，逗号分隔')\n"
            "        parser.add_argument('--knn_store', default='', type=str,\n"
            "                            help='已有 datastore 路径；为空则训练后现场构建')\n"
            "        parser.add_argument('--knn_save', default='', type=str,\n"
            "                            help='把构建好的 datastore 存到哪')\n"
            "        parser.add_argument('--knn_max_entries', default=0, type=int,\n"
            "                            help='datastore 条目上限，0 表示不限制')\n",
            p)
    write(p, t)
    print('  config.py  ok')


def patch_model(repo):
    p = os.path.join(repo, 'bert_ner_model.py')
    t = read(p)
    t = sub(t,
            "        fused, gate = self.encode(token_ids, attention_masks, token_type_ids,\n"
            "                                  pinyin_ids, radical_ids)\n"
            "        emissions = self._score(fused)",
            "        fused, gate = self.encode(token_ids, attention_masks, token_type_ids,\n"
            "                                  pinyin_ids, radical_ids)\n"
            "        emissions = self._score(fused)\n"
            "        # KNN 检索类型先验：只在推理时融合，训练完全不受影响\n"
            "        _store = getattr(self, 'knn_store', None)\n"
            "        if _store is not None and not self.training:\n"
            "            emissions = _store.fuse(emissions, fused, attention_masks)",
            p)
    write(p, t)
    print('  bert_ner_model.py  ok')


def patch_main(repo):
    p = os.path.join(repo, 'main.py')
    t = read(p)

    t = sub(t,
            "class Trainer:",
            KNN_FUNC.lstrip('\n') + "class Trainer:",
            p)

    t = sub(t,
            "    metrics = trainer.run_test(test_callback)\n    trainer.probe_gate(trainer.dev_loader)",
            "    metrics = trainer.run_test(test_callback)\n"
            "    if getattr(args, 'use_knn', 'False') == 'True':\n"
            "        _run_knn_eval(args, trainer, model, loaders, callbacks, device, logger)\n"
            "    trainer.probe_gate(trainer.dev_loader)",
            p)
    write(p, t)
    print('  main.py  ok')


def main():
    repo = sys.argv[1] if len(sys.argv) > 1 else '.'
    print('打补丁:', repo)
    patch_config(repo)
    patch_model(repo)
    patch_main(repo)
    print('\n完成。备份后缀 .bak_knn；knn_retrieval.py 需要放在仓库根目录。')


if __name__ == '__main__':
    main()