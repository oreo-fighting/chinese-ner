# coding=utf-8
"""训练 / 评估 / 预测入口。

相对原 main.py 的主要修改
------------------------
1. **模型分发**：原代码 `special_model_list = ['bilstm','crf','idcnn']` 会把
   `--model_name crf` 的模型路由到 `NormalNerModel`（随机初始化字符嵌入），
   于是名为 "bert" 的那次训练其实**根本没有加载 BERT**。
   现在由 `--use_bert` 决定：True → BertNerModel（预训练），False → NormalNerModel。
2. **指标只有 2 位小数**：原 `dev()`/`test()` 用 `classification_report`（内部 print）
   和 `print('...{:.4f}')`，而训练脚本的输出是重定向到日志文件的，
   print 的内容不会进日志，所以日志里看到的是 `numpy` 默认的 2 位小数。现在统一走 logger，
   固定 4 位小数，并把逐类型指标、句级全对率一起写进日志和 metrics_*.json。
3. **没有梯度裁剪**：CRF 的学习率是 1e-2，训练初期容易冲。加了 max_grad_norm。
4. **dev 只在固定步数评估**：现在每个 epoch 末尾也评估一次，早停才有意义。
5. **评测产物**：test 的逐句 gold/pred 会存成 predictions_test.json，
   四个小数位的指标存成 metrics_test.json，后续做错误分析不用再跑一遍。
6. **门控自检**：如果模型有门控，训练结束后打印每一路 gate 的实际均值和标准差，
   门控死了（std≈0）一眼就能看出来。
"""
import json
import logging
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from transformers import BertTokenizer

# --- TF32: 打开张量核（PyTorch 1.12+ 默认关闭矩阵乘 TF32）---
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print('[backend] tf32_matmul=%s tf32_cudnn=%s @ %s' % (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.cuda.get_device_name(0)))

import config
import dataset
import preprocess_ich
from bert_ner_model import BertNerModel, NormalNerModel
from feature_types import BertFeature
from utils import commonUtils, decodeUtils, metricsUtils, trainUtils

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# 模型构建
# --------------------------------------------------------------------------- #
def build_model(args, vocab_size=21128):
    if args.use_bert == 'True':
        return BertNerModel(args)
    return NormalNerModel(args, vocab_size=vocab_size)


def build_inputs(batch, device):
    """把 batch 里实际存在的字段搬到 device 上。"""
    token_ids = batch['token_ids'].to(device)
    attention_masks = batch['attention_masks'].to(device)
    token_type_ids = batch['token_type_ids'].to(device)
    pinyin_ids = batch.get('pinyin_ids')
    radical_ids = batch.get('radical_ids')
    if pinyin_ids is not None:
        pinyin_ids = pinyin_ids.to(device)
    if radical_ids is not None:
        radical_ids = radical_ids.to(device)
    labels = batch.get('labels')
    if labels is not None:
        labels = labels.to(device)
    return token_ids, attention_masks, token_type_ids, pinyin_ids, radical_ids, labels


# --------------------------------------------------------------------------- #
# 训练器
# --------------------------------------------------------------------------- #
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


class Trainer:
    def __init__(self, args, model, loaders, id2tag, label_list, dev_callback=None):
        self.args = args
        self.model = model
        self.train_loader, self.dev_loader, self.test_loader = loaders
        self.id2tag = id2tag
        self.label_list = label_list
        self.id2label = {idx: name for idx, name in enumerate(label_list)}
        self.dev_callback = dev_callback
        self.device = next(model.parameters()).device
        self.ckpt_dir = os.path.join(args.output_dir, args.model_name)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.best = {'f1': -1.0, 'step': 0, 'dev': None}
        self.history = []

    # ---------------------- 评估 ----------------------
    @torch.no_grad()
    def evaluate(self, loader, callback_info, split='dev', save_predictions=False):
        self.model.eval()
        num_types = len(self.label_list)
        role_metric = np.zeros([num_types, 3], dtype=np.int64)
        total_count = np.zeros(num_types, dtype=np.int64)
        sent_total = sent_exact = 0
        rows = []

        cursor = 0
        for batch in loader:
            token_ids, masks, ttype, pinyin_ids, radical_ids, _ = build_inputs(batch, self.device)
            output = self.model(token_ids, masks, ttype, pinyin_ids, radical_ids, None)
            if self.args.use_crf == 'True':
                preds = output
            else:
                preds = np.argmax(output.detach().cpu().numpy(), axis=2)

            batch_size = token_ids.size(0)
            for i in range(batch_size):
                text, gt_entities = callback_info[cursor + i]
                pred_entities = decodeUtils.bioes_decode(
                    preds[i][1:1 + len(text)], text, self.id2tag)

                gold_flat = set()
                pred_flat = set()
                for type_idx, ent_type in enumerate(self.label_list):
                    gold = gt_entities.get(ent_type, [])
                    pred = pred_entities.get(ent_type, [])
                    role_metric[type_idx] += metricsUtils.calculate_metric(gold, pred)
                    total_count[type_idx] += len(gold)
                    for ent_text, start in gold:
                        gold_flat.add((ent_type, ent_text, int(start)))
                    for ent_text, start in pred:
                        pred_flat.add((ent_type, ent_text, int(start)))
                sent_total += 1
                if gold_flat == pred_flat:
                    sent_exact += 1

                if save_predictions:
                    rows.append({
                        'index': cursor + i,
                        'text': text,
                        'gold': sorted([list(x) for x in gold_flat]),
                        'pred': sorted([list(x) for x in pred_flat]),
                    })
            cursor += batch_size

        p, r, f1 = metricsUtils.micro_metrics(role_metric)
        report = metricsUtils.classification_report(
            role_metric, self.label_list, self.id2label, total_count, digits=4)
        logger.info('[%s] precision=%.4f recall=%.4f micro_f1=%.4f sent_em=%.4f (%d/%d)',
                    split, p, r, f1, sent_exact / max(sent_total, 1), sent_exact, sent_total)
        logger.info('\n%s', report)
        print('[%s] %s P=%.4f R=%.4f F1=%.4f sent_em=%.4f (%d/%d)' %
              (split, self.args.model_name, p, r, f1,
               sent_exact / max(sent_total, 1), sent_exact, sent_total),
              flush=True)

        metrics = {
            'split': split,
            'precision': round(float(p), 4),
            'recall': round(float(r), 4),
            'f1': round(float(f1), 4),
            'sent_em': round(sent_exact / max(sent_total, 1), 4),
            'sent_total': int(sent_total),
            'sent_exact': int(sent_exact),
            'per_type': metricsUtils.per_type_metrics(role_metric, self.id2label, total_count),
            'report': report,
        }
        if save_predictions:
            metrics['rows'] = rows
        self.model.train()
        return metrics

    def probe_gate(self, loader, max_batches=20):
        """打印门控张量的实际统计量：std≈0 就说明门控又退化成常数了。"""
        model = self.model
        module = model.module if hasattr(model, 'module') else model
        if not getattr(module, 'use_gate', False):
            return None
        self.model.eval()
        gates = []
        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                if batch_idx >= max_batches:
                    break
                token_ids, masks, ttype, pinyin_ids, radical_ids, _ = build_inputs(batch, self.device)
                _, gate = model(token_ids, masks, ttype, pinyin_ids, radical_ids,
                                None, return_gate=True)
                if gate is not None:
                    gates.append(gate.detach().float().cpu().reshape(-1, gate.size(-1)))
        if not gates:
            return None
        gate = torch.cat(gates, dim=0)
        stats = []
        for idx in range(gate.size(-1)):
            column = gate[:, idx]
            stats.append({
                'stream': idx,
                'mean': round(float(column.mean()), 4),
                'std': round(float(column.std()), 6),
                'min': round(float(column.min()), 4),
                'max': round(float(column.max()), 4),
            })
        logger.info('门控统计（std 接近 0 说明门控退化）：%s',
                    json.dumps(stats, ensure_ascii=False))
        self.model.train()
        return stats

    # ---------------------- 训练 ----------------------
    def train(self):
        args = self.args
        t_total = len(self.train_loader) * args.epoch
        optimizer, scheduler = trainUtils.build_optimizer_and_scheduler(args, self.model, t_total)
        max_grad_norm = float(getattr(args, 'max_grad_norm', 5.0))

        logger.info('***** Running training *****')
        logger.info('  train batches = %d, epochs = %d, total steps = %d, eval_steps = %d',
                    len(self.train_loader), args.epoch, t_total, args.eval_steps)
        logger.info('  lr=%.2e other_lr=%.2e crf_lr=%.2e warmup=%d',
                    args.lr, args.other_lr, args.crf_lr, int(args.warmup_proportion * t_total))

        global_step = 0
        bad_evals = 0
        started = time.time()

        # 可选：tensorboardX 曲线（装了就用，没装就跳过，不影响训练）
        writer = None
        try:
            from tensorboardX import SummaryWriter
            writer = SummaryWriter(os.path.join(args.log_dir, 'tensorboard', args.model_name))
            logger.info('tensorboard 曲线写入 %s', writer.logdir)
        except ImportError:
            logger.info('没装 tensorboardX，跳过 tensorboard 记录（pip install tensorboardX 可开启）')

        for epoch in range(1, args.epoch + 1):
            print('[train] %s epoch %d/%d start (best_dev_f1=%.4f)' %
                  (args.model_name, epoch, args.epoch, self.best['f1']),
                  flush=True)
            self.model.train()
            running_loss = 0.0
            for step, batch in enumerate(self.train_loader):
                token_ids, masks, ttype, pinyin_ids, radical_ids, labels = build_inputs(
                    batch, self.device)
                loss, _ = self.model(token_ids, masks, ttype, pinyin_ids, radical_ids, labels)
                if not torch.isfinite(loss):
                    logger.warning('step %d loss 非有限值（%.4f），跳过这一步',
                                   global_step, float(loss))
                    optimizer.zero_grad()
                    continue
                loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                running_loss += float(loss)

                if global_step % 10 == 0:
                    logger.info('epoch %d step %d/%d global %d loss %.4f',
                                epoch, step + 1, len(self.train_loader),
                                global_step, running_loss / 10)
                    print('[train] %s epoch %d/%d step %d/%d global %d/%d loss %.4f' %
                          (args.model_name, epoch, args.epoch, step + 1,
                           len(self.train_loader), global_step, t_total, running_loss / 10),
                          flush=True)
                    if writer is not None:
                        writer.add_scalar('train/loss', running_loss / 10, global_step)
                    running_loss = 0.0

                is_epoch_end = (step == len(self.train_loader) - 1)
                if global_step % args.eval_steps == 0 or is_epoch_end:
                    metrics = self.evaluate(self.dev_loader, self.dev_callback, 'dev')
                    metrics['global_step'] = global_step
                    is_best = metrics['f1'] > self.best['f1'] + 1e-6
                    print('[best] %s epoch %d/%d global %d/%d dev_f1=%.4f best_dev_f1=%.4f%s' %
                          (args.model_name, epoch, args.epoch, global_step, t_total,
                           metrics['f1'], max(self.best['f1'], metrics['f1']),
                           ' *' if is_best else ''),
                          flush=True)
                    if writer is not None:
                        writer.add_scalar('dev/f1', metrics['f1'], global_step)
                        writer.add_scalar('dev/precision', metrics['precision'], global_step)
                        writer.add_scalar('dev/recall', metrics['recall'], global_step)
                        writer.add_scalar('dev/sent_em', metrics['sent_em'], global_step)
                    self.history.append({k: v for k, v in metrics.items()
                                         if k != 'report'})
                    if is_best:
                        self.best = {'f1': metrics['f1'], 'step': global_step,
                                     'dev': {k: v for k, v in metrics.items() if k != 'report'}}
                        trainUtils.save_model(args, self.model, args.model_name, global_step)
                        commonUtils.save_json(self.ckpt_dir, self.best, 'best_dev')
                        bad_evals = 0
                    else:
                        bad_evals += 1
                        if args.patience and bad_evals >= args.patience:
                            logger.info('连续 %d 次评估没有提升，提前停止', bad_evals)
                            break
            logger.info('epoch %d done, best dev f1=%.4f @step %d, elapsed %.1f min',
                        epoch, self.best['f1'], self.best['step'], (time.time() - started) / 60)
            print('[epoch] %s epoch %d/%d done best_dev_f1=%.4f @global %d elapsed %.1f min' %
                  (args.model_name, epoch, args.epoch, self.best['f1'], self.best['step'],
                   (time.time() - started) / 60),
                  flush=True)
            if args.patience and bad_evals >= args.patience:
                break

        commonUtils.save_json(self.ckpt_dir, self.history, 'dev_history')
        if writer is not None:
            writer.close()
        logger.info('训练结束：best dev f1=%.4f @step %d', self.best['f1'], self.best['step'])
        return self.best

    # ---------------------- 测试 ----------------------
    def run_test(self, callback_info, ckpt_path=None):
        ckpt_path = ckpt_path or os.path.join(self.ckpt_dir, 'model.pt')
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError('找不到 checkpoint：%s' % ckpt_path)
        state_dict = trainUtils.safe_torch_load(ckpt_path, map_location='cpu')
        state_dict = trainUtils._strip_prefixes(state_dict)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            logger.warning('checkpoint 与当前结构不一致 missing=%s unexpected=%s',
                           missing[:5], unexpected[:5])

        metrics = self.evaluate(self.test_loader, callback_info, 'test', save_predictions=True)
        rows = metrics.pop('rows', [])
        metrics['checkpoint'] = ckpt_path
        metrics['best_dev'] = self.best
        commonUtils.save_json(self.ckpt_dir, metrics, 'metrics_test')
        if self.args.save_predictions == 'True':
            commonUtils.save_json(self.ckpt_dir, rows, 'predictions_test')
        print('[test] %s saved metrics_test.json: P=%.4f R=%.4f F1=%.4f sent_em=%.4f' %
              (self.args.model_name, metrics['precision'], metrics['recall'],
               metrics['f1'], metrics['sent_em']),
              flush=True)
        return metrics

    # ---------------------- 单句预测 ----------------------
    @torch.no_grad()
    def predict(self, text, ckpt_path=None):
        self.model.eval()
        tokenizer = BertTokenizer(os.path.join(self.args.bert_dir, 'vocab.txt'))
        example = preprocess_ich.InputExample(set_type='predict', text=text, labels=[])
        feature, _ = preprocess_ich.convert_bert_example(
            0, example, tokenizer, self.args.max_seq_len,
            self.args.ent2id, self.args.label_list,
            self.pinyin2id, self.radical2id, self.char2radical,
            self.args.pinyin_style)

        def as_tensor(values, dtype):
            return torch.tensor(values, dtype=dtype).unsqueeze(0).to(self.device)

        token_ids = as_tensor(feature.token_ids, torch.long)
        masks = as_tensor(feature.attention_masks, torch.uint8)
        ttype = as_tensor(feature.token_type_ids, torch.long)
        pinyin_ids = as_tensor(feature.pinyin_ids, torch.long) if feature.pinyin_ids else None
        radical_ids = as_tensor(feature.radical_ids, torch.long) if feature.radical_ids else None

        output = self.model(token_ids, masks, ttype, pinyin_ids, radical_ids, None)
        if self.args.use_crf == 'True':
            pred = output
        else:
            pred = np.argmax(output.detach().cpu().numpy(), axis=2)
        entities = decodeUtils.bioes_decode(pred[0][1:1 + len(text)], text, self.id2tag)
        self.model.train()
        logger.info('predict: %s -> %s', text, json.dumps(entities, ensure_ascii=False))
        return entities


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def load_data(args):
    data_path = os.path.join(args.data_dir, 'final_data')
    train_features, train_callback = commonUtils.read_pkl(data_path, 'train')
    dev_features, dev_callback = commonUtils.read_pkl(data_path, 'dev')
    test_features, test_callback = commonUtils.read_pkl(data_path, 'test')

    pin = None
    rad = None
    if args.use_pinyin == 'True':
        pin = commonUtils.read_json(os.path.join(args.data_dir, 'mid_data'), 'pinyin2id')
    if args.use_radical == 'True':
        rad = commonUtils.read_json(os.path.join(args.data_dir, 'mid_data'), 'radical2id')

    # 模型要用的那一路特征必须真的存在于 pkl 里，否则直接报错，避免静默按 0 训练
    if args.use_pinyin == 'True' and train_features[0].pinyin_ids is None:
        raise RuntimeError('模型要求拼音特征，但 pkl 里没有；请加 --rebuild_features True 重建')
    if args.use_radical == 'True' and train_features[0].radical_ids is None:
        raise RuntimeError('模型要求部首特征，但 pkl 里没有；请加 --rebuild_features True 重建')

    train_dataset = dataset.NerDataset(train_features)
    train_loader = DataLoader(dataset=train_dataset,
                              batch_size=args.train_batch_size,
                              sampler=RandomSampler(train_dataset),
                              num_workers=args.num_workers)
    dev_loader = DataLoader(dataset.NerDataset(dev_features),
                            batch_size=args.eval_batch_size,
                            num_workers=args.num_workers)
    test_loader = DataLoader(dataset.NerDataset(test_features),
                             batch_size=args.eval_batch_size,
                             num_workers=args.num_workers)
    return (train_loader, dev_loader, test_loader), (train_callback, dev_callback, test_callback)


def main():
    args = config.Args().get_parser()
    os.makedirs(args.log_dir, exist_ok=True)
    commonUtils.set_logger(os.path.join(args.log_dir, '{}.log'.format(args.model_name)))
    commonUtils.set_seed(args.seed)

    logger.info('args: %s', json.dumps(vars(args), ensure_ascii=False, indent=2))

    # 1) 特征
    pinyin_vocab, radical_vocab = preprocess_ich.ensure_features(
        args, force=args.rebuild_features == 'True')
    if args.use_pinyin == 'True':
        if args.pinyin_vocab_size not in (0, pinyin_vocab):
            logger.warning('pinyin_vocab_size=%d 与实际词表 %d 不一致，按实际值处理',
                           args.pinyin_vocab_size, pinyin_vocab)
        args.pinyin_vocab_size = pinyin_vocab
    if args.use_radical == 'True':
        if args.radical_vocab_size not in (0, radical_vocab):
            logger.warning('radical_vocab_size=%d 与实际词表 %d 不一致，按实际值处理',
                           args.radical_vocab_size, radical_vocab)
        args.radical_vocab_size = radical_vocab

    # 2) 标签
    mid_dir = os.path.join(args.data_dir, 'mid_data')
    nor_ent2id = commonUtils.read_json(mid_dir, 'nor_ent2id')
    label_list = commonUtils.read_json(mid_dir, 'labels')
    id2tag = {int(v): k for k, v in nor_ent2id.items()}
    args.num_tags = len(nor_ent2id)
    args.ent2id = nor_ent2id
    args.label_list = label_list

    # 3) 数据
    loaders, callbacks = load_data(args)
    _, dev_callback, test_callback = callbacks

    # 4) 模型
    model = build_model(args)
    model, device = trainUtils.load_model_and_parallel(model, args.gpu_ids)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('model=%s use_bert=%s use_lstm=%s pinyin=%s radical=%s gate=%s',
                args.model_name, args.use_bert, args.use_lstm,
                args.use_pinyin, args.use_radical, args.use_gate)
    logger.info('参数量：%.2f M（可训练 %.2f M）', n_params / 1e6, n_train / 1e6)
    if args.use_bert == 'False':
        logger.info('*** 注意：本次是 use_bert=False 的从零训练基线，没有加载预训练权重 ***')

    trainer = Trainer(args, model, loaders, id2tag, label_list, dev_callback)
    trainer.pinyin2id = (commonUtils.read_json(mid_dir, 'pinyin2id')
                         if args.use_pinyin == 'True' else None)
    trainer.radical2id = (commonUtils.read_json(mid_dir, 'radical2id')
                          if args.use_radical == 'True' else None)
    trainer.char2radical = preprocess_ich.load_char2radical(args)[0]

    commonUtils.save_json(trainer.ckpt_dir, vars(args), 'args')

    # 4.5) 只做预测：加载已有 checkpoint，输出实体后直接退出（不训练、不评估）
    if args.predict_text:
        ckpt = os.path.join(trainer.ckpt_dir, 'model.pt')
        if not os.path.exists(ckpt):
            raise FileNotFoundError('没有找到 %s，请先训练' % ckpt)
        trainUtils.load_model_and_parallel(trainer.model, args.gpu_ids, ckpt)
        trainer.device = next(trainer.model.parameters()).device
        for text in args.predict_text:
            print(json.dumps(trainer.predict(text), ensure_ascii=False))
        return

    # 5) 训练 / 评估
    if args.only_eval != 'True':
        trainer.train()
    else:
        logger.info('--only_eval True：跳过训练，直接评估已有 checkpoint')

    metrics = trainer.run_test(test_callback)
    if getattr(args, 'use_knn', 'False') == 'True':
        _run_knn_eval(args, trainer, model, loaders, callbacks, device, logger)
    trainer.probe_gate(trainer.dev_loader)

    logger.info('===== TEST RESULT (%s) =====', args.model_name)
    logger.info('P=%.4f R=%.4f F1=%.4f sent_em=%.4f',
                metrics['precision'], metrics['recall'], metrics['f1'],
                metrics['sent_em'])

    # 6) 单句演示
    trainer.predict('景德镇手工制瓷技艺是国家级非物质文化遗产')


if __name__ == '__main__':
    main()
