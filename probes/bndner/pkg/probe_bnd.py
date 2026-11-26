# coding=utf-8
"""诊断：边界长度头本身预测得准不准？

回答一个关键问题 ——
    F1 掉了 0.51，是因为「编码器表示里没有边界信息」，
    还是因为「表示里有、但改写规则把对的改错了」？

  * 精确准确率接近常数基线  ->  表示里确实没有 -> 支持「信息性上限」
  * 精确准确率很高（>=90%） ->  信息在，是应用规则的问题 -> 还有救

用法（仓库根目录，已经打好 bnd 补丁、并且训练出了 checkpoint）：
    python probe_bnd.py checkpoints/bnd_seed_123/bert_crf/model.pt
    python probe_bnd.py checkpoints/bnd_seed_123/bert_crf/model.pt --split test

不训练、不写任何文件，只打印统计。
"""
import sys

import numpy as np
import torch
from collections import Counter


def parse_cli(argv):
    ckpt, split, i = None, 'dev', 0
    while i < len(argv):
        a = argv[i]
        if a == '--split' and i + 1 < len(argv):
            split = argv[i + 1]
            i += 2
            continue
        if not a.startswith('--') and ckpt is None:
            ckpt = a
        i += 1
    return ckpt, split


CKPT, SPLIT = parse_cli(sys.argv[1:])

# config.Args().get_parser() 会读 sys.argv，先屏蔽我们自己的参数
_argv = sys.argv
sys.argv = ['probe_bnd.py']

import config                                    # noqa: E402
import dataset                                   # noqa: E402
from bert_ner_model import BertNerModel          # noqa: E402
from utils import commonUtils, trainUtils        # noqa: E402
from main import build_inputs, load_data         # noqa: E402
from torch.utils.data import DataLoader          # noqa: E402

sys.argv = _argv

BND_MAX_LEN = 16


def gold_lengths(label_ids, tag_name, max_len):
    """按 _bnd_loss 的同一套规则，从标签 id 序列里取出 (起点, 长度)。"""
    out = []
    n = len(label_ids)
    i = 0
    while i < n:
        t = tag_name[label_ids[i]] if 0 <= label_ids[i] < len(tag_name) else 'O'
        if t == 'O' or '-' not in t:
            i += 1
            continue
        pre = t.split('-', 1)[0]
        if pre in ('S', 'B'):
            j = i
            if pre == 'B':
                while j + 1 < n:
                    nt = tag_name[label_ids[j + 1]]
                    if nt.startswith('I-') or nt.startswith('E-'):
                        j += 1
                    else:
                        break
            out.append((i, min(j - i + 1, max_len)))
            i = j + 1
            continue
        i += 1
    return out


def span_len_from_tags(tags, start):
    """解码结果里，从 start 开始的那个实体有多长；没有实体返回 None。"""
    if start >= len(tags):
        return None
    t = tags[start]
    if t == 0:                      # O
        return None
    name = TAG_NAME[t]
    if '-' not in name:
        return None
    pre = name.split('-', 1)[0]
    if pre == 'S':
        return 1
    if pre != 'B':
        return None
    j = start
    while j + 1 < len(tags):
        nt = TAG_NAME[tags[j + 1]]
        if nt.startswith('I-') or nt.startswith('E-'):
            j += 1
        else:
            break
    return j - start + 1


def main():
    if not CKPT:
        raise SystemExit('用法: python probe_bnd.py <checkpoint 路径> [--split dev|test]')

    _av = sys.argv
    sys.argv = ['probe_bnd.py']
    args = config.Args().get_parser()
    sys.argv = _av
    args.use_bnd = 'True'
    args.bnd_apply = 'False'        # 关掉推理修正，只取头本身的预测
    args.bnd_max_len = BND_MAX_LEN
    args.bnd_weight = 0.5
    args.output_dir = './checkpoints/_probe'
    args.model_name = 'bert_crf'

    import os
    mid_dir = os.path.join(args.data_dir, 'mid_data')
    nor_ent2id = commonUtils.read_json(mid_dir, 'nor_ent2id')
    label_list = commonUtils.read_json(mid_dir, 'labels')
    id2tag = {int(v): k for k, v in nor_ent2id.items()}
    args.num_tags = len(nor_ent2id)
    args.ent2id = nor_ent2id
    args.label_list = label_list

    global TAG_NAME
    TAG_NAME = [id2tag.get(i, 'O') for i in range(max(id2tag) + 1)]

    loaders, callbacks = load_data(args)
    train_loader, dev_loader, test_loader = loaders
    loader = dev_loader if SPLIT == 'dev' else test_loader
    callback_info = callbacks[1] if SPLIT == 'dev' else callbacks[2]

    model = BertNerModel(args)
    model, device = trainUtils.load_model_and_parallel(model, args.gpu_ids)
    state_dict = trainUtils.safe_torch_load(CKPT, map_location='cpu')
    state_dict = trainUtils._strip_prefixes(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print('!! checkpoint 与模型结构不完全一致 missing=%s unexpected=%s'
              % (missing[:5], unexpected[:5]))
    if not any(k.startswith('bnd_head') for k in state_dict):
        raise SystemExit('checkpoint 里没有 bnd_head 权重，确认是用 --use_bnd True 训练的。')
    model.eval()
    model.to(device)

    if getattr(model, 'bnd_head', None) is None:
        raise SystemExit('这个 checkpoint 对应的模型没有 bnd_head，确认 --use_bnd True 训练过。')

    captured = {}

    def hook(_m, _inp, out):
        captured['logits'] = out.detach()

    model.bnd_head.register_forward_hook(hook)

    # 训练集里出现过的实体串，用来区分「见过 / 没见过」
    seen = set()
    try:
        data_path = os.path.join(args.data_dir, 'final_data')
        tr_feats, tr_cb = commonUtils.read_pkl(data_path, 'train')
        for text, ents in tr_cb:
            for _, lst in ents.items():
                for ent_text, _s in lst:
                    seen.add(ent_text)
        print('训练集实体串：%d 个' % len(seen))
    except Exception as e:                       # pragma: no cover
        print('（读训练集失败，跳过 seen/unseen 拆分：%s）' % e)

    head_hit = head_pm1 = head_pm2 = 0
    dec_hit = dec_total = 0
    errs = []
    pred_len_hist = Counter()
    gold_len_hist = Counter()
    per_seen = {'seen': [0, 0], 'unseen': [0, 0]}     # [head_hit, n]
    dec_seen = {'seen': [0, 0], 'unseen': [0, 0]}
    # 头与解码器不一致时的胜负
    dis = {'n': 0, 'head': 0, 'dec': 0, 'tie': 0, 'head_closer': 0}
    total = 0
    cursor = 0

    import inspect
    has_lex = 'lex_ids' in inspect.signature(model.forward).parameters

    with torch.no_grad():
        for batch in loader:
            inputs = build_inputs(batch, device)
            # 干净版 main.py 返回 6 个（到 labels 为止），打过 KNN 补丁的返回 7 个
            token_ids, masks, ttype, pinyin_ids, radical_ids = inputs[:5]
            lex_ids = inputs[5] if len(inputs) == 7 else None
            gold_labels = batch['labels']

            if has_lex:
                decoded = model(token_ids, masks, ttype, pinyin_ids,
                                radical_ids, None, lex_ids=lex_ids)
            else:
                decoded = model(token_ids, masks, ttype, pinyin_ids,
                                radical_ids, None)
            logits = captured.get('logits')
            if logits is None:
                raise SystemExit('bnd_head 没有被调用，检查补丁是否生效。')
            pred_len = logits.argmax(dim=-1).cpu().numpy()

            B = token_ids.size(0)
            for b in range(B):
                text = callback_info[cursor + b][0] if cursor + b < len(callback_info) else None
                lab = gold_labels[b].tolist()
                for (pos, true_len) in gold_lengths(lab, TAG_NAME, BND_MAX_LEN):
                    total += 1
                    pl = int(pred_len[b, pos]) if pos < pred_len.shape[1] else 0
                    pred_len_hist[pl] += 1
                    gold_len_hist[true_len] += 1
                    d = abs(pl - true_len)
                    errs.append(d)
                    if d == 0:
                        head_hit += 1
                    if d <= 1:
                        head_pm1 += 1
                    if d <= 2:
                        head_pm2 += 1

                    dl = span_len_from_tags(decoded[b], pos)
                    if dl is not None:
                        dec_total += 1
                        if dl == true_len:
                            dec_hit += 1

                    # 头和解码器判断不同时，谁更准？—— 决定「调规则还有没有救」
                    if dl is not None and dl != pl:
                        dis['n'] += 1
                        he = (d == 0)
                        de = (dl == true_len)
                        if he and not de:
                            dis['head'] += 1
                        elif de and not he:
                            dis['dec'] += 1
                        elif he and de:
                            dis['tie'] += 1
                        if abs(dl - true_len) > d:
                            dis['head_closer'] += 1

                    if text is not None and pos >= 1:
                        ent = text[pos - 1: pos - 1 + true_len]
                        key = 'seen' if ent in seen else 'unseen'
                        per_seen[key][1] += 1
                        if d == 0:
                            per_seen[key][0] += 1
                        if dl is not None:
                            dec_seen[key][1] += 1
                            if dl == true_len:
                                dec_seen[key][0] += 1
            cursor += B

    if total == 0:
        raise SystemExit('没有统计到任何实体，检查 data_dir / split。')

    # 常数基线：总猜训练/开发集里最常见的长度
    const_len = gold_len_hist.most_common(1)[0][0]
    const_hit = gold_len_hist[const_len]

    print('\n' + '=' * 64)
    print('边界长度头诊断  split=%s  实体数=%d' % (SPLIT, total))
    print('=' * 64)
    print('头 · 长度完全预测正确      %5d / %d = %6.2f%%' % (head_hit, total, 100.0 * head_hit / total))
    print('头 · 误差 <= 1 字          %5d / %d = %6.2f%%' % (head_pm1, total, 100.0 * head_pm1 / total))
    print('头 · 误差 <= 2 字          %5d / %d = %6.2f%%' % (head_pm2, total, 100.0 * head_pm2 / total))
    print('头 · 平均绝对误差          %.2f 字' % (float(np.mean(errs))))
    print('常数基线（总猜 %d 字）       %5d / %d = %6.2f%%' % (const_len, const_hit, total, 100.0 * const_hit / total))
    print('解码器自身长度命中          %5d / %d = %6.2f%%'
          % (dec_hit, dec_total, 100.0 * dec_hit / max(dec_total, 1)))

    print('\n-- 按是否见过 --')
    for k, name in [('seen', '见过  '), ('unseen', '没见过')]:
        h, n = per_seen[k]
        dh, dn = dec_seen[k]
        if n:
            print('%s  n=%4d   头 %6.2f%%   解码器 %6.2f%%'
                  % (name, n, 100.0 * h / n, 100.0 * dh / max(dn, 1)))

    print('\n-- 长度分布（金标 -> 头预测，前 6）--')
    print('金标 :', dict(gold_len_hist.most_common(6)))
    print('预测 :', dict(pred_len_hist.most_common(6)))

    print('\n-- 头与解码器判断不一致时 --')
    if dis['n']:
        print('不一致样本 n=%d' % dis['n'])
        print('  头对、解码器错   %4d  (%.1f%%)' % (dis['head'], 100.0 * dis['head'] / dis['n']))
        print('  解码器对、头错   %4d  (%.1f%%)' % (dis['dec'], 100.0 * dis['dec'] / dis['n']))
        print('  两个都错         %4d  (%.1f%%)'
              % (dis['n'] - dis['head'] - dis['dec'] - dis['tie'],
                 100.0 * (dis['n'] - dis['head'] - dis['dec'] - dis['tie']) / dis['n']))
        print('  头比解码器更接近  %4d  (%.1f%%)'
              % (dis['head_closer'], 100.0 * dis['head_closer'] / dis['n']))
    else:
        print('（没有不一致的样本）')

    print('\n-- 判读 --')
    head_acc = 100.0 * head_hit / total
    dec_acc = 100.0 * dec_hit / max(dec_total, 1)
    const_acc = 100.0 * const_hit / total
    print('头 %.2f%%   解码器 %.2f%%   常数基线 %.2f%%' % (head_acc, dec_acc, const_acc))

    if head_acc <= const_acc + 1.0:
        print('头没有超过「总猜同一个长度」。')
        print('=> 边界信息不在表示里。')
    elif head_acc < dec_acc - 0.5:
        print('头明显不如解码器自己判的准。')
        if dis['n'] and dis['head'] > dis['dec']:
            print('但两者不一致时头更常对（%d 对 %d）——存在选择性使用的空间，'
                  '值得按置信度收窄触发条件。' % (dis['head'], dis['dec']))
        else:
            print('两者不一致时也是解码器更常对（%d 对 %d）。'
                  % (dis['dec'], dis['head']))
            print('=> 更差的估计去覆盖更好的估计，任何阈值都只能减少伤害、不能变成收益。')
            print('   结论：边界信息在表示里，并且已经被 CRF 用上了；并联的头是更吵的副本。')
    else:
        print('头不弱于解码器。')
        print('=> 值得调阈值与触发条件，有可能救回正收益。')


TAG_NAME = []

if __name__ == '__main__':
    main()