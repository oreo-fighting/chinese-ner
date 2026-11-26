# coding=utf-8
"""ich_ner 数据预处理：把「字 + 拼音 + 部首」编码成三路 id 序列。

相对原实现修复的问题
--------------------
1. **拼音是逐字查的，丢了上下文**。原代码 `pinyin(char)[0][0]` 每个字单独查，
   多音字永远取默认读音（「的」永远是 de，「重」永远是 zhong）。
   现在改成**整句一次 `pinyin(text)`**，pypinyin 会走词组词典，
   「重庆」→ chong qing、「音乐」→ yin yue，多音字真正按上下文取音。
2. **标点/数字/英文也被当成读音**。原代码给「、」分配了 pinyin id 422，
   部首则给 [UNK]，两路特征在非汉字位置互相矛盾。现在非汉字统一 [UNK]。
3. **CLS/SEP 两路不一致**。原代码拼音用 0（PAD）当 CLS/SEP，部首用真实的
   [CLS]=2/[SEP]=3，同一位置的语义不一致。现在两张词表都保留
   <PAD>:0 <UNK>:1 <CLS>:2 <SEP>:3，四路对齐。
4. **词表要手工先生成**（gen_pinyin2id.py / build_radical_map.py 跑完才能 preprocess），
   否则 KeyError。现在预处理自己从 train+dev 统计并写词表。
5. **实体被切句截断时直接 raise**（cutSentences.refactor_labels），或者悄悄丢标。
   现在按「黄金实体边界」切分，保证不切断实体，也不会丢标签。
6. **特征缓存没有版本标记**：改了特征代码但忘了删 pkl，就会拿旧特征训练。
   现在写 feature_meta.json，特征配置变了自动重建。
7. **长度断言缺失**：token_ids 长度没校验，出问题要到训练时才炸。现在逐条断言。
"""
import json
import logging
import os
import re

from pypinyin import pinyin, Style
from transformers import BertTokenizer

from utils import commonUtils
from feature_types import BertFeature

logger = logging.getLogger(__name__)

FEATURE_VERSION = 4
HAN_RE = re.compile(u'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')

STYLE_MAP = {'normal': Style.NORMAL, 'tone3': Style.TONE3}

PUNCT_FOR_SPLIT = u'。！？!?；;，,、：:）)」』】》“”'


class InputExample:
    def __init__(self, set_type, text, labels=None):
        self.set_type = set_type
        self.text = text
        self.labels = labels


class NerProcessor:
    def __init__(self, cut_sent=True, cut_sent_len=256):
        self.cut_sent = cut_sent
        self.cut_sent_len = cut_sent_len

    @staticmethod
    def read_json(file_path):
        with open(file_path, encoding='utf-8') as f:
            return json.load(f)

    def get_examples(self, raw_examples, set_type):
        from utils import cutSentences
        examples = []
        for item in raw_examples:
            text = item['text']
            labels = item.get('labels', [])
            if not text:
                continue
            if self.cut_sent:
                for chunk, chunk_labels, _ in cutSentences.split_with_labels(
                        text, labels, self.cut_sent_len):
                    examples.append(InputExample(set_type=set_type,
                                                 text=chunk, labels=chunk_labels))
            else:
                norm = [(label[1], label[4], int(label[2])) for label in labels]
                examples.append(InputExample(set_type=set_type, text=text, labels=norm))
        return examples


# --------------------------------------------------------------------------- #
# 特征抽取
# --------------------------------------------------------------------------- #
def char_readings(text, pinyin_style='normal'):
    """返回与 text 逐字对齐的读音列表（非汉字返回它自己，后续统一映射为 UNK）。"""
    if not text:
        return []
    style = STYLE_MAP.get(pinyin_style, Style.NORMAL)
    try:
        # errors=lambda x: list(x) 让非汉字段按字返回，保证与 text 逐字对齐
        groups = pinyin(text, style=style, errors=lambda item: list(item))
        readings = [syl for group in groups for syl in group]
        if len(readings) == len(text):
            return readings
    except Exception as exc:                      # pragma: no cover - 兜底
        logger.warning('sentence-level pinyin failed: %s', exc)
    # 兜底：逐字查，仍然保证对齐
    readings = []
    for char in text:
        try:
            readings.append(pinyin(char, style=style)[0][0])
        except Exception:
            readings.append(char)
    return readings


def is_han(char):
    return bool(HAN_RE.match(char))


def _build_vocab(items):
    """特殊符号占 0~3，其余从 4 开始连续编号。

    注意不能写成 `idx + len(vocab)`：len(vocab) 会在循环中增长，id 会变成 4,6,8...
    """
    vocab = {'<PAD>': 0, '<UNK>': 1, '<CLS>': 2, '<SEP>': 3}
    offset = len(vocab)
    for idx, item in enumerate(sorted(items)):
        vocab[item] = offset + idx
    return vocab


def build_pinyin_vocab(texts, pinyin_style='normal'):
    readings = set()
    for text in texts:
        for char, reading in zip(text, char_readings(text, pinyin_style)):
            if is_han(char):
                readings.add(reading)
    return _build_vocab(readings)


def load_char2radical(args):
    """优先用仓库里的 char2radical.json，没有就从部首字典现场构建。"""
    root = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(root, 'char2radical.json'),
                 os.path.join(args.data_dir, 'mid_data', 'char2radical.json')):
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f), path

    dict_path = os.path.join(args.data_dir, 'mid_data', 'Dictionary_radical_simplified.json')
    if not os.path.exists(dict_path):
        logger.warning('char2radical.json 与部首字典都不存在，部首特征全部为 UNK')
        return {}, None
    with open(dict_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    char2radical = {}
    for char, info in raw.items():
        radical = (info or {}).get('radical', '')
        if radical:
            char2radical[char] = radical
    out_path = os.path.join(root, 'char2radical.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(char2radical, f, ensure_ascii=False)
    logger.info('从部首字典构建 char2radical.json：%d 字', len(char2radical))
    return char2radical, out_path


def build_radical_vocab(texts, char2radical):
    radicals = set()
    for text in texts:
        for char in text:
            if is_han(char):
                radicals.add(char2radical.get(char, '[UNK]'))
    return _build_vocab(radicals)


def convert_bert_example(ex_idx, example, tokenizer, max_seq_len, ent2id,
                         labels, pinyin2id, radical2id, char2radical,
                         pinyin_style='normal', stats=None):
    raw_text = example.text
    entities = example.labels

    tokens = list(raw_text)
    assert len(tokens) == len(raw_text)

    callback_info = (raw_text,)
    callback_labels = {x: [] for x in ['O'] + labels}

    label_ids = [0] * len(tokens)
    for ent in entities:
        ent_type, ent_text, ent_start = ent[0], ent[1], ent[-1]
        ent_end = ent_start + len(ent_text) - 1
        if ent_start < 0 or ent_end >= len(tokens) or ent_text != raw_text[ent_start:ent_end + 1]:
            # 原实现会直接写坏标签或越界；这里显式跳过并计数
            if stats is not None:
                stats['bad_entities'] = stats.get('bad_entities', 0) + 1
            continue
        callback_labels[ent_type].append((ent_text, ent_start))
        if ent_start == ent_end:
            label_ids[ent_start] = ent2id['S-' + ent_type]
        else:
            label_ids[ent_start] = ent2id['B-' + ent_type]
            label_ids[ent_end] = ent2id['E-' + ent_type]
            for pos in range(ent_start + 1, ent_end):
                label_ids[pos] = ent2id['I-' + ent_type]
    callback_info += (callback_labels,)

    label_ids = label_ids[:max_seq_len - 2]
    label_ids = [0] + label_ids + [0]
    label_ids.extend([0] * (max_seq_len - len(label_ids)))
    assert len(label_ids) == max_seq_len, len(label_ids)

    # 直接按字拼 id，不用 tokenizer.encode_plus(text=list_of_chars)。
    # 原来那条路依赖 transformers 内部「传入 list 就当已分词」的隐式行为：
    # 4.10 可以，新版会直接抛 "Input is not a string"。换台服务器 / 换个版本就崩，
    # 而且崩在数据预处理这一步很难看出原因。这里手工拼，行为与版本无关，也更快。
    # 中文逐字切，每个字就是一个 token，所以拼出来的结果和原来完全一致。
    body = tokenizer.convert_tokens_to_ids(tokens[:max_seq_len - 2])
    token_ids = [tokenizer.cls_token_id] + body + [tokenizer.sep_token_id]
    attention_masks = [1] * len(token_ids)
    pad_len = max_seq_len - len(token_ids)
    token_ids = token_ids + [tokenizer.pad_token_id] * pad_len
    attention_masks = attention_masks + [0] * pad_len
    token_type_ids = [0] * max_seq_len
    assert len(token_ids) == max_seq_len, len(token_ids)

    pinyin_ids = None
    if pinyin2id is not None:
        # 整句取音（pypinyin 会走词组词典），非汉字一律 <UNK>
        readings = char_readings(raw_text, pinyin_style)
        body = []
        for char, reading in zip(raw_text, readings):
            body.append(pinyin2id[reading] if is_han(char) and reading in pinyin2id
                        else pinyin2id['<UNK>'])
        body = body[:max_seq_len - 2]
        pinyin_ids = [pinyin2id['<CLS>']] + body + [pinyin2id['<SEP>']]
        pinyin_ids.extend([pinyin2id['<PAD>']] * (max_seq_len - len(pinyin_ids)))
        assert len(pinyin_ids) == max_seq_len

    radical_ids = None
    if radical2id is not None:
        body = [radical2id.get(char2radical.get(char, '[UNK]'), radical2id['<UNK>'])
                if is_han(char) else radical2id['<UNK>'] for char in raw_text]
        body = body[:max_seq_len - 2]
        radical_ids = [radical2id['<CLS>']] + body + [radical2id['<SEP>']]
        radical_ids.extend([radical2id['<PAD>']] * (max_seq_len - len(radical_ids)))
        assert len(radical_ids) == max_seq_len

    if ex_idx < 2:
        logger.info('*** %s-example-%d ***', example.set_type, ex_idx)
        logger.info('text: %s', ''.join(tokens))
        logger.info('token_ids: %s', token_ids)
        if pinyin_ids is not None:
            logger.info('pinyin_ids: %s', pinyin_ids)
        if radical_ids is not None:
            logger.info('radical_ids: %s', radical_ids)
        logger.info('labels: %s', label_ids)

    feature = BertFeature(token_ids=token_ids,
                          attention_masks=[int(x) for x in attention_masks],
                          token_type_ids=token_type_ids,
                          pinyin_ids=pinyin_ids,
                          radical_ids=radical_ids,
                          labels=label_ids)
    return feature, callback_info


def convert_examples_to_features(examples, max_seq_len, bert_dir, ent2id, labels,
                                 pinyin2id=None, radical2id=None, char2radical=None,
                                 pinyin_style='normal'):
    tokenizer = BertTokenizer(os.path.join(bert_dir, 'vocab.txt'))
    features, callback_info = [], []
    stats = {}
    logger.info('Convert %d examples to features', len(examples))
    for idx, example in enumerate(examples):
        if not example.text:
            continue
        feature, tmp_callback = convert_bert_example(
            idx, example, tokenizer, max_seq_len, ent2id, labels,
            pinyin2id, radical2id, char2radical, pinyin_style, stats)
        features.append(feature)
        callback_info.append(tmp_callback)
    if stats.get('bad_entities'):
        logger.warning('跳过 %d 个越界/错位的实体标注', stats['bad_entities'])
    logger.info('Build %d features', len(features))
    return features, callback_info


def compute_feature_stats(features, callback_info, pinyin2id=None, radical2id=None,
                          char2radical=None):
    """统计特征覆盖率，写进 feature_meta.json，方便判断特征到底有没有信息量。"""
    total_chars = 0
    han_chars = 0
    pinyin_unk = 0
    radical_unk = 0
    for feature, (text, _) in zip(features, callback_info):
        for pos, char in enumerate(text):
            total_chars += 1
            if not is_han(char):
                continue
            han_chars += 1
            if pinyin2id is not None and feature.pinyin_ids is not None:
                if feature.pinyin_ids[pos + 1] == pinyin2id['<UNK>']:
                    pinyin_unk += 1
            if radical2id is not None and feature.radical_ids is not None:
                if feature.radical_ids[pos + 1] == radical2id['<UNK>']:
                    radical_unk += 1
    return {
        'chars': total_chars,
        'han_chars': han_chars,
        'pinyin_unk': pinyin_unk,
        'pinyin_unk_rate': round(pinyin_unk / max(han_chars, 1), 4),
        'radical_unk': radical_unk,
        'radical_unk_rate': round(radical_unk / max(han_chars, 1), 4),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def get_data(processor, mid_dir, json_file, mode, ent2id, labels, args,
             pinyin2id, radical2id, char2radical):
    raw_examples = processor.read_json(os.path.join(mid_dir, json_file))
    examples = processor.get_examples(raw_examples, mode)
    data = convert_examples_to_features(
        examples, args.max_seq_len, args.bert_dir, ent2id, labels,
        pinyin2id, radical2id, char2radical, args.pinyin_style)
    save_path = os.path.join(args.data_dir, 'final_data')
    os.makedirs(save_path, exist_ok=True)
    commonUtils.save_pkl(save_path, data, mode)
    return data


def _meta_path(args):
    return os.path.join(args.data_dir, 'final_data', 'feature_meta.json')


def features_ready(args):
    meta_path = _meta_path(args)
    if not os.path.exists(meta_path):
        return False, '缺少 feature_meta.json'
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    if meta.get('version') != FEATURE_VERSION:
        return False, '特征版本号不一致'
    if meta.get('max_seq_len') != args.max_seq_len:
        return False, 'max_seq_len 变了（缓存 %s / 当前 %s）' % (
            meta.get('max_seq_len'), args.max_seq_len)
    if meta.get('pinyin_style') != args.pinyin_style:
        return False, 'pinyin_style 变了'
    for split in ('train', 'dev', 'test'):
        if not os.path.exists(os.path.join(args.data_dir, 'final_data', '%s.pkl' % split)):
            return False, '缺少 %s.pkl' % split
    return True, 'ok'


def build(args, force=False):
    """生成 final_data/*.pkl + 各张词表。返回 pinyin2id / radical2id（可能为 None）。"""
    os.makedirs(os.path.join(args.log_dir), exist_ok=True)
    mid_dir = os.path.join(args.data_dir, 'mid_data')

    with open(os.path.join(mid_dir, 'labels.json'), 'r', encoding='utf-8') as f:
        labels = json.load(f)
    with open(os.path.join(mid_dir, 'nor_ent2id.json'), 'r', encoding='utf-8') as f:
        ent2id = json.load(f)
    id2ent = {v: k for k, v in ent2id.items()}
    args.num_tags = len(ent2id)

    with open(os.path.join(mid_dir, 'train.json'), 'r', encoding='utf-8') as f:
        train_raw = json.load(f)
    with open(os.path.join(mid_dir, 'dev.json'), 'r', encoding='utf-8') as f:
        dev_raw = json.load(f)
    train_texts = [item['text'] for item in train_raw if item['text']]
    dev_texts = [item['text'] for item in dev_raw if item['text']]

    pinyin2id = radical2id = char2radical = None

    # 两路特征都生成（与具体模型无关），这样五个目录的 pkl 完全一致，
    # 换 variant 不需要重建，也不会出现「模型要拼音、pkl 里没有」的情况。
    pinyin2id = build_pinyin_vocab(train_texts + dev_texts, args.pinyin_style)
    commonUtils.save_json(mid_dir, pinyin2id, 'pinyin2id')
    logger.info('拼音词表 %d 个（含 4 个特殊符号）', len(pinyin2id))

    char2radical, src = load_char2radical(args)
    if src is None:
        char2radical = {}
    radical2id = build_radical_vocab(train_texts + dev_texts, char2radical)
    commonUtils.save_json(mid_dir, radical2id, 'radical2id')
    logger.info('部首词表 %d 个；char2radical 覆盖 %d 字', len(radical2id), len(char2radical))

    processor = NerProcessor(cut_sent=True, cut_sent_len=args.max_seq_len)
    train_data = get_data(processor, mid_dir, 'train.json', 'train', ent2id, labels,
                          args, pinyin2id, radical2id, char2radical)
    dev_data = get_data(processor, mid_dir, 'dev.json', 'dev', ent2id, labels,
                        args, pinyin2id, radical2id, char2radical)
    test_data = get_data(processor, mid_dir, 'test.json', 'test', ent2id, labels,
                         args, pinyin2id, radical2id, char2radical)

    # 训练集的可读版本（方便人工检查切句与标签）
    # 文件名带 data_name：原来写死成 ich_ner_，换数据集（如 cluener）会串名
    cut_path = os.path.join(mid_dir, '{}_{}_cut.txt'.format(args.data_name, args.max_seq_len))
    with open(cut_path, 'w', encoding='utf-8') as f:
        for feature, (text, _) in zip(train_data[0], train_data[1]):
            for char, label_id in zip(text, feature.labels[1:len(text) + 1]):
                f.write('%s %s\n' % (char, id2ent[label_id]))
            f.write('\n')

    meta = {
        'version': FEATURE_VERSION,
        'max_seq_len': args.max_seq_len,
        'pinyin_style': args.pinyin_style,
        'num_tags': args.num_tags,
        'pinyin_vocab': len(pinyin2id) if pinyin2id else 0,
        'radical_vocab': len(radical2id) if radical2id else 0,
        'train_size': len(train_data[0]),
        'dev_size': len(dev_data[0]),
        'test_size': len(test_data[0]),
        'stats': compute_feature_stats(train_data[0], train_data[1],
                                       pinyin2id, radical2id, char2radical),
    }
    with open(_meta_path(args), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    logger.info('feature meta: %s', json.dumps(meta, ensure_ascii=False))
    return pinyin2id, radical2id


def ensure_features(args, force=False):
    """特征不存在 / 配置变了就重建，然后返回词表大小。"""
    ok, reason = features_ready(args)
    if force or not ok:
        logger.info('重建特征：%s', 'forced' if force else reason)
        build(args, force=force)
    else:
        logger.info('复用已有特征（%s）', _meta_path(args))
    pinyin_vocab = radical_vocab = 0
    for name in ('pinyin2id', 'radical2id'):
        path = os.path.join(args.data_dir, 'mid_data', '%s.json' % name)
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                size = len(json.load(f))
            if name == 'pinyin2id':
                pinyin_vocab = size
            else:
                radical_vocab = size
    return pinyin_vocab, radical_vocab


if __name__ == '__main__':
    args = config_args = None
    import config
    args = config.Args().get_parser()
    commonUtils.set_logger(os.path.join(args.log_dir, 'preprocess_ich.log'))
    ensure_features(args, force=args.rebuild_features == 'True')
    print('预处理完成：', os.path.join(args.data_dir, 'final_data'))