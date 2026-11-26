# coding=utf-8
"""统一超参配置。

设计原则
--------
1. 五个模型目录里的代码完全一致，**差异只写在各自的 variant.json 里**
   （use_bert / use_lstm / use_pinyin / use_radical / use_gate）。
   这样修一个 bug 就是修五个，不会再出现「pinyin 目录修了、radical 目录忘了」。
2. variant.json 提供默认值，命令行参数优先级更高，方便做单点实验。
3. bool 类参数在 parse 之后统一规整成 'True' / 'False' 字符串
   （仓库里原有代码大量使用 args.use_lstm == 'True' 这种写法，保持兼容）。
"""
import argparse
import json
import os

VARIANT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variant.json')

# 这些参数统一规整成 'True' / 'False'
BOOL_ARGS = (
    'use_bert', 'use_lstm', 'use_idcnn', 'use_crf', 'use_kd',
    'use_pinyin', 'use_radical', 'use_gate', 'concat_norm', 'use_knn', 'use_bnd', 'bnd_apply',
)


def _to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ('true', '1', 'yes', 'y', 't')


def load_variant(path=VARIANT_FILE):
    """读取本目录的 variant.json；不存在就返回空 dict（等价于用代码里的默认值）。"""
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(VARIANT_FILE), path)
    if not os.path.exists(path):
        return {}
    # 用 utf-8-sig：Windows 记事本保存 json 会带 BOM，普通 utf-8 读会直接报错
    with open(path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


class Args:
    def get_parser(self, argv=None):
        # 先扫一遍 --variant_file，好知道该用哪个预设文件
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument('--variant_file', default='variant.json')
        pre_args, _ = pre.parse_known_args(argv)
        variant = load_variant(pre_args.variant_file)

        parser = argparse.ArgumentParser(description='BERT/BiLSTM + CRF 中文 NER')
        parser.add_argument('--variant_file', default=pre_args.variant_file, type=str,
                            help='模型预设文件，默认 variant.json（BERT 版）；'
                                 'variant_fromscratch.json 是从零训练的版本')

        # ---------- 任务与数据 ----------
        parser.add_argument('--data_name', default='ich_ner', type=str)
        parser.add_argument('--data_dir', default='./data/ich_ner', type=str)
        parser.add_argument('--bert_dir', default='../model_hub/chinese-bert-wwm-ext/', type=str)
        parser.add_argument('--output_dir', default='./checkpoints', type=str)
        parser.add_argument('--log_dir', default='./logs', type=str)
        parser.add_argument('--model_name', default='bert_pinyin_radical_crf', type=str,
                            help='checkpoint 子目录名，一般由 variant.json 的 name 决定')

        # ---------- 模型结构 ----------
        parser.add_argument('--use_bert', default='True', type=str,
                            help='True=预训练 BERT 编码器；False=随机初始化字符嵌入')
        parser.add_argument('--use_lstm', default='False', type=str)
        parser.add_argument('--use_idcnn', default='False', type=str)
        parser.add_argument('--use_crf', default='True', type=str)
        parser.add_argument('--use_kd', default='False', type=str)
        parser.add_argument('--use_pinyin', default='False', type=str)
        parser.add_argument('--use_radical', default='False', type=str)
        parser.add_argument('--use_gate', default='True', type=str,
                            help='True=门控加权融合；False=直接 concat（消融用）')
        parser.add_argument('--concat_norm', default='False', type=str,
                            help='use_gate=False 时是否先对每一路做 LayerNorm 再拼接；'
                                 '门控内部自带 LayerNorm，不打开这个开关，'
                                 '64/32 维的拼音/部首嵌入会被 768 维 BERT 输出淹没')
        parser.add_argument('--gate_hidden', default=128, type=int)
        parser.add_argument('--use_bnd', default='False', type=str,
                            help='是否启用边界长度头（预测实体终点的位置）')
        parser.add_argument('--bnd_max_len', default=16, type=int,
                            help='长度分类头覆盖的最大实体长度')
        parser.add_argument('--bnd_weight', default=0.5, type=float,
                            help='长度辅助损失的权重')
        parser.add_argument('--bnd_thresh', default=0.6, type=float,
                            help='推理时只有长度预测置信度高于此值才修正终点')
        parser.add_argument('--bnd_max_delta', default=4, type=int,
                            help='允许修正的最大字数幅度，超出则不动')
        parser.add_argument('--bnd_apply', default='True', type=str,
                            help='训练完是否在推理时真的修正；False 用于消融')
        parser.add_argument('--use_knn', default='False', type=str,
                            help='是否启用 KNN 检索类型先验（仅推理阶段生效）')
        parser.add_argument('--knn_k', default=32, type=int)
        parser.add_argument('--knn_tau', default=1.0, type=float)
        parser.add_argument('--knn_lambdas', default='0.2,0.4,0.6', type=str,
                            help='要扫的融合系数，逗号分隔')
        parser.add_argument('--knn_store', default='', type=str,
                            help='已有 datastore 路径；为空则训练后现场构建')
        parser.add_argument('--knn_save', default='', type=str,
                            help='把构建好的 datastore 存到哪')
        parser.add_argument('--knn_max_entries', default=0, type=int,
                            help='datastore 条目上限，0 表示不限制')
        parser.add_argument('--embed_dim', default=768, type=int,
                            help='use_bert=False 时的字符嵌入维度')
        parser.add_argument('--lstm_hidden', default=256, type=int)
        parser.add_argument('--num_layers', default=1, type=int)
        parser.add_argument('--mid_linear_dims', default=256, type=int)
        parser.add_argument('--pinyin_vocab_size', default=0, type=int,
                            help='0=运行时从 pinyin2id.json 自动读取')
        parser.add_argument('--pinyin_embed_dim', default=64, type=int)
        parser.add_argument('--radical_vocab_size', default=0, type=int,
                            help='0=运行时从 radical2id.json 自动读取')
        parser.add_argument('--radical_embed_dim', default=32, type=int)
        parser.add_argument('--pinyin_style', default='normal', type=str,
                            choices=['normal', 'tone3'],
                            help='拼音标注风格：不带调 / 带调（tone3 能区分同音不同调的多音字）')

        # ---------- 正则与优化 ----------
        parser.add_argument('--dropout', default=0.3, type=float, help='分类头 / 特征分支 dropout')
        parser.add_argument('--bert_dropout', default=0.1, type=float,
                            help='BERT 内部 dropout，保持预训练默认值 0.1（原代码误用了 0.3）')
        parser.add_argument('--lr', default=5e-5, type=float, help='BERT 参数学习率')
        parser.add_argument('--other_lr', default=3e-4, type=float,
                            help='分类头 / 特征 embedding 学习率')
        parser.add_argument('--crf_lr', default=1e-2, type=float, help='CRF 转移矩阵学习率')
        parser.add_argument('--weight_decay', default=0.01, type=float)
        parser.add_argument('--adam_epsilon', default=1e-8, type=float)
        parser.add_argument('--warmup_proportion', default=0.1, type=float)
        parser.add_argument('--max_grad_norm', default=5.0, type=float,
                            help='梯度裁剪阈值；<=0 表示不裁剪')

        # ---------- 训练流程 ----------
        parser.add_argument('--seed', default=123, type=int)
        parser.add_argument('--train_batch_size', default=16, type=int)
        parser.add_argument('--eval_batch_size', default=32, type=int)
        parser.add_argument('--max_seq_len', default=128, type=int)
        parser.add_argument('--epoch', default=20, type=int)
        parser.add_argument('--eval_steps', default=90, type=int, help='每多少步在 dev 上评估一次')
        parser.add_argument('--patience', default=0, type=int,
                            help='连续多少次评估没提升就早停；0=不早停')
        parser.add_argument('--num_workers', default=0, type=int,
                            help='DataLoader 子进程数。保持 0：模型已经在 GPU 上之后再 fork 子进程，'
                                 '子进程会卡在第一次内存分配上死锁（现象是显存占着但利用率 0%）。'
                                 '数据只有 6 千条，0 和 2 速度几乎没差别')
        parser.add_argument('--gpu_ids', default='0', type=str)
        parser.add_argument('--num_tags', default=33, type=int)

        # ---------- 动作 ----------
        parser.add_argument('--rebuild_features', default='False', type=str,
                            help='True=强制重建 data/ich_ner/final_data/*.pkl')
        parser.add_argument('--only_eval', default='False', type=str,
                            help='True=不训练，直接用已有 checkpoint 评估')
        parser.add_argument('--save_predictions', default='True', type=str,
                            help='True=把 test 的逐句 gold/pred 存成 json，便于后续错误分析')
        parser.add_argument('--predict_text', default=None, nargs='+',
                            help='只做预测不打分：给一句或几句中文，加载已有 checkpoint 输出实体后退出')

        # variant.json 里出现的键，只要 parser 认识，就作为默认值
        known = {a.dest for a in parser._actions}
        defaults = {}
        for key, value in variant.items():
            dest = 'model_name' if key == 'name' else key
            if dest in known:
                defaults[dest] = value
        if defaults:
            parser.set_defaults(**defaults)

        args = parser.parse_args(argv)
        for name in BOOL_ARGS + ('rebuild_features', 'only_eval', 'save_predictions'):
            setattr(args, name, 'True' if _to_bool(getattr(args, name)) else 'False')
        # 门控只在真的有额外特征时才有意义
        if args.use_pinyin == 'False' and args.use_radical == 'False':
            args.use_gate = 'False'
        return args