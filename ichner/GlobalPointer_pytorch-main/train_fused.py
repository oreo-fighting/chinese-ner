"""
Date: 2021-05-31 19:50:58
LastEditors: GodK
"""

import os
import config
import sys
import random
import argparse
import torch
import numpy as np
import json
from transformers import BertTokenizerFast, BertModel
from common.utils import Preprocessor, multilabel_categorical_crossentropy
from models.GlobalPointer import DataMaker, MyDataset, GlobalPointer, MetricsCalculator
from models.GlobalPointerFused import FusedDataMaker, GlobalPointerFused
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import glob
import time

# --- TF32: 打开张量核（PyTorch 1.12+ 默认关闭矩阵乘 TF32）---
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print('[backend] tf32_matmul=%s tf32_cudnn=%s @ %s' % (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.cuda.get_device_name(0)))

try:                       # wandb 只是可选的日志后端，没装也要能训练
    import wandb
except ImportError:
    wandb = None

from evaluate import load_model

config = config.train_config
hyper_parameters = config["hyper_parameters"]


def parse_args():
    parser = argparse.ArgumentParser(description="GlobalPointer NER trainer")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--output_suffix", default=None,
                        help="输出子目录名，例如 seed_123；默认使用时间戳")
    parser.add_argument("--output_root", default=None,
                        help="覆盖 config['path_to_save_model']")
    parser.add_argument("--log_every", type=int, default=10,
                        help="每多少个 step 打印一次训练进度")
    # ---- 融合相关 ----
    parser.add_argument("--exp_name", default=None,
                        help="同时决定数据集目录和输出目录，默认用 config 里的 ich_ner")
    parser.add_argument("--vocab_dir", default=None,
                        help="pinyin2id / radical2id / char2radical 所在目录，"
                             "默认 datasets/<exp_name>")
    parser.add_argument("--no_gate", action="store_true",
                        help="关掉门控，改成「逐流 LayerNorm + 直接拼接」")
    parser.add_argument("--gate_hidden", type=int, default=128)
    parser.add_argument("--pinyin_embed_dim", type=int, default=64)
    parser.add_argument("--radical_embed_dim", type=int, default=32)
    parser.add_argument("--no_pinyin", action="store_true")
    parser.add_argument("--no_radical", action="store_true")
    # ---- 冒烟用 ----
    parser.add_argument("--limit", type=int, default=None,
                        help="只取前 N 条样本（本地 CPU 冒烟用）")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="每个 epoch 最多跑多少个 step（冒烟用）")
    return parser.parse_args()


CLI_ARGS = parse_args()
if CLI_ARGS.seed is not None:
    hyper_parameters["seed"] = CLI_ARGS.seed
if CLI_ARGS.epochs is not None:
    hyper_parameters["epochs"] = CLI_ARGS.epochs
if CLI_ARGS.batch_size is not None:
    hyper_parameters["batch_size"] = CLI_ARGS.batch_size
if CLI_ARGS.lr is not None:
    hyper_parameters["lr"] = CLI_ARGS.lr
if CLI_ARGS.output_root:
    config["path_to_save_model"] = CLI_ARGS.output_root

# exp_name 同时决定数据集和输出目录；融合探路默认仍用 ich_ner
if CLI_ARGS.exp_name:
    config["exp_name"] = CLI_ARGS.exp_name
VOCAB_DIR = CLI_ARGS.vocab_dir or os.path.join(
    config["data_home"], config["exp_name"])

os.environ["TOKENIZERS_PARALLELISM"] = "true"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
config["num_workers"] = 6 if sys.platform.startswith("linux") else 0

# 可复现：原代码只设了 torch 种子，numpy / random 没设
random.seed(hyper_parameters["seed"])
np.random.seed(hyper_parameters["seed"])
torch.manual_seed(hyper_parameters["seed"])
torch.cuda.manual_seed_all(hyper_parameters["seed"])
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if config["logger"] == "wandb" and config["run_type"] == "train" and wandb is not None:
    # init wandb
    wandb.init(project="GlobalPointer_" + config["exp_name"],
               config=hyper_parameters  # Initialize config
               )
    wandb.run.name = config["run_name"] + "_" + wandb.run.id

    model_state_dict_dir = wandb.run.dir
    logger = wandb
elif config["run_type"] == "train":
    run_dir = CLI_ARGS.output_suffix or time.strftime("%Y-%m-%d_%H.%M.%S", time.localtime())
    model_state_dict_dir = os.path.join(config["path_to_save_model"], config["exp_name"],
                                        run_dir)
    if not os.path.exists(model_state_dict_dir):
        os.makedirs(model_state_dict_dir)
    with open(os.path.join(model_state_dict_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": hyper_parameters["seed"], "config": config},
                  f, ensure_ascii=False, indent=2)

tokenizer = BertTokenizerFast.from_pretrained(config["bert_path"], add_special_tokens=True, do_lower_case=False)


def _load_json(name):
    path = os.path.join(VOCAB_DIR, name)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# 词表必须和 CRF 版 preprocess_ich.py 用的是同一份，否则两边的拼音/部首
# 特征不是同一个东西，融合实验就不可比
pinyin2id = _load_json("pinyin2id.json")
radical2id = _load_json("radical2id.json")
char2radical = _load_json("char2radical.json")
print("[info] 词表：拼音 %d / 部首 %d / char2radical %d"
      % (len(pinyin2id), len(radical2id), len(char2radical)), flush=True)


def load_data(data_path, data_type="train"):
    """读取数据集

    返回：{"text":"","entity_list":[(start, end_inclusive, label), ...]}
    """
    if data_type == "train" or data_type == "valid":
        datas = []
        with open(data_path, encoding="utf-8") as f:
            for line in f:
                line = json.loads(line)
                item = {}
                item["text"] = line["text"]
                item["entity_list"] = []
                for k, v in line['label'].items():
                    for spans in v.values():
                        for start, end in spans:
                            item["entity_list"].append((start, end, k))
                datas.append(item)
        return datas
    else:
        return json.load(open(data_path, encoding="utf-8"))


ent2id_path = os.path.join(config["data_home"], config["exp_name"], config["ent2id"])
ent2id = load_data(ent2id_path, "ent2id")
ent_type_size = len(ent2id)


def data_generator(data_type="train"):
    """
    读取数据，生成DataLoader。
    """

    if data_type == "train":
        train_data_path = os.path.join(config["data_home"], config["exp_name"], config["train_data"])
        train_data = load_data(train_data_path, "train")
        valid_data_path = os.path.join(config["data_home"], config["exp_name"], config["valid_data"])
        valid_data = load_data(valid_data_path, "valid")
    elif data_type == "valid":
        valid_data_path = os.path.join(config["data_home"], config["exp_name"], config["valid_data"])
        valid_data = load_data(valid_data_path, "valid")
        train_data = []
    elif data_type == "test":
        valid_data_path = os.path.join(config["data_home"], config["exp_name"], config["test_data"])
        valid_data = load_data(valid_data_path, "valid")
        train_data = []

    # 冒烟模式：只取前 N 条，方便本地 CPU 上把整条链路跑通
    if CLI_ARGS.limit:
        train_data = train_data[:CLI_ARGS.limit]
        valid_data = valid_data[:CLI_ARGS.limit]

    all_data = train_data + valid_data

    # TODO:句子截取
    max_tok_num = 0
    for sample in all_data:
        tokens = tokenizer(sample["text"])["input_ids"]
        max_tok_num = max(max_tok_num, len(tokens))
    assert max_tok_num <= hyper_parameters[
        "max_seq_len"], f'数据文本最大token数量{max_tok_num}超过预设{hyper_parameters["max_seq_len"]}'
    max_seq_len = min(max_tok_num, hyper_parameters["max_seq_len"])

    data_maker = FusedDataMaker(tokenizer, pinyin2id, radical2id, char2radical)

    if data_type == "train":
        # train_inputs = data_maker.generate_inputs(train_data, max_seq_len, ent2id)
        # valid_inputs = data_maker.generate_inputs(valid_data, max_seq_len, ent2id)
        train_dataloader = DataLoader(MyDataset(train_data),
                                      batch_size=hyper_parameters["batch_size"],
                                      shuffle=True,
                                      num_workers=config["num_workers"],
                                      drop_last=False,
                                      collate_fn=lambda x: data_maker.generate_batch(x, max_seq_len, ent2id)
                                      )
        valid_dataloader = DataLoader(MyDataset(valid_data),
                                      batch_size=hyper_parameters["batch_size"],
                                      shuffle=False,
                                      num_workers=config["num_workers"],
                                      drop_last=False,
                                      collate_fn=lambda x: data_maker.generate_batch(x, max_seq_len, ent2id)
                                      )
        # for batch in train_dataloader:
        #     print(batch[1].shape)
        #     print(hyper_parameters["batch_size"])
        #     break
        return train_dataloader, valid_dataloader
    else:
        # valid_inputs = data_maker.generate_inputs(valid_data, max_seq_len, ent2id)
        valid_dataloader = DataLoader(MyDataset(valid_data),
                                      batch_size=hyper_parameters["batch_size"],
                                      shuffle=False,
                                      num_workers=config["num_workers"],
                                      drop_last=False,
                                      collate_fn=lambda x: data_maker.generate_batch(x, max_seq_len, ent2id)
                                      )
        return valid_dataloader


metrics = MetricsCalculator()


def train_step(batch_train, model, optimizer, criterion):
    # batch_input_ids:(batch_size, seq_len)    batch_labels:(batch_size, ent_type_size, seq_len, seq_len)
    (batch_samples, batch_input_ids, batch_attention_mask, batch_token_type_ids,
     batch_labels, batch_pinyin_ids, batch_radical_ids) = batch_train
    batch_input_ids, batch_attention_mask, batch_token_type_ids, batch_labels = (batch_input_ids.to(device),
                                                                                 batch_attention_mask.to(device),
                                                                                 batch_token_type_ids.to(device),
                                                                                 batch_labels.to(device)
                                                                                 )
    batch_pinyin_ids = batch_pinyin_ids.to(device)
    batch_radical_ids = batch_radical_ids.to(device)

    logits = model(batch_input_ids, batch_attention_mask, batch_token_type_ids,
                   batch_pinyin_ids, batch_radical_ids)

    loss = criterion(batch_labels, logits)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


encoder = BertModel.from_pretrained(config["bert_path"])
model = GlobalPointerFused(
    encoder, ent_type_size, 64,
    pinyin_vocab_size=len(pinyin2id),
    radical_vocab_size=len(radical2id),
    pinyin_embed_dim=CLI_ARGS.pinyin_embed_dim,
    radical_embed_dim=CLI_ARGS.radical_embed_dim,
    gate_hidden=CLI_ARGS.gate_hidden,
    use_gate=not CLI_ARGS.no_gate,
    use_pinyin=not CLI_ARGS.no_pinyin,
    use_radical=not CLI_ARGS.no_radical,
)
model = model.to(device)
print("[info] 融合配置：gate=%s pinyin=%s radical=%s 流维度=%s"
      % (model.use_gate, model.use_pinyin, model.use_radical, model.stream_dims), flush=True)
print("[info] 参数量 %.2f M" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)

if config["logger"] == "wandb" and config["run_type"] == "train" and wandb is not None:
    wandb.watch(model)


def train(model, dataloader, epoch, optimizer):
    model.train()
    print("[train] global_pointer epoch %d/%d start" %
          (epoch + 1, hyper_parameters["epochs"]), flush=True)

    # loss func
    def loss_fun(y_true, y_pred):
        """
        y_true:(batch_size, ent_type_size, seq_len, seq_len)
        y_pred:(batch_size, ent_type_size, seq_len, seq_len)
        """
        batch_size, ent_type_size = y_pred.shape[:2]
        y_true = y_true.reshape(batch_size * ent_type_size, -1)
        y_pred = y_pred.reshape(batch_size * ent_type_size, -1)
        loss = multilabel_categorical_crossentropy(y_true, y_pred)
        return loss

    # scheduler
    if hyper_parameters["scheduler"] == "CAWR":
        T_mult = hyper_parameters["T_mult"]
        rewarm_epoch_num = hyper_parameters["rewarm_epoch_num"]
        # 原代码这里用的是全局 train_dataloader，不是入参 dataloader：
        # 单独调用 train() 时会 NameError。改成用入参。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                         len(dataloader) * rewarm_epoch_num,
                                                                         T_mult)
    elif hyper_parameters["scheduler"] == "Step":
        decay_rate = hyper_parameters["decay_rate"]
        decay_steps = hyper_parameters["decay_steps"]
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=decay_steps, gamma=decay_rate)
    else:
        scheduler = None

    pbar = tqdm(enumerate(dataloader), total=len(dataloader))
    total_loss = 0.
    for batch_ind, batch_data in pbar:
        if CLI_ARGS.max_steps and batch_ind >= CLI_ARGS.max_steps:
            print("[smoke] 达到 --max_steps=%d，提前结束本 epoch" % CLI_ARGS.max_steps, flush=True)
            break

        loss = train_step(batch_data, model, optimizer, loss_fun)

        total_loss += loss

        avg_loss = total_loss / (batch_ind + 1)
        if scheduler is not None:
            scheduler.step()

        pbar.set_description(
            f'Project:{config["exp_name"]}, Epoch: {epoch + 1}/{hyper_parameters["epochs"]}, Step: {batch_ind + 1}/{len(dataloader)}')
        pbar.set_postfix(loss=avg_loss, lr=optimizer.param_groups[0]["lr"])
        global_step = epoch * len(dataloader) + batch_ind + 1
        total_steps = hyper_parameters["epochs"] * len(dataloader)
        if ((batch_ind + 1) % max(CLI_ARGS.log_every, 1) == 0
                or batch_ind == len(dataloader) - 1):
            print("[train] global_pointer epoch %d/%d step %d/%d global %d/%d loss %.4f lr %.2e" %
                  (epoch + 1, hyper_parameters["epochs"], batch_ind + 1, len(dataloader),
                   global_step, total_steps, avg_loss, optimizer.param_groups[0]["lr"]),
                  flush=True)

        if config["logger"] == "wandb" and wandb is not None and batch_ind % config["log_interval"] == 0:
            logger.log({
                "epoch": epoch,
                "train_loss": avg_loss,
                "learning_rate": optimizer.param_groups[0]['lr'],
            })


def valid_step(batch_valid, model):
    (batch_samples, batch_input_ids, batch_attention_mask, batch_token_type_ids,
     batch_labels, batch_pinyin_ids, batch_radical_ids) = batch_valid
    batch_input_ids, batch_attention_mask, batch_token_type_ids, batch_labels = (batch_input_ids.to(device),
                                                                                 batch_attention_mask.to(device),
                                                                                 batch_token_type_ids.to(device),
                                                                                 batch_labels.to(device)
                                                                                 )
    batch_pinyin_ids = batch_pinyin_ids.to(device)
    batch_radical_ids = batch_radical_ids.to(device)
    with torch.no_grad():
        logits = model(batch_input_ids, batch_attention_mask, batch_token_type_ids,
                   batch_pinyin_ids, batch_radical_ids)
    sample_f1, sample_precision, sample_recall = metrics.get_evaluate_fpr(logits, batch_labels)

    return sample_f1, sample_precision, sample_recall


def valid(model, dataloader, split="valid", extra=None):
    """按整份数据集累计 TP/FP/FN 计算 micro-F1。

    原实现是「每个 batch 算一个 F1，再对 batch 求平均」。这样最后一个不完整的
    batch 权重被放大，句子数少的样本影响也变大，得到的数**和另外五个模型的
    micro-F1 不可比**（那五个是按实体总数累计的）。这里改成全局累计。
    """
    model.eval()

    tp = fp = fn = 0
    # 顺带统计门控值：门控饱和到 1 就说明它退化成了「等权拼接」
    gate_sum = 0.0
    gate_cnt = 0
    gate_min, gate_max = 1.0, 0.0
    for batch_data in tqdm(dataloader, desc="Validating"):
        (batch_samples, batch_input_ids, batch_attention_mask, batch_token_type_ids,
         batch_labels, batch_pinyin_ids, batch_radical_ids) = batch_data
        batch_input_ids = batch_input_ids.to(device)
        batch_attention_mask = batch_attention_mask.to(device)
        batch_token_type_ids = batch_token_type_ids.to(device)
        batch_labels = batch_labels.to(device)
        batch_pinyin_ids = batch_pinyin_ids.to(device)
        batch_radical_ids = batch_radical_ids.to(device)
        with torch.no_grad():
            logits = model(batch_input_ids, batch_attention_mask, batch_token_type_ids,
                   batch_pinyin_ids, batch_radical_ids)
        if getattr(model, "last_gate", None) is not None:
            g = model.last_gate.float()
            gate_sum += g.sum().item()
            gate_cnt += g.numel()
            gate_min = min(gate_min, g.min().item())
            gate_max = max(gate_max, g.max().item())
        pred = (logits > 0).cpu().numpy()
        true = (batch_labels > 0).cpu().numpy()
        tp += int((pred & true).sum())
        fp += int((pred & ~true).sum())
        fn += int((~pred & true).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print(f'[{split}] precision={precision:.4f} recall={recall:.4f} micro_f1={f1:.4f} '
          f'(tp={tp} fp={fp} fn={fn})', flush=True)
    if gate_cnt:
        print('[gate] %s mean=%.4f min=%.4f max=%.4f'
              % (split, gate_sum / gate_cnt, gate_min, gate_max), flush=True)
    if config["logger"] == "wandb" and wandb is not None:
        logger.log({"valid_precision": precision, "valid_recall": recall, "valid_f1": f1})

    result = {"split": split, "precision": round(precision, 4),
              "recall": round(recall, 4), "f1": round(f1, 4),
              "tp": tp, "fp": fp, "fn": fn}
    # 门控均值进指标文件，汇总脚本就不用再去翻日志
    if gate_cnt:
        result["gate_mean"] = round(gate_sum / gate_cnt, 4)
        result["gate_min"] = round(gate_min, 4)
        result["gate_max"] = round(gate_max, 4)
    if extra:
        result.update(extra)
    if config["run_type"] == "train":
        with open(os.path.join(model_state_dict_dir, "metrics_%s.json" % split), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    return result


if __name__ == '__main__':
    if config["run_type"] == "train":
        train_dataloader, valid_dataloader = data_generator()

        # optimizer
        init_learning_rate = float(hyper_parameters["lr"])
        optimizer = torch.optim.Adam(model.parameters(), lr=init_learning_rate)

        print("[info] global_pointer seed=%s device=%s output=%s" %
              (hyper_parameters["seed"], device, model_state_dict_dir), flush=True)

        max_f1 = -1.0
        best_model_path = os.path.join(model_state_dict_dir, "best_model_state_dict.pt")
        for epoch in range(hyper_parameters["epochs"]):
            train(model, train_dataloader, epoch, optimizer)
            valid_result = valid(model, valid_dataloader, "valid")
            valid_f1 = valid_result["f1"]
            if valid_f1 > max_f1:
                max_f1 = valid_f1
                if valid_f1 > config["f1_2_save"]:  # save the best model
                    model_state_num = len(glob.glob(model_state_dict_dir + "/model_state_dict_*.pt"))
                    torch.save(model.state_dict(),
                               os.path.join(model_state_dict_dir, "model_state_dict_{}.pt".format(model_state_num)))
                    torch.save(model.state_dict(), best_model_path)
                print("[best] global_pointer epoch %d/%d dev_f1=%.4f best_dev_f1=%.4f *" %
                      (epoch + 1, hyper_parameters["epochs"], valid_f1, max_f1), flush=True)
            else:
                print("[best] global_pointer epoch %d/%d dev_f1=%.4f best_dev_f1=%.4f" %
                      (epoch + 1, hyper_parameters["epochs"], valid_f1, max_f1), flush=True)
            if config["logger"] == "wandb" and wandb is not None:
                logger.log({"Best_F1": max_f1})
        if os.path.exists(best_model_path):
            print("[test] loading best checkpoint: %s" % best_model_path, flush=True)
            model.load_state_dict(torch.load(best_model_path, map_location=device))
        else:
            print("[test] no best checkpoint found; testing current model", flush=True)
            best_model_path = ""
        print("Testing on held-out test set...", flush=True)
        test_dataloader = data_generator(data_type="test")
        test_result = valid(model, test_dataloader, "test", extra={
            "seed": hyper_parameters["seed"],
            "best_valid_f1": round(max_f1, 4),
            "checkpoint": best_model_path,
        })
        print("[test] global_pointer saved metrics_test.json: P=%.4f R=%.4f F1=%.4f" %
              (test_result["precision"], test_result["recall"], test_result["f1"]),
              flush=True)
    elif config["run_type"] == "eval":
        # 此处的 eval 是为了评估测试集的 p r f1（如果测试集有标签的情况），无标签预测使用 evaluate.py
        model = load_model()
        test_dataloader = data_generator(data_type="test")
        valid(model, test_dataloader)
