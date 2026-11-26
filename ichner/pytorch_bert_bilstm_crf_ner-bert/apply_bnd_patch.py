# coding=utf-8
"""给 BERT-CRF 仓库打「边界长度头」补丁。

只改 2 个文件：
  config.py          新增 --use_bnd / --bnd_max_len / --bnd_weight / --bnd_thresh 等
  bert_ner_model.py  __init__ 加一个长度分类头；forward 里加辅助损失和推理时的终点修正

训练逻辑、数据预处理、main.py 全部不动。

用法（在干净仓库上执行，不要和 retner 的 KNN 补丁混用）：
    python apply_bnd_patch.py <repo_dir>
可重复执行。
"""
import io
import os
import sys


def read(path):
    with io.open(path, encoding='utf-8') as f:
        return f.read()


def write(path, text):
    bak = path + '.bak_bnd'
    if not os.path.exists(bak):
        with io.open(bak, 'w', encoding='utf-8') as f:
            f.write(read(path))
    with io.open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def sub(text, old, new, path, count=1):
    if new in text:
        return text
    n = text.count(old)
    if n == 0:
        raise SystemExit('[失败] %s 找不到:\n%s' % (path, old[:200]))
    if count and n != count:
        raise SystemExit('[失败] %s 片段出现 %d 次，期望 %d:\n%s'
                         % (path, n, count, old[:200]))
    return text.replace(old, new, count if count else -1)


def sub_last(text, old, new, path):
    """替换最后一次出现（BertNerModel 在文件里排在最后）。"""
    if new in text:
        return text
    i = text.rfind(old)
    if i < 0:
        raise SystemExit('[失败] %s 找不到:\n%s' % (path, old[:200]))
    return text[:i] + new + text[i + len(old):]


# --------------------------------------------------------------------------- #
BND_ARGS = """        parser.add_argument('--use_bnd', default='False', type=str,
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
"""

BND_INIT = """        if self.concat_norm:
            self.concat_norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])
        self._init_core(args, sum(dims))

        # ---- 边界长度头：预测「从实体起点开始有多长」 ----
        self.use_bnd = getattr(args, 'use_bnd', 'False') == 'True'
        if self.use_bnd:
            import json as _json
            import os as _os
            _p = _os.path.join(args.data_dir, 'mid_data', 'nor_ent2id.json')
            with open(_p, encoding='utf-8') as _f:
                self.tag2id = _json.load(_f)
            self.id2tag = {int(v): k for k, v in self.tag2id.items()}
            self.tag_name = [self.id2tag.get(i, 'O')
                             for i in range(max(self.id2tag) + 1)]
            self.bnd_head = nn.Linear(sum(dims), args.bnd_max_len + 1)
            nn.init.normal_(self.bnd_head.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.bnd_head.bias, 0.0)
            print('边界长度头：%d 类 / 权重 %.2f / 阈值 %.2f / 幅度上限 %d'
                  % (args.bnd_max_len + 1, args.bnd_weight,
                     args.bnd_thresh, args.bnd_max_delta))
"""

BND_METHODS = '''
    # ---------------------- 边界长度头 ----------------------
    def _bnd_loss(self, logits, labels, masks):
        """只在实体起点位置监督它的长度（1..bnd_max_len），其它位置忽略。"""
        B, L, K = logits.shape
        tgt = torch.full((B, L), -100, dtype=torch.long, device=logits.device)
        names = self.tag_name
        for b in range(B):
            seq = labels[b].tolist()
            msk = masks[b].tolist()
            i, n = 0, len(seq)
            while i < n:
                if not msk[i]:
                    break
                ti = int(seq[i])
                t = names[ti] if 0 <= ti < len(names) else 'O'
                if t == 'O' or '-' not in t:
                    i += 1
                    continue
                pre = t.split('-', 1)[0]
                if pre == 'S':
                    tgt[b, i] = 1
                    i += 1
                    continue
                if pre == 'B':
                    j = i
                    while j + 1 < n and msk[j + 1]:
                        tj = int(seq[j + 1])
                        nt = names[tj] if 0 <= tj < len(names) else 'O'
                        if nt.startswith('I-') or nt.startswith('E-'):
                            j += 1
                        else:
                            break
                    tgt[b, i] = min(j - i + 1, K - 1)
                    i = j + 1
                    continue
                i += 1
        if int((tgt >= 0).sum().item()) == 0:
            return logits.sum() * 0.0
        return self.loss_fct(logits.reshape(-1, K), tgt.reshape(-1))

    def _bnd_correct(self, decoded, logits, masks):
        """按长度头的预测改写每个实体的终点。decoded 是 list[list[int]]。"""
        from bnd_utils import apply_length_correction
        probs = torch.softmax(logits.detach().float(), dim=-1)
        conf, pred = probs.max(dim=-1)
        out = []
        for b, seq in enumerate(decoded):
            n = len(seq)
            lens = pred[b, :n].tolist()
            prs = conf[b, :n].tolist()
            new_tags, _ = apply_length_correction(
                seq, lens, prs, self.tag2id, self.id2tag,
                thresh=float(self.args.bnd_thresh),
                max_delta=int(self.args.bnd_max_delta),
                max_len=int(self.args.bnd_max_len))
            out.append(new_tags)
        return out
'''

BND_FORWARD = """        bnd_logits = self.bnd_head(fused) if self.use_bnd else None
        output = self._loss_and_decode(emissions, attention_masks, labels)
        if self.use_bnd:
            if self.training and labels is not None:
                _loss, _dec = output
                output = (_loss + self.args.bnd_weight *
                          self._bnd_loss(bnd_logits, labels, attention_masks), _dec)
            elif (not self.training) and isinstance(output, list) \\
                    and getattr(self.args, 'bnd_apply', 'True') == 'True':
                output = self._bnd_correct(output, bnd_logits, attention_masks)"""


def patch_config(repo):
    p = os.path.join(repo, 'config.py')
    t = read(p)
    if "'use_bnd'" not in t:
        if "'concat_norm',\n)" in t:
            t = t.replace("'concat_norm',\n)",
                          "'concat_norm', 'use_bnd', 'bnd_apply',\n)", 1)
        elif "'use_knn',\n)" in t:
            t = t.replace("'use_knn',\n)",
                          "'use_knn', 'use_bnd', 'bnd_apply',\n)", 1)
        else:
            raise SystemExit('[失败] config.py 里找不到 BOOL_ARGS 结尾')
    t = sub(t,
            "        parser.add_argument('--gate_hidden', default=128, type=int)\n",
            "        parser.add_argument('--gate_hidden', default=128, type=int)\n" + BND_ARGS,
            p)
    write(p, t)
    print('  config.py          ok')


def patch_model(repo):
    p = os.path.join(repo, 'bert_ner_model.py')
    t = read(p)

    t = sub(t,
            "        if self.concat_norm:\n"
            "            self.concat_norms = nn.ModuleList([nn.LayerNorm(d) for d in dims])\n"
            "        self._init_core(args, sum(dims))\n",
            BND_INIT,
            p)

    t = sub(t,
            "        return torch.cat(streams, dim=-1), None\n"
            "\n"
            "    def forward(self, token_ids, attention_masks, token_type_ids=None,",
            "        return torch.cat(streams, dim=-1), None\n"
            + BND_METHODS +
            "\n    def forward(self, token_ids, attention_masks, token_type_ids=None,",
            p)

    t = sub_last(t,
                 "        output = self._loss_and_decode(emissions, attention_masks, labels)",
                 BND_FORWARD,
                 p)

    write(p, t)
    print('  bert_ner_model.py  ok')


def main():
    repo = sys.argv[1] if len(sys.argv) > 1 else '.'
    print('打补丁:', repo)
    patch_config(repo)
    patch_model(repo)
    print('\n完成。备份后缀 .bak_bnd；bnd_utils.py 需放在仓库根目录。')


if __name__ == '__main__':
    main()