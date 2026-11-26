# coding=utf-8
"""KNN 检索类型先验。

思路：把训练集每个 token 的表示存进 datastore；推理时对每个 token 检索 k 个
最近邻，用它们的标签分布作为「类型先验」，与模型自己的 softmax 融合：

    p = (1 - lam) * p_model + lam * p_knn

和词典的区别：词典要求字符串完全一致，检索只看语义相似度，所以
「黄陵面花」和「黄陵面塑」这种不同串也能互相借力——正是未见实体的痛点。
"""
import os

import torch
import torch.nn.functional as F


class KNNStore(object):
    """近邻库。keys 已做 L2 归一化，内积即余弦相似度。"""

    def __init__(self, keys, values, num_tags, k=32, tau=1.0, lam=0.5):
        self.keys = keys            # [N, D] float16
        self.values = values        # [N]    long
        self.num_tags = num_tags
        self.k = k
        self.tau = tau
        self.lam = lam
        self.device = keys.device

    # ---------------- 持久化 ----------------
    def save(self, path):
        d = os.path.dirname(path)
        if d and not os.path.exists(d):
            os.makedirs(d)
        torch.save({'keys': self.keys.cpu().half(),
                    'values': self.values.cpu(),
                    'num_tags': self.num_tags}, path)

    @classmethod
    def load(cls, path, k=32, tau=1.0, lam=0.5):
        try:
            obj = torch.load(path, map_location='cpu', weights_only=True)
        except TypeError:                      # torch < 2.0 没有 weights_only
            obj = torch.load(path, map_location='cpu')
        return cls(obj['keys'], obj['values'], obj['num_tags'],
                   k=k, tau=tau, lam=lam)

    def to(self, device):
        self.keys = self.keys.to(device)
        self.values = self.values.to(device)
        self.device = device
        return self

    def __len__(self):
        return self.keys.size(0)

    # ---------------- 检索 ----------------
    @torch.no_grad()
    def knn_dist(self, queries, chunk=1024):
        """queries: [M, D]（会自动归一化）→ [M, num_tags] 归一化概率"""
        if self.keys.device != queries.device:
            self.to(queries.device)
        q = F.normalize(queries.float(), dim=-1)
        out = torch.zeros(q.size(0), self.num_tags,
                          device=q.device, dtype=torch.float32)
        for start in range(0, q.size(0), chunk):
            end = min(start + chunk, q.size(0))
            sim = torch.matmul(q[start:end], self.keys.t().float())   # [c, N]
            k = min(self.k, sim.size(1))
            vals, idx = torch.topk(sim, k, dim=1)                     # [c, k]
            w = torch.exp(-(1.0 - vals) / self.tau)                   # 余弦距离 → 权重
            lab = self.values[idx]                                    # [c, k]
            # 按标签累加权重
            acc = torch.zeros(end - start, self.num_tags,
                              device=q.device, dtype=torch.float32)
            acc.scatter_add_(1, lab, w)
            out[start:end] = acc
        # 权重全部下溢时退回均匀分布，避免 log(0) 污染 CRF
        s = out.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(out, 1.0 / self.num_tags)
        out = torch.where(s > 0, out / (s + 1e-12), uniform)
        return out

    # ---------------- 融合 ----------------
    def fuse(self, emissions, fused, mask):
        """emissions: [B,L,T]  fused: [B,L,D]  mask: [B,L]"""
        B, L, T = emissions.shape
        m = mask.bool().reshape(-1)
        if m.sum() == 0:
            return emissions
        q = fused.reshape(-1, fused.size(-1))[m]
        knn = self.knn_dist(q)                                   # [M, T]
        p_model = torch.softmax(emissions.reshape(-1, T).float(), dim=-1)[m]
        p = (1.0 - self.lam) * p_model + self.lam * knn
        full = torch.zeros(B * L, T, device=emissions.device, dtype=p.dtype)
        full[m] = p
        return torch.log(full + 1e-12).view(B, L, T)


@torch.no_grad()
def build_store(model, loader, device, num_tags, max_entries=0, progress=None):
    """跑一遍训练集，收集 (表示, 标签) 作为 datastore。"""
    m = getattr(model, 'module', model)
    m.eval()
    keys, vals = [], []
    for step, batch in enumerate(loader):
        token_ids = batch['token_ids'].to(device)
        masks = batch['attention_masks'].to(device)
        ttype = batch['token_type_ids'].to(device)
        py = batch.get('pinyin_ids')
        rd = batch.get('radical_ids')
        py = py.to(device) if py is not None else None
        rd = rd.to(device) if rd is not None else None
        labels = batch['labels'].to(device)

        h, _ = m.encode(token_ids, masks, ttype, py, rd)     # [B,L,D]
        valid = masks.bool()
        keys.append(h[valid].float().cpu())
        vals.append(labels[valid].cpu())
        if progress and step % 50 == 0:
            progress('datastore 构建 %d/%d' % (step, len(loader)))

    keys = torch.cat(keys, 0)
    vals = torch.cat(vals, 0)
    if max_entries and keys.size(0) > max_entries:
        idx = torch.randperm(keys.size(0))[:max_entries]
        keys, vals = keys[idx], vals[idx]
    keys = F.normalize(keys, dim=-1).half()
    return keys, vals