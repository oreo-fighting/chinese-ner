# coding=utf-8
"""上服务器先跑这个：10 秒验证检索模块没写错，再花 25 分钟训练。

    python selftest_knn.py
"""
import torch
import torch.nn.functional as F

import knn_retrieval


def main():
    torch.manual_seed(0)
    D, N, T = 64, 2000, 6
    keys = F.normalize(torch.randn(N, D), dim=-1).half()
    values = torch.randint(0, T, (N,))
    store = knn_retrieval.KNNStore(keys, values, T, k=8, tau=1.0, lam=0.5)

    # 1) 用库里的向量当查询，最近邻必须是它自己
    idx = torch.tensor([7, 123, 999])
    dist = store.knn_dist(keys[idx].float())
    ok1 = bool((dist.sum(dim=-1) - 1.0).abs().max() < 1e-4)
    top = dist.argmax(dim=-1)
    ok2 = bool((top == values[idx]).all())
    print('[1] 概率归一化      ', 'OK' if ok1 else 'FAIL')
    print('[2] 近邻命中标签    ', 'OK' if ok2 else 'FAIL')

    # 3) lam=0 必须等价于原模型；lam=1 必须等于 knn
    B, L = 2, 5
    emissions = torch.randn(B, L, T)
    fused = torch.randn(B, L, D)
    mask = torch.ones(B, L, dtype=torch.uint8)
    mask[1, 3:] = 0

    store.lam = 0.0
    e0 = store.fuse(emissions, fused, mask)
    merged = torch.exp(e0) * mask.unsqueeze(-1)
    p_m = F.softmax(emissions, dim=-1) * mask.unsqueeze(-1)
    ok3 = bool((merged - p_m).abs().max() < 1e-5)
    print('[3] lam=0 等价原模型', 'OK' if ok3 else 'FAIL')

    store.lam = 1.0
    e1 = store.fuse(emissions, fused, mask)
    q = fused[0, 0]
    k_d = store.knn_dist(q.reshape(1, -1))[0]
    ok4 = bool((torch.exp(e1[0, 0]) - k_d).abs().max() < 1e-5)
    print('[4] lam=1 等于 knn  ', 'OK' if ok4 else 'FAIL')

    # 5) 存储往返
    store.save('/tmp/_knn_selftest.pt')
    st2 = knn_retrieval.KNNStore.load('/tmp/_knn_selftest.pt', k=8, tau=1.0)
    ok5 = bool(torch.equal(st2.values, values) and st2.keys.shape == keys.shape)
    print('[5] 存取往返        ', 'OK' if ok5 else 'FAIL')

    allok = all([ok1, ok2, ok3, ok4, ok5])
    print()
    print('全部通过 ✓' if allok else '有失败项 ✗ —— 先别训练，把输出发回来看')
    return 0 if allok else 1


if __name__ == '__main__':
    raise SystemExit(main())