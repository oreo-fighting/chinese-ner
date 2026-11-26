# coding=utf-8
"""生成论文用的图与表。

数据来源（全部是已跑完的结果，硬编码在这里便于核对与更新）：
    三档稀有度 / 结构分层 / 长度分层  ← stratified_3seed.md、rare_char_types.md
    消融四配置                      ← _ablation/ 下 9 次运行
所有数字都是实体级 micro-F1（%）。

用法：
    python _tools/make_figures.py --out D:/new_model/paper/figs
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 0.8

# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
MODELS = ['BERT-CRF', 'BERT-部首-CRF', '本文', 'GlobalPointer']
COLORS = {'BERT-CRF': '#8c8c8c', 'BERT-部首-CRF': '#e6a23c',
          '本文': '#c0392b', 'GlobalPointer': '#2c6fb1'}
MARKERS = {'BERT-CRF': 'o', 'BERT-部首-CRF': 's', '本文': 'D', 'GlobalPointer': '^'}

RARITY = [
    ('正常字', 1933, {'BERT-CRF': 80.29, 'BERT-部首-CRF': 81.23, '本文': 81.21, 'GlobalPointer': 82.25}),
    ('仅低频字', 84, {'BERT-CRF': 80.89, 'BERT-部首-CRF': 80.63, '本文': 83.17, 'GlobalPointer': 79.30}),
    ('未登录字', 20, {'BERT-CRF': 83.33, 'BERT-部首-CRF': 86.66, '本文': 86.90, 'GlobalPointer': 77.99}),
]

STRUCT = [
    ('重叠实体', 196, {'BERT-CRF': 61.15, 'BERT-部首-CRF': 60.99, '本文': 61.48, 'GlobalPointer': 67.60}),
    ('嵌套实体', 95, {'BERT-CRF': 44.24, 'BERT-部首-CRF': 41.01, '本文': 44.65, 'GlobalPointer': 59.10}),
]

LENGTH = [
    ('1-2 字', 898, {'BERT-CRF': 79.20, 'BERT-部首-CRF': 79.83, '本文': 79.99, 'GlobalPointer': 79.68}),
    ('3-4 字', 792, {'BERT-CRF': 82.95, 'BERT-部首-CRF': 83.95, '本文': 84.15, 'GlobalPointer': 85.00}),
    ('5 字', 105, {'BERT-CRF': 74.67, 'BERT-部首-CRF': 75.40, '本文': 74.06, 'GlobalPointer': 77.74}),
    ('>=6 字', 242, {'BERT-CRF': 78.59, 'BERT-部首-CRF': 80.45, '本文': 80.46, 'GlobalPointer': 83.66}),
]

# (显示名, 均值, 标准差)
ABLATION = [
    ('BERT-CRF\n(无额外特征)', 80.35, 0.30),
    ('直接拼接', 80.53, 0.16),
    ('归一化\n+ 拼接', 80.81, 0.78),
    ('归一化\n+ 门控 (本文)', 81.34, 0.26),
]

# 主结果：(模型, seed123, seed456, seed789, 均值, 标准差)
MAIN = [
    ('BERT-CRF', 80.56, 80.48, 80.00, 80.35, 0.30),
    ('BERT-BiLSTM-CRF', 80.50, 80.54, 80.61, 80.55, 0.06),
    ('BERT-拼音-CRF', 80.42, 79.97, 80.51, 80.30, 0.29),
    ('BERT-部首-CRF', 80.76, 82.11, 80.90, 81.26, 0.74),
    ('本文方法', 81.53, 81.05, 81.45, 81.34, 0.26),
    ('GlobalPointer', 82.32, 82.32, 81.65, 82.10, 0.39),
]

# 配对 t 检验：(对比, 均值差, CI 下, CI 上, p, 同号种子数)
PAIRED = [
    ('本文 − BERT-CRF', 1.00, -0.10, 2.09, 0.059, '3/3'),
    ('本文 − BERT-BiLSTM-CRF', 0.79, 0.14, 1.45, 0.035, '3/3'),
    ('本文 − BERT-拼音-CRF', 1.04, 0.82, 1.27, 0.003, '3/3'),
    ('本文 − BERT-部首-CRF', 0.09, -2.40, 2.57, 0.894, '2/3'),
    ('GlobalPointer − 本文', 0.75, -0.58, 2.08, 0.135, '2/3'),
    ('GlobalPointer − BERT-CRF', 1.75, 1.51, 1.99, 0.001, '3/3'),
]

# 实体类型：(类型, 实体数, 各模型 F1, 本文−基线, 三个种子是否同号)
TYPE = [
    ('HeriName', 620, {'BERT-CRF': 79.47, 'BERT-部首-CRF': 81.40, '本文': 81.10, 'GlobalPointer': 83.53}, 1.63, '是'),
    ('Location', 582, {'BERT-CRF': 86.84, 'BERT-部首-CRF': 87.23, '本文': 87.71, 'GlobalPointer': 87.59}, 0.87, '是'),
    ('Craftsmanship', 246, {'BERT-CRF': 75.21, 'BERT-部首-CRF': 75.29, '本文': 74.83, 'GlobalPointer': 74.19}, -0.38, '否'),
    ('Time', 219, {'BERT-CRF': 81.90, 'BERT-部首-CRF': 81.93, '本文': 82.40, 'GlobalPointer': 82.63}, 0.51, '否'),
    ('Material', 147, {'BERT-CRF': 72.07, 'BERT-部首-CRF': 74.97, '本文': 73.12, 'GlobalPointer': 72.65}, 1.05, '否'),
    ('Person', 91, {'BERT-CRF': 81.45, 'BERT-部首-CRF': 83.70, '本文': 84.45, 'GlobalPointer': 83.59}, 2.99, '是'),
    ('Nation', 84, {'BERT-CRF': 74.47, 'BERT-部首-CRF': 73.91, '本文': 76.03, 'GlobalPointer': 79.69}, 1.56, '否'),
    ('Organization', 48, {'BERT-CRF': 68.30, 'BERT-部首-CRF': 67.32, '本文': 69.55, 'GlobalPointer': 68.92}, 1.24, '否'),
]

# 跨解码器：(框架, 融合前均值, 前 std, 融合后均值, 后 std, 差值描述)
CROSS = [
    ('BIOES\n+ CRF', 80.35, 0.30, 81.34, 0.26, '+1.00 (3/3)'),
    ('Global\nPointer', 82.10, 0.39, 82.06, 0.20, '−0.04 (1/3)'),
]

# 归一化拼接 vs 门控 的分层差值：(分层, 实体数, Δ均值, 三个种子是否同号)
CONCAT_DELTA = [
    ('1-2 字', 898, 1.06, '是'),
    ('3-4 字', 792, 0.07, '否'),
    ('5 字', 105, -0.98, '否'),
    ('>=6 字', 242, 0.74, '否'),
    ('含生僻字', 104, 2.79, '否'),
    ('不含生僻字', 1933, 0.41, '否'),
]


def _save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  已保存 %s' % path)
    return path


# --------------------------------------------------------------------------- #
# 图 1：稀有度梯度（核心图）
# --------------------------------------------------------------------------- #
def fig_rarity(out):
    labels = ['%s\n(n=%d)' % (n, c) for n, c, _ in RARITY]
    x = np.arange(len(RARITY))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    for m in MODELS:
        ys = [d[m] for _, _, d in RARITY]
        ax.plot(x, ys, marker=MARKERS[m], color=COLORS[m], lw=1.9, ms=7,
                label=m, zorder=3, clip_on=False)
        for xi, yi in zip(x, ys):
            ax.annotate('%.2f' % yi, (xi, yi), textcoords='offset points',
                        xytext=(0, 8), ha='center', fontsize=8.5, color=COLORS[m])

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('实体级 micro-F1 (%)')
    ax.set_ylim(74, 90)
    ax.grid(axis='y', ls='--', lw=0.6, alpha=0.45, zorder=0)
    ax.legend(loc='lower left', frameon=False, fontsize=9, ncol=2)
    ax.set_title('字符型难度：模型表现随稀有度呈相反趋势', fontsize=11, pad=10)
    return _save(fig, out, 'fig2_rarity.png')


# --------------------------------------------------------------------------- #
# 图 2：结构型难度
# --------------------------------------------------------------------------- #
def fig_struct(out):
    labels = ['%s\n(n=%d)' % (n, c) for n, c, _ in STRUCT]
    x = np.arange(len(STRUCT))
    w = 0.19
    fig, ax = plt.subplots(figsize=(6.4, 3.8))

    for i, m in enumerate(MODELS):
        ys = [d[m] for _, _, d in STRUCT]
        pos = x + (i - 1.5) * w
        bars = ax.bar(pos, ys, w, color=COLORS[m], label=m, edgecolor='white', lw=0.6, zorder=3)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.6, '%.1f' % y,
                    ha='center', fontsize=8, color='#333')

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('实体级 micro-F1 (%)')
    ax.set_ylim(35, 75)
    ax.grid(axis='y', ls='--', lw=0.6, alpha=0.45, zorder=0)
    ax.legend(loc='upper left', frameon=False, fontsize=9, ncol=2)

    # 标注 GP 的领先幅度
    for xi, (_, _, d) in enumerate(STRUCT):
        gap = d['GlobalPointer'] - d['本文']
        ax.annotate('+%.2f' % gap, xy=(xi + 0.285, d['GlobalPointer']),
                    xytext=(xi + 0.30, d['GlobalPointer'] + 2.6),
                    fontsize=9, color=COLORS['GlobalPointer'], fontweight='bold')
    ax.set_title('结构型难度：BIOES 序列标注的表示上限', fontsize=11, pad=10)
    return _save(fig, out, 'fig3_structure.png')


# --------------------------------------------------------------------------- #
# 图 3：长度分层
# --------------------------------------------------------------------------- #
def fig_length(out):
    labels = ['%s\n(n=%d)' % (n, c) for n, c, _ in LENGTH]
    x = np.arange(len(LENGTH))
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for m in MODELS:
        ys = [d[m] for _, _, d in LENGTH]
        ax.plot(x, ys, marker=MARKERS[m], color=COLORS[m], lw=1.7, ms=6, label=m, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('实体级 micro-F1 (%)')
    ax.set_ylim(72, 87)
    ax.grid(axis='y', ls='--', lw=0.6, alpha=0.45, zorder=0)
    ax.legend(loc='lower right', frameon=False, fontsize=9, ncol=2)
    ax.set_title('按实体长度分层', fontsize=11, pad=10)
    return _save(fig, out, 'fig4_length.png')


# --------------------------------------------------------------------------- #
# 图 4：融合方式消融
# --------------------------------------------------------------------------- #
def fig_ablation(out):
    names = [a[0] for a in ABLATION]
    means = [a[1] for a in ABLATION]
    stds = [a[2] for a in ABLATION]
    x = np.arange(len(ABLATION))
    colors = ['#8c8c8c', '#a9b7c6', '#e6a23c', '#c0392b']

    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    bars = ax.bar(x, means, 0.55, yerr=stds, capsize=4, color=colors,
                  edgecolor='#333', lw=0.7, error_kw=dict(lw=1, ecolor='#333'), zorder=3)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.55, '%.2f' % m,
                ha='center', fontsize=9.5, fontweight='bold', color='#222')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel('实体级 micro-F1 (%)')
    ax.set_ylim(78.5, 82.6)
    ax.grid(axis='y', ls='--', lw=0.6, alpha=0.45, zorder=0)
    ax.set_title('融合方式消融（三种子均值 ± 标准差）', fontsize=11, pad=10)

    ax.annotate('', xy=(3, 81.75), xytext=(1, 80.85),
                arrowprops=dict(arrowstyle='->', lw=1.1, color='#c0392b', alpha=0.65))
    ax.text(2.0, 81.9, '特征不变，仅换融合方式', fontsize=8.5,
            color='#c0392b', ha='center')
    return _save(fig, out, 'fig5_ablation.png')


# --------------------------------------------------------------------------- #
# 图 5：模型结构
# --------------------------------------------------------------------------- #
def fig_arch(out):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis('off')

    def box(x, y, w, h, text, fc, ec='#333', fs=8.8, bold=False, tc='#111'):
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.12',
                           fc=fc, ec=ec, lw=0.9, zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=fs, zorder=3, color=tc,
                fontweight='bold' if bold else 'normal')

    def arrow(x1, y1, x2, y2, color='#555', ls='-', lw=1.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                     mutation_scale=10, lw=lw, color=color,
                                     linestyle=ls, zorder=1, shrinkA=0, shrinkB=0))

    # 三路输入
    box(0.15, 4.55, 1.55, 0.95, 'BERT\n(768)', '#dbe7f5')
    box(0.15, 3.05, 1.55, 0.95, '拼音嵌入\n(64)', '#fde8d8')
    box(0.15, 1.55, 1.55, 0.95, '部首嵌入\n(32)', '#e2f0d9')

    # 逐流 LayerNorm
    for y in (4.55, 3.05, 1.55):
        box(2.05, y, 1.25, 0.95, 'LayerNorm', '#f2f2f2', fs=8.2)

    # 门控
    box(3.65, 1.55, 1.75, 3.95, '门控模块\n\nMLP\n\nSigmoid\n\n逐通道权重', '#fff2cc', fs=8.2, bold=False)

    # 加权拼接
    box(5.75, 2.85, 1.35, 1.35, '加权拼接\n864 维', '#fce4e4', fs=8.4)

    # 分类头
    box(7.45, 4.30, 2.2, 0.85, 'Linear 864→256', '#eeeeee', fs=8.2)
    box(7.45, 3.10, 2.2, 0.85, 'Linear 256→33', '#eeeeee', fs=8.2)
    box(7.45, 1.90, 2.2, 0.85, 'CRF', '#d9d2e9', fs=8.6, bold=True)
    box(7.45, 0.70, 2.2, 0.85, 'BIOES 标签序列', '#ffffff', fs=8.2)

    for y in (5.02, 3.52, 2.02):
        arrow(1.72, y, 2.03, y)
        arrow(3.32, y, 3.63, y)
    arrow(5.42, 3.52, 5.73, 3.52, lw=1.4)
    arrow(7.12, 3.52, 7.43, 4.72)
    arrow(8.55, 4.30, 8.55, 3.97)
    arrow(8.55, 3.10, 8.55, 2.77)
    arrow(8.55, 1.90, 8.55, 1.57)

    ax.text(4.52, 5.72, '逐位置门控：每个字符决定信哪一路更多', fontsize=8.6,
            ha='center', color='#7f6000')
    ax.text(0.15, 0.15, '注：拼音 64 维、部首 32 维为可训练嵌入；门控权重为逐字符、逐通道。',
            fontsize=7.8, color='#666')
    return _save(fig, out, 'fig1_arch.png')


# --------------------------------------------------------------------------- #
# 图 6：跨解码器——同样的特征与门控，接入 CRF 与 GP
# --------------------------------------------------------------------------- #
def fig_cross(out):
    x = np.arange(len(CROSS))
    w = 0.32
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    before = [c[1] for c in CROSS]
    after = [c[3] for c in CROSS]
    ax.bar(x - w / 2, before, w, yerr=[c[2] for c in CROSS], capsize=4,
           color='#c8d6e5', edgecolor='#5b7f9e', label='仅 BERT 语义表示')
    ax.bar(x + w / 2, after, w, yerr=[c[4] for c in CROSS], capsize=4,
           color='#e8a87c', edgecolor='#a8582f', label='+ 拼音/部首门控融合')

    for xs, vals in ((x - w / 2, before), (x + w / 2, after)):
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.10, '%.2f' % v, ha='center', va='bottom', fontsize=8.8)

    lo, hi = 78.6, 83.4
    ax.set_ylim(lo, hi)
    ax.set_ylabel('实体级 F1 (%)')
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in CROSS], fontsize=9.5)
    ax.set_yticks([79, 80, 81, 82, 83])
    ax.grid(axis='y', ls=':', color='#ccc')
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.8, loc='upper left')
    ax.set_title('相同特征与门控结构，两种解码器', fontsize=10.5, pad=10)

    for xi, c in zip(x, CROSS):
        ax.annotate(c[5], xy=(xi, hi - 0.15), ha='center', fontsize=9,
                    color='#b03a2e' if c[5].startswith('−') else '#1e6b3a')
    ax.axhline(82.10, ls='--', lw=0.9, color='#999')
    ax.text(1.42, 82.18, '纯 GP 水平', fontsize=7.6, color='#777', ha='right')
    return _save(fig, out, 'fig6_cross_decoder.png')


# 跨数据集泛化：(数据集, GP−CRF 均值, 逐 seed 差值, p, 同号)
CROSS_DS_STRUCT = [
    ('ICH', 1.75, [1.76, 1.84, 1.65], 'p=0.001', '3/3'),
    ('CLUENER', -0.27, [0.27, -0.77, -0.32], 'p=0.460', '1/3'),
]

# 稀有度机制：(数据集, 含稀有字 Δ, 常见字 Δ, 注释)
CROSS_DS_RARE = [
    ('CLUENER\n拼音', 3.79, 0.29),
    ('CLUENER\n部首', 2.63, 0.48),
    ('ICH\n本文−部首', 2.54, -0.02),
]


def fig_generalization(out):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 3.9))

    # 左：GP − CRF
    x = np.arange(len(CROSS_DS_STRUCT))
    vals = [c[1] for c in CROSS_DS_STRUCT]
    colors = ['#c8d6e5' if v > 0 else '#e8a87c' for v in vals]
    ax1.bar(x, vals, 0.5, color=colors, edgecolor='#5b7f9e')
    ax1.axhline(0, color='#333', lw=0.9)
    for xi, (name, m, seeds, p, sign) in zip(x, CROSS_DS_STRUCT):
        ax1.scatter([xi] * len(seeds), seeds, s=16, color='#333', zorder=3, alpha=0.65)
        ax1.text(xi, m + (0.22 if m > 0 else -0.32), '%+.2f' % m,
                 ha='center', fontsize=9.5, fontweight='bold')
        ax1.text(xi, 4.15, '%s\n%s' % (p, sign), ha='center', fontsize=8.2, color='#555')
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in CROSS_DS_STRUCT])
    ax1.set_ylim(-1.6, 4.6)
    ax1.set_ylabel('GlobalPointer − BERT-CRF (F1 百分点)')
    ax1.set_title('(a) 结构型：无重叠/嵌套时优势消失', fontsize=10)
    ax1.grid(axis='y', ls=':', color='#ccc')
    ax1.set_axisbelow(True)

    # 右：稀有度增益
    width = 0.34
    xs = np.arange(len(CROSS_DS_RARE))
    rare = [c[1] for c in CROSS_DS_RARE]
    common = [c[2] for c in CROSS_DS_RARE]
    ax2.bar(xs - width / 2, rare, width, color='#e8a87c', edgecolor='#a8582f',
            label='含稀有字实体')
    ax2.bar(xs + width / 2, common, width, color='#c8d6e5', edgecolor='#5b7f9e',
            label='常见字实体')
    ax2.axhline(0, color='#333', lw=0.9)
    for xi, v in zip(xs - width / 2, rare):
        ax2.text(xi, v + 0.16, '+%.2f' % v, ha='center', fontsize=9)
    for xi, v in zip(xs + width / 2, common):
        ax2.text(xi, v + (0.16 if v > 0 else -0.34), '%+.2f' % v, ha='center', fontsize=9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([c[0] for c in CROSS_DS_RARE], fontsize=8.6)
    ax2.set_ylim(-1.2, 4.9)
    ax2.set_ylabel('相对无该特征的 ΔF1 (百分点)')
    ax2.set_title('(b) 字符型：增益集中在稀有字', fontsize=10)
    ax2.legend(frameon=False, fontsize=8.6, loc='upper right')
    ax2.grid(axis='y', ls=':', color='#ccc')
    ax2.set_axisbelow(True)

    # 第三：融合配置相对 CRF 的增量
    configs = ['直接拼接', '归一化拼接', '门控']
    ich_d   = [0.18, 0.46, 0.99]
    clu_d   = [-0.46, -0.39, 0.14]
    xi = np.arange(len(configs))
    w = 0.34
    ax3.bar(xi - w / 2, ich_d, w, color='#c8d6e5', edgecolor='#5b7f9e', label='ICH')
    ax3.bar(xi + w / 2, clu_d, w, color='#e8a87c', edgecolor='#a8582f', label='CLUENER')
    ax3.axhline(0, color='#333', lw=0.9)
    for a, b in zip(ich_d, clu_d):
        ax3.text(xi[ich_d.index(a)] - w / 2, a + 0.05, '%+.2f' % a, ha='center', fontsize=8.6)
        ax3.text(xi[clu_d.index(b)] + w / 2, b + (0.05 if b > 0 else -0.19), '%+.2f' % b,
                 ha='center', fontsize=8.6)
    ax3.set_xticks(xi)
    ax3.set_xticklabels(configs, fontsize=9)
    ax3.set_ylim(-0.75, 1.25)
    ax3.set_ylabel('相对 BERT-CRF 的 ΔF1')
    ax3.set_title('(c) 融合方式：只有门控在两个数据集上均为正', fontsize=10)
    ax3.legend(frameon=False, fontsize=8.6, loc='upper left')
    ax3.grid(axis='y', ls=':', color='#ccc')
    ax3.set_axisbelow(True)

    fig.tight_layout()
    return _save(fig, out, 'fig7_generalization.png')


# --------------------------------------------------------------------------- #
# 表
# --------------------------------------------------------------------------- #
def write_tables(out):
    lines = ['# 表：两类难度的分工', '',
             '| 难度类型 | 分层 | 实体数 | BERT-CRF | 部首 | 本文 | GlobalPointer | 最优 |',
             '|---|---|---|---|---|---|---|---|']
    for group, rows in (('字符型', RARITY), ('结构型', STRUCT)):
        for name, n, d in rows:
            best = max(d, key=d.get)
            cells = ['%.2f' % d[m] for m in MODELS]
            lines.append('| %s | %s | %d | %s | %s | %s | %s | **%s** |'
                         % (group, name, n, cells[0], cells[1], cells[2], cells[3],
                            best.replace('BERT-部首-CRF', '部首')))
    lines += ['', '# 表：融合方式消融（三种子）', '',
              '| 配置 | 均值 | 标准差 | 相对 BERT-CRF |', '|---|---|---|---|']
    for name, m, s in ABLATION:
        lines.append('| %s | %.2f | %.2f | %+.2f |'
                     % (name.replace('\n', ' '), m, s, m - 80.35))
    lines += ['', '# 表：长度分层', '',
              '| 长度 | 实体数 | BERT-CRF | 部首 | 本文 | GlobalPointer |', '|---|---|---|---|---|---|']
    for name, n, d in LENGTH:
        lines.append('| %s | %d | %.2f | %.2f | %.2f | %.2f |'
                     % (name, n, d['BERT-CRF'], d['BERT-部首-CRF'], d['本文'], d['GlobalPointer']))

    lines += ['', '# 表：主结果（三个随机种子）', '',
              '| 模型 | seed 123 | seed 456 | seed 789 | 均值±标准差 |', '|---|---|---|---|---|']
    for name, a, b, c, m, s in MAIN:
        star = '**%s**' % name if name == '本文方法' else name
        lines.append('| %s | %.2f | %.2f | %.2f | %.2f±%.2f |' % (star, a, b, c, m, s))

    lines += ['', '# 表：配对比较', '',
              '| 对比 | 均值差 | 95% CI | p | 同号种子 |', '|---|---|---|---|---|']
    for name, d, lo, hi, p, sign in PAIRED:
        lines.append('| %s | %+.2f | [%+.2f, %+.2f] | %.3f | %s |' % (name, d, lo, hi, p, sign))

    lines += ['', '# 表：按实体类型', '',
              '| 类型 | 实体数 | BERT-CRF | 部首 | 本文 | GlobalPointer | 本文−基线 | 同号 |',
              '|---|---|---|---|---|---|---|---|']
    for name, n, d, delta, sign in TYPE:
        lines.append('| %s | %d | %.2f | %.2f | %.2f | %.2f | %+.2f | %s |'
                     % (name, n, d['BERT-CRF'], d['BERT-部首-CRF'], d['本文'],
                        d['GlobalPointer'], delta, sign))

    lines += ['', '# 表：跨解码器检验', '',
              '| 框架 | 融合前 | 融合后 | 差值 | 同号种子 |', '|---|---|---|---|---|']
    for name, b, bs, a, asd, diff in CROSS:
        lines.append('| %s | %.2f±%.2f | %.2f±%.2f | %s | %s |'
                      % (name.replace('\n', ' '), b, bs, a, asd, diff,
                         '3/3' if '3/3' in diff else '1/3'))

    lines += ['', '# 表：门控 − 归一化拼接 的分层差值', '',
              '| 分层 | 实体数 | Δ 均值 | 同号 |', '|---|---|---|---|']
    for name, n, d, sign in CONCAT_DELTA:
        lines.append('| %s | %d | %+.2f | %s |' % (name, n, d, sign))

    path = os.path.join(out, 'tables.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('  已保存 %s' % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=r'paper\figs')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print('生成图：')
    fig_arch(args.out)
    fig_rarity(args.out)
    fig_struct(args.out)
    fig_length(args.out)
    fig_ablation(args.out)
    fig_cross(args.out)
    fig_generalization(args.out)
    print('生成表：')
    write_tables(args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
