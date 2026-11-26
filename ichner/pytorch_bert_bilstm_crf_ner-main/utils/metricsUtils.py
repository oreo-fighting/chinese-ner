# coding=utf-8
"""评价指标。

修复：原 `classification_report` 用 `print()` 输出，而训练全程用的是 logger，
所以日志文件里**根本查不到每个类型的 P/R/F1**，micro-F1 也只有 2 位小数
（`print('precision:{:.4f} ...')` 只走标准输出，重定向到日志时丢失）。
现在改成：返回报告字符串 + 同时给出 4 位小数的 micro 指标，由调用方统一写日志。
"""
from collections import OrderedDict

import numpy as np


def calculate_metric(gt, predict):
    """按 (实体文本, 起始位置) 精确匹配，统计 tp / fp / fn。"""
    tp, fp, fn = 0, 0, 0
    gt_set = set()
    for entity_gt in gt:
        gt_set.add((entity_gt[0], entity_gt[1]))
    pred_set = set()
    for entity_predict in predict:
        pred_set.add((entity_predict[0], entity_predict[1]))
    tp = len(gt_set & pred_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    return np.array([tp, fp, fn])


def get_p_r_f(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp != 0 else 0.0
    r = tp / (tp + fn) if tp + fn != 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r != 0 else 0.0
    return np.array([p, r, f1])


def micro_metrics(metrics_matrix):
    """metrics_matrix: [num_types, 3]，返回 (p, r, f1)。"""
    total = np.sum(metrics_matrix, axis=0)
    return get_p_r_f(total[0], total[1], total[2])


def per_type_metrics(metrics_matrix, id2label, total_count):
    result = OrderedDict()
    for label_id, label_matrix in enumerate(metrics_matrix):
        p, r, f1 = get_p_r_f(label_matrix[0], label_matrix[1], label_matrix[2])
        name = id2label[label_id]
        result[name] = {
            'p': round(float(p), 4),
            'r': round(float(r), 4),
            'f1': round(float(f1), 4),
            'support': int(total_count[label_id]),
            'tp': int(label_matrix[0]),
            'fp': int(label_matrix[1]),
            'fn': int(label_matrix[2]),
        }
    return result


def classification_report(metrics_matrix, label_list, id2label, total_count,
                          digits=4, suffix=False):
    """生成逐类型 + micro 的报告字符串（不打印，由调用方写日志）。"""
    name_width = max([len(label) for label in label_list] + [len('micro-f1')])
    width = max(name_width, digits)
    headers = ['precision', 'recall', 'f1-score', 'support']
    report = u'{:>{width}s} ' + u' {:>9}' * len(headers)
    report = report.format(u'', *headers, width=width) + u'\n\n'

    row_fmt = u'{:>{width}s} ' + u' {:>9.{digits}f}' * 3 + u' {:>9}\n'
    ps, rs, f1s, supports = [], [], [], []
    for label_id, label_matrix in enumerate(metrics_matrix):
        type_name = id2label[label_id]
        p, r, f1 = get_p_r_f(label_matrix[0], label_matrix[1], label_matrix[2])
        nb_true = total_count[label_id]
        report += row_fmt.format(type_name, p, r, f1, nb_true, width=width, digits=digits)
        ps.append(p)
        rs.append(r)
        f1s.append(f1)
        supports.append(nb_true)

    report += u'\n'
    p, r, f1 = micro_metrics(metrics_matrix)
    report += row_fmt.format('micro-f1', p, r, f1, np.sum(supports),
                             width=width, digits=digits)
    return report