# -*- coding: utf-8 -*-
"""公共工具：读数据、交叉验证评估、指标。"""
import os
import numpy as np
import pandas as pd
from PIL import Image

SP = r"D:\彭博\学习\数据分析方法\第三次作业\student_package"
WORK = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(WORK, 'cache')
os.makedirs(CACHE, exist_ok=True)

CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']


def load_split(split):
    """读入 train / test 的原始像素，返回 (X uint8 [N,32,32,3], y or None, ids)。"""
    csv = os.path.join(SP, 'train.csv' if split == 'train' else 'sample_submission.csv')
    df = pd.read_csv(csv)
    arr = np.zeros((len(df), 32, 32, 3), dtype=np.uint8)
    for i, iid in enumerate(df.image_id):
        p = os.path.join(SP, split, iid + '.png')
        arr[i] = np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8)
    y = df.label.to_numpy() if split == 'train' else None
    return arr, y, df.image_id.to_numpy()


def load_all():
    Xtr, ytr, idtr = load_split('train')
    Xte, _, idte = load_split('test')
    return Xtr, ytr, idtr, Xte, idte


def macro_f1(y_true, y_pred, n_classes=10):
    """与赛题一致：10 类 F1 的平均。"""
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def per_class_f1(y_true, y_pred, n_classes=10):
    out = []
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        out.append(0.0 if denom == 0 else 2 * tp / denom)
    return out


def balanced_prior(y):
    """训练集类别比例。"""
    return np.bincount(y, minlength=10) / len(y)


def match_prior(proba, prior):
    """把预测分布在全体上调整到给定先验（简单迭代比例校正）。

    用于 Macro-F1：测试集与训练集同分布，因此让预测的类别分布也贴近训练先验，
    可以避免长尾模型几乎不预测少数类。
    """
    proba = np.asarray(proba, dtype=float)
    w = np.ones(proba.shape[1])
    for _ in range(200):
        adj = proba * w
        pred = adj.argmax(1)
        cur = np.bincount(pred, minlength=proba.shape[1]) / len(pred)
        w *= (prior + 1e-6) / (cur + 1e-6)
        w /= w.mean()
    return (proba * w).argmax(1)
