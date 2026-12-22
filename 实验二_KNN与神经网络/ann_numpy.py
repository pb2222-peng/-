# -*- coding: utf-8 -*-
"""
从零实现的前馈神经网络（不调用 MLPClassifier 等现成网络）
==========================================================

结构：输入 -> [隐层1 -> 隐层2] -> 1 个输出单元
激活：隐层 ReLU；输出层 Sigmoid
损失：二元交叉熵（Binary Cross-Entropy）
优化：mini-batch 随机梯度下降（SGD），每轮先打乱样本
初始化：He 初始化（适合 ReLU），固定随机种子保证可复现

本文件只依赖 numpy。
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    """数值稳定的 sigmoid：按 z 的符号分两支，避免 exp 溢出。"""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_with_logits(y, logits):
    """从 logits 直接计算二元交叉熵，避免先算 p 再取 log 造成的数值问题。
       loss = mean( log(1+exp(z)) - y*z )"""
    y = np.asarray(y, dtype=float).ravel()
    z = np.asarray(logits, dtype=float).ravel()
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


class MLP:
    """一个最小但完整的前馈网络实现：前向传播 + 反向传播 + SGD 更新。"""

    def __init__(self, hidden=(32, 16), lr=0.01, epochs=400, batch_size=32,
                 l2=0.0, seed=42):
        self.hidden = tuple(hidden)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.l2 = float(l2)
        self.seed = int(seed)
        # 训练结束后可读取
        self.history_ = {'epoch': [], 'loss': [], 'acc': []}
        self.diverged_at_ = None

    # ---------------- 参数初始化 ----------------
    def _init_params(self, n_in):
        rng = np.random.default_rng(self.seed)
        dims = [n_in] + list(self.hidden) + [1]
        Ws, bs = [], []
        for i in range(len(dims) - 1):
            fan_in = dims[i]
            std = np.sqrt(2.0 / fan_in)          # He 初始化
            Ws.append(rng.normal(0.0, std, size=(dims[i], dims[i + 1])))
            bs.append(np.zeros(dims[i + 1]))
        return Ws, bs

    # ---------------- 前向传播 ----------------
    @staticmethod
    def _forward(X, Ws, bs):
        acts, zs = [X], []
        a = X
        for i, (W, b) in enumerate(zip(Ws, bs)):
            z = a @ W + b
            zs.append(z)
            a = np.maximum(z, 0.0) if i < len(Ws) - 1 else sigmoid(z)
            acts.append(a)
        return acts, zs

    # ---------------- 训练 ----------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n = len(y)
        Ws, bs = self._init_params(X.shape[1])
        rng = np.random.default_rng(self.seed + 1)      # 打乱顺序用独立的随机流

        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                xb, yb = X[idx], y[idx]
                m = len(idx)

                acts, zs = self._forward(xb, Ws, bs)
                p = acts[-1].ravel()
                dz = ((p - yb) / m).reshape(-1, 1)

                # 反向传播
                for i in range(len(Ws) - 1, -1, -1):
                    dW = acts[i].T @ dz + self.l2 * Ws[i]
                    db = dz.sum(axis=0)
                    if i > 0:
                        da = dz @ Ws[i].T
                        dz = da * (zs[i - 1] > 0.0)      # ReLU 的导数
                    Ws[i] = Ws[i] - self.lr * dW
                    bs[i] = bs[i] - self.lr * db

            # 每个 epoch 结束后用全量训练集记录一次损失与准确率
            acts, zs = self._forward(X, Ws, bs)
            loss = bce_with_logits(y, zs[-1])
            pred = (acts[-1].ravel() >= 0.5).astype(int)
            acc = float(np.mean(pred == y))

            if not np.isfinite(loss):
                self.diverged_at_ = epoch
                break
            self.history_['epoch'].append(epoch)
            self.history_['loss'].append(loss)
            self.history_['acc'].append(acc)

        self.Ws_, self.bs_ = Ws, bs
        return self

    # ---------------- 预测 ----------------
    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        _, zs = self._forward(X, self.Ws_, self.bs_)
        return zs[-1].ravel()

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y, threshold=0.5):
        return float(np.mean(self.predict(X, threshold) == np.asarray(y).ravel()))
