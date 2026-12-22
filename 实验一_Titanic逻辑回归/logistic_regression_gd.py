# -*- coding: utf-8 -*-
"""
逻辑回归（Logistic Regression）+ 三种梯度下降的从零实现
=====================================================

模型
----
    z = X w + b ,   p = sigma(z) = 1 / (1 + exp(-z))
    目标函数（对数损失 + L2 正则）：
        J(w, b) = -(1/n) * sum_i [ y_i log p_i + (1-y_i) log(1-p_i) ]
                  + (lambda/2) * ||w||^2
    （截距 b 不做正则化）
    梯度：
        dJ/dw = (1/n) * X^T (p - y) + lambda * w
        dJ/db = (1/n) * sum_i (p_i - y_i)

三种梯度下降
------------
    BGD       批量梯度下降：每次参数更新都用全部 n 个样本
    SGD       随机梯度下降：每次参数更新只用 1 个样本
    小批量      mini-batch GD：每次参数更新用 B 个样本

为了公平地展示「损失值随时间下降」，本实现同时记录三种横轴：
    1) 迭代轮数 epoch          —— 训练集完整遍历一遍记 1 轮
    2) 参数更新次数 #updates   —— 真正执行梯度步的次数
    3) 墙钟时间 seconds        —— 实际耗时
并在每个采样点用「全量训练集」重新计算损失，使三条曲线可直接比较。
"""
from __future__ import annotations

import time

import numpy as np


def _sigmoid(z):
    """数值稳定的 sigmoid。"""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def binary_cross_entropy(y, p):
    """平均对数损失（不含正则项）。"""
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class LogisticRegressionGD:
    """
    参数
    ----
    mode : {'bgd', 'sgd', 'minibatch'}
    lr : 初始学习率
    epochs : 训练轮数（1 轮 = 完整遍历一次训练集）
    batch_size : 小批量大小（仅 mode='minibatch' 使用）
    l2 : L2 正则强度 lambda
    lr_decay : 学习率衰减系数，lr_t = lr / (1 + lr_decay * t)，t 为更新次数
    standardize : 是否对特征做 z-score 标准化（强烈建议开启）
    seed : 随机种子
    n_eval_points : 损失曲线上最多采样多少个点
    """

    def __init__(self, mode='bgd', lr=0.1, epochs=100, batch_size=32, l2=0.0,
                 lr_decay=0.0, standardize=True, seed=0, n_eval_points=200):
        assert mode in ('bgd', 'sgd', 'minibatch')
        self.mode = mode
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.lr_decay = lr_decay
        self.standardize = standardize
        self.seed = seed
        self.n_eval_points = n_eval_points

    # ------------------------------------------------------------------
    def _batch_plan(self, n):
        if self.mode == 'bgd':
            return n
        if self.mode == 'sgd':
            return 1
        return max(1, int(self.batch_size))

    def _loss(self, X, y, w, b):
        z = X @ w + b
        loss = binary_cross_entropy(y, _sigmoid(z))
        if self.l2:
            loss += 0.5 * self.l2 * float(w @ w)
        return loss

    # ------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape

        if self.standardize:
            self.mu_ = X.mean(axis=0)
            self.sigma_ = X.std(axis=0)
            self.sigma_[self.sigma_ < 1e-12] = 1.0
            Xs = (X - self.mu_) / self.sigma_
            Xv = ((np.asarray(X_val, dtype=float) - self.mu_) / self.sigma_
                  if X_val is not None else None)
        else:
            self.mu_ = np.zeros(d)
            self.sigma_ = np.ones(d)
            Xs = X
            Xv = np.asarray(X_val, dtype=float) if X_val is not None else None

        rng = np.random.default_rng(self.seed)
        w = np.zeros(d)
        b = 0.0

        B = self._batch_plan(n)
        upd_per_epoch = int(np.ceil(n / B))
        total_upd = upd_per_epoch * self.epochs
        eval_every = max(1, total_upd // self.n_eval_points)

        # 记录：全量损失曲线（可跨方法比较）
        self.curve_ = {k: [] for k in ('step', 'epoch', 'loss', 'val_loss', 'seconds')}
        # 记录：每次参数更新的批次损失（原始噪声曲线）
        self.raw_step_, self.raw_loss_ = [], []
        t0 = time.perf_counter()

        def snapshot(step, epoch):
            self.curve_['step'].append(step)
            self.curve_['epoch'].append(epoch)
            self.curve_['loss'].append(self._loss(Xs, y, w, b))
            self.curve_['val_loss'].append(
                self._loss(Xv, np.asarray(y_val, dtype=float).ravel(), w, b)
                if Xv is not None else np.nan)
            self.curve_['seconds'].append(time.perf_counter() - t0)

        step = 0
        snapshot(step, 0)                       # 初始点
        for ep in range(1, self.epochs + 1):
            order = rng.permutation(n)
            for start in range(0, n, B):
                idx = order[start:start + B]
                Xi, yi = Xs[idx], y[idx]
                m = len(idx)
                p = _sigmoid(Xi @ w + b)
                err = p - yi
                lr_t = self.lr / (1.0 + self.lr_decay * step)
                grad_w = Xi.T @ err / m + self.l2 * w
                grad_b = float(err.mean())
                w -= lr_t * grad_w
                b -= lr_t * grad_b

                step += 1
                self.raw_step_.append(step)
                self.raw_loss_.append(self._loss(Xi, yi, w, b))
                if step % eval_every == 0 or step == total_upd:
                    snapshot(step, ep)

            if verbose and (ep % max(1, self.epochs // 10) == 0):
                print('  epoch %4d  loss=%.5f' % (ep, self.curve_['loss'][-1]))

        self.coef_ = w / self.sigma_
        self.intercept_ = b - float(self.mu_ @ self.coef_)
        self.w_, self.b_ = w, b
        self.n_updates_ = step
        self.fit_seconds_ = time.perf_counter() - t0
        self._std = self.standardize
        return self

    # ------------------------------------------------------------------
    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        if self._std:
            X = (X - self.mu_) / self.sigma_
        return X @ self.w_ + self.b_

    def predict_proba(self, X):
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))
