# -*- coding: utf-8 -*-
"""实验四：多尺度 EWMA 特征 + 梯度提升，逐 horizon 建模。"""
import os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
TAUS = (2, 4, 8, 16, 32, 64, 96)


def ewma_table(X, taus=TAUS):
    """对每个通道、每个 tau 计算 EWMA 全序列，返回 (T, N, 6*len(taus))。"""
    N, T, C = X.shape
    out = np.zeros((T, N, C * len(taus)), dtype=np.float32)
    for ti, tau in enumerate(taus):
        w = 1.0 / tau
        e = np.zeros((N, C), dtype=np.float32)
        for t in range(T):
            e = (1 - w) * e + w * X[:, t, :]
            out[t, :, ti * C:(ti + 1) * C] = e
    return out


class Featurizer:
    """给定 EWMA 表，为 horizon j 拼接时刻 72+j 的特征。"""

    def __init__(self, X):
        self.raw = X
        self.E = ewma_table(X)                    # (168, N, 42)
        # 全局统计（与 horizon 无关）
        self.gstat = np.concatenate([
            X.mean(1), X.std(1), X[:, :72].mean(1), X[:, 72:].mean(1),
            X[:, 72:120].mean(1), X[:, -1], X.min(1), X.max(1)], 1)

    def get(self, j):
        t = 72 + j
        return np.concatenate([self.E[t], self.raw[:, t, :], self.gstat], 1)


if __name__ == '__main__':
    X = np.load(os.path.join(DATA, 'train_x.npy'))
    Y = np.load(os.path.join(DATA, 'train_y.npy'))
    N = len(Y)
    rng = np.random.default_rng(0)
    idx = rng.permutation(N)
    ntr = 11000
    tr, va = idx[:ntr], idx[ntr:]
    t0 = time.time()
    F = Featurizer(X)
    print('feature dim', F.get(0).shape, 'setup %.0fs' % (time.time() - t0), flush=True)
    maes = {}
    for j in [0, 12, 24, 47, 72, 95]:
        A = F.get(j)
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0).fit(A[tr], Y[tr, j])
        p = m.predict(A[va])
        maes[j] = float(np.mean(np.abs(p - Y[va, j])))
        print('j=%2d  HGB-EWMA 验证MAE %.4f' % (j, maes[j]), flush=True)
    print('用时 %.0fs' % (time.time() - t0))
