# -*- coding: utf-8 -*-
"""实验四主模型：多尺度 EWMA 特征 + HGB，逐 horizon。"""
import os, sys, time, json, pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
TAUS = (1, 2, 4, 8, 16, 24, 48, 72, 96, 144)


def ewma_table(X, taus=TAUS):
    N, T, C = X.shape
    out = np.zeros((T, N, C * len(taus)), dtype=np.float32)
    for ti, tau in enumerate(taus):
        w = 1.0 / tau
        e = np.zeros((N, C), dtype=np.float32)
        for t in range(T):
            e = (1 - w) * e + w * X[:, t, :]
            out[t, :, ti * C:(ti + 1) * C] = e
    return out


def build_features(X):
    E = ewma_table(X)
    g = np.concatenate([X.mean(1), X.std(1), X[:, :72].mean(1), X[:, 72:].mean(1),
                        X[:, 72:120].mean(1), X[:, -1], X.min(1), X.max(1)], 1)

    def get(j):
        t = 72 + j
        es = [E[t][:, i * 6:(i + 1) * 6] for i in range(len(TAUS))]
        diffs = [es[i] - es[i + 1] for i in range(len(es) - 1)]
        return np.concatenate([E[t], X[:, t, :], g] + diffs +
                              [X[:, t, :] ** 2, X[:, t, 0:1] * X[:, t, 1:2],
                               X[:, t, 0:1] * X[:, t, 5:6]], 1)
    return get


PARAMS = dict(max_iter=600, learning_rate=0.04, random_state=0)


def fit_all(Ytr, get, tr, params=None):
    params = params or PARAMS
    models = []
    for j in range(96):
        A = get(j)
        m = HistGradientBoostingRegressor(**params).fit(A[tr], Ytr[tr, j])
        models.append(m)
    return models


def predict(models, get, n):
    P = np.zeros((n, 96), dtype=np.float32)
    for j in range(96):
        P[:, j] = models[j].predict(get(j))
    return P


if __name__ == '__main__':
    X = np.load(os.path.join(DATA, 'train_x.npy'))
    Y = np.load(os.path.join(DATA, 'train_y.npy'))
    N = len(Y)
    rng = np.random.default_rng(0)
    idx = rng.permutation(N)
    tr, va = idx[:11000], idx[11000:]
    get = build_features(X)
    t0 = time.time()
    models = fit_all(Y, get, tr)
    print('fit %.0fs' % (time.time() - t0), flush=True)
    P = predict(models, get, N)
    mae = float(np.mean(np.abs(P[va] - Y[va])))
    print('验证 MAE %.4f' % mae)
    np.save('val_pred_v2.npy', P[va]); np.save('val_idx.npy', va)
    # 平滑后处理
    for k in [(0.25, 0.5, 0.25), (0.15, 0.7, 0.15)]:
        for name, arr in [('raw', P[va])]:
            S = arr.copy()
            S[:, 1:-1] = k[0] * arr[:, :-2] + k[1] * arr[:, 1:-1] + k[2] * arr[:, 2:]
            print('平滑 %s → MAE %.4f' % (name, np.mean(np.abs(S - Y[va]))))
    print('用时 %.0fs' % (time.time() - t0))
