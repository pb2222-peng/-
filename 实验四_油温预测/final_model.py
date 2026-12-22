# -*- coding: utf-8 -*-
"""实验四最终模型：多尺度 EWMA 特征 + 锁存模式 + HGB×3种子集成 + 平滑。

用法: python -I final_model.py val   # 验证集评估
      python -I final_model.py full  # 全量训练并生成提交
"""
import os, sys, time, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')
TAUS = (1, 2, 4, 8, 16, 24, 48, 72, 96, 144)
SEEDS = (0, 1, 2)
KERNEL = (0.1, 0.2, 0.4, 0.2, 0.1)


def latching(v5):
    m = np.zeros_like(v5); cur = v5[:, 0].copy()
    for t in range(v5.shape[1]):
        cur = np.where(v5[:, t] != 0, v5[:, t], cur)
        m[:, t] = cur
    return m


def make_features(X):
    N, T, C = X.shape
    E = np.zeros((T, N, C * len(TAUS)), dtype=np.float32)
    for ti, tau in enumerate(TAUS):
        w = 1.0 / tau
        e = np.zeros((N, C), dtype=np.float32)
        for t in range(T):
            e = (1 - w) * e + w * X[:, t, :]
            E[t, :, ti * C:(ti + 1) * C] = e
    g = np.concatenate([X.mean(1), X.std(1), X[:, :72].mean(1), X[:, 72:].mean(1),
                        X[:, 72:120].mean(1), X[:, -1], X.min(1), X.max(1)], 1)
    mode = latching(X[:, :, 4])

    def get(j):
        t = 72 + j
        es = [E[t][:, i * 6:(i + 1) * 6] for i in range(len(TAUS))]
        diffs = [es[i] - es[i + 1] for i in range(len(es) - 1)]
        return np.concatenate([
            E[t], X[:, t, :], g, mode[:, [t]], mode[:, [t]] * X[:, t, 0:1]] + diffs +
            [X[:, t, :] ** 2, X[:, t, 0:1] * X[:, t, 1:2], X[:, t, 0:1] * X[:, t, 5:6]], 1)
    return get


def smooth(P, k=KERNEL):
    S = P.copy(); h = len(k) // 2
    for i in range(h, P.shape[1] - h):
        S[:, i] = sum(k[j] * P[:, i - h + j] for j in range(len(k)))
    return S


def train_predict(Xtr, Ytr, Xte, get):
    """对每个 horizon 训练 SEEDS 个 HGB，返回 (测试预测, 训练集预测用于诊断)。"""
    nte = len(Xte)
    Pte = np.zeros((nte, 96), dtype=np.float32)
    for j in range(96):
        Atr, Ate = get(j, Xtr), get(j, Xte)
        acc = np.zeros(nte, dtype=np.float32)
        for sd in SEEDS:
            m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.04,
                                              random_state=sd, early_stopping=False).fit(Atr, Ytr[:, j])
            acc += m.predict(Ate)
        Pte[:, j] = acc / len(SEEDS)
        if j % 24 == 0:
            print('  horizon %2d done' % j, flush=True)
    return Pte


if __name__ == '__main__':
    mode = sys.argv[1]
    X = np.load(os.path.join(DATA, 'train_x.npy'))
    Y = np.load(os.path.join(DATA, 'train_y.npy'))
    N = len(Y)
    rng = np.random.default_rng(0)
    idx = rng.permutation(N)
    tr, va = idx[:11000], idx[11000:]

    if mode == 'val':
        Xtr, Ytr, Xva, Yva = X[tr], Y[tr], X[va], Y[va]
    else:
        Xtr, Ytr = X, Y
        Xva = Xva_t = np.load(os.path.join(DATA, 'test_x.npy'))
        Yva = None

    # 用子集单独构建特征器（避免把全量都塞进内存）
    def get_factory():
        cache = {}

        def get(j, Z):
            if j not in cache:
                cache[j] = make_features(Z)
            return cache[j](j)
        return get

    t0 = time.time()
    if mode == 'val':
        ftr, fva = make_features(Xtr), make_features(Xva)
        P = np.zeros((len(Xva), 96), dtype=np.float32)
        for j in range(96):
            Atr, Ava = ftr(j), fva(j)
            acc = np.zeros(len(Xva), dtype=np.float32)
            for sd in SEEDS:
                m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.04,
                                                  random_state=sd, early_stopping=False).fit(Atr, Ytr[:, j])
                acc += m.predict(Ava)
            P[:, j] = acc / len(SEEDS)
            if j % 24 == 0:
                print('horizon', j, 'done %.0fs' % (time.time() - t0), flush=True)
        mae = float(np.mean(np.abs(P - Yva)))
        ms = float(np.mean(np.abs(smooth(P) - Yva)))
        print('=== 验证 MAE %.4f ; 平滑后 %.4f ===' % (mae, ms))
        json.dump({'mae': mae, 'mae_smooth': ms}, open('val_final.json', 'w'))
        np.save('val_pred_final.npy', P)
    else:
        fte = make_features(Xva_t)
        ftr = make_features(Xtr)
        P = np.zeros((len(Xva_t), 96), dtype=np.float32)
        for j in range(96):
            Atr, Ate = ftr(j), fte(j)
            acc = np.zeros(len(Xva_t), dtype=np.float32)
            for sd in SEEDS:
                m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.04,
                                                  random_state=sd, early_stopping=False).fit(Atr, Ytr[:, j])
                acc += m.predict(Ate)
            P[:, j] = acc / len(SEEDS)
            if j % 24 == 0:
                print('horizon', j, 'done %.0fs' % (time.time() - t0), flush=True)
        P = smooth(P)
        sub = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
        cols = [c for c in sub.columns if c != 'sample_id']
        assert len(cols) == 96, cols[:5]
        sub[cols] = P
        out = os.path.join(HERE, '..', 'submission.csv')
        sub.to_csv(out, index=False, encoding='utf-8')
        print('wrote', out, sub.shape)
