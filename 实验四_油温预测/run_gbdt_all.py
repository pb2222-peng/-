# -*- coding: utf-8 -*-
"""训练全部 96 个 horizon 的 HGB，输出验证 MAE 与提交文件。"""
import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import HistGradientBoostingRegressor
from train_gbdt import Featurizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


def main():
    X = np.load(os.path.join(DATA, 'train_x.npy'))
    Y = np.load(os.path.join(DATA, 'train_y.npy'))
    N = len(Y)
    rng = np.random.default_rng(0)
    idx = rng.permutation(N)
    ntr = 11000
    tr, va = idx[:ntr], idx[ntr:]

    t0 = time.time()
    F = Featurizer(X)
    print('featurized %.0fs' % (time.time() - t0), flush=True)
    maes = []
    for j in range(96):
        A = F.get(j)
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0).fit(A[tr], Y[tr, j])
        p = m.predict(A[va])
        maes.append(float(np.mean(np.abs(p - Y[va, j]))))
        if j % 12 == 0:
            print('j=%2d  val MAE %.4f  (累计 %.0fs)' % (j, maes[-1], time.time() - t0), flush=True)
    print('=== 全部 96 个 horizon 验证 MAE 均值 %.4f ===' % np.mean(maes))
    print('分 horizon: ', np.round(maes[::12], 3))
    json.dump({'mae_by_h': maes, 'mean': float(np.mean(maes))}, open('val_gbdt.json', 'w'))


if __name__ == '__main__':
    main()
