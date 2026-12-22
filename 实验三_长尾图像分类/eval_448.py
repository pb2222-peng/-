# -*- coding: utf-8 -*-
"""448 各主干 / 组合的评估（逐折 + OOF + 转导平滑）。

用法: python -I eval_448.py tag1 tag2 ...
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import kneighbors_graph
from common import load_all, macro_f1, per_class_f1

X, y, _, _, _ = load_all()
SPLITS = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1).split(X, y))


def run(tags, lam_grid=(0.15, 0.25, 0.4)):
    C = {t: StandardScaler().fit_transform(np.load('cache/%s_train.npy' % t)) for t in tags}
    P = np.zeros((len(y), 10)); n = np.zeros(len(y)); per = []
    for tr, va in SPLITS:
        acc = np.zeros((len(va), 10))
        for t in tags:
            F = C[t]
            acc += 0.5 * (LogisticRegression(max_iter=5000, class_weight='balanced', C=1)
                          .fit(F[tr], y[tr]).predict_proba(F[va])
                          + LDA(solver='lsqr', shrinkage='auto')
                          .fit(F[tr], y[tr]).predict_proba(F[va]))
        acc /= len(tags)
        per.append(macro_f1(y[va], acc.argmax(1)))
        P[va] += acc; n[va] += 1
    Po = P / n[:, None]
    F = np.hstack([normalize(C[t]) for t in tags])
    A = kneighbors_graph(F, 10, mode='connectivity', include_self=False).toarray()
    A = 0.5 * (A + A.T)
    d = A.sum(1); Dm = np.diag(1 / np.sqrt(d + 1e-9)); L = Dm @ (np.diag(d) - A) @ Dm
    logp = np.log(np.clip(Po, 1e-9, None))
    sm = {lam: macro_f1(y, (logp - lam * (L @ logp)).argmax(1)) for lam in lam_grid}
    return float(np.mean(per)), macro_f1(y, Po.argmax(1)), sm, Po, L


if __name__ == '__main__':
    tags = sys.argv[1:]
    pf, oof, sm, Po, L = run(tags)
    best_lam = max(sm, key=sm.get)
    print('%-44s 逐折 %.4f  OOF %.4f  平滑 λ=%.2f → %.4f'
          % ('+'.join(tags), pf, oof, best_lam, sm[best_lam]))
    print('   λ grid', ' '.join('%.2f:%.3f' % (k, v) for k, v in sm.items()))
    logp = np.log(np.clip(Po, 1e-9, None))
    pr = (logp - best_lam * (L @ logp)).argmax(1)
    print('   逐类', ' '.join('%.2f' % v for v in per_class_f1(y, pr)))
