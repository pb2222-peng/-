# -*- coding: utf-8 -*-
"""一键收尾：评估给定主干组合 → 选 λ → 生成提交 → 保存作图所需矩阵。

用法: python -I finalize.py out.csv tag1 tag2 ...
（不带参数时只评估不写文件）
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neighbors import kneighbors_graph
from common import load_all, macro_f1, per_class_f1

X, y, _, Xte, idte = load_all()
SPLITS = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=1).split(X, y))
LAMS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4)


def laplacian(F, k=10):
    A = kneighbors_graph(F, k, mode='connectivity', include_self=False).toarray()
    A = 0.5 * (A + A.T)
    d = A.sum(1)
    Dm = np.diag(1 / np.sqrt(d + 1e-9))
    return Dm @ (np.diag(d) - A) @ Dm


def fit_members(tags):
    """返回每个主干的 (标准化器, LR, LDA)。"""
    out = {}
    for t in tags:
        F = np.load('cache/%s_train.npy' % t)
        sc = StandardScaler().fit(F)
        Z = sc.transform(F)
        out[t] = (sc,
                  LogisticRegression(max_iter=5000, class_weight='balanced', C=1).fit(Z, y),
                  LDA(solver='lsqr', shrinkage='auto').fit(Z, y))
    return out


def main():
    args = sys.argv[1:]
    out_csv = args[0] if args and args[0].endswith('.csv') else None
    tags = [a for a in args if not a.endswith('.csv')]
    if not tags:
        print('usage: finalize.py [out.csv] tag1 tag2 ...'); return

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
    L = laplacian(np.hstack([normalize(C[t]) for t in tags]))
    logp = np.log(np.clip(Po, 1e-9, None))
    sm = {lam: macro_f1(y, (logp - lam * (L @ logp)).argmax(1)) for lam in LAMS}
    best = max(sm, key=sm.get)

    print('主干预数 %d' % len(tags))
    print('逐折 %.4f   OOF %.4f' % (np.mean(per), macro_f1(y, Po.argmax(1))))
    print('平滑:', ' '.join('%.2f:%.4f' % (k, v) for k, v in sm.items()))
    print('最优 λ=%.2f → %.4f' % (best, sm[best]))

    pr = (logp - best * (L @ logp)).argmax(1)
    print('逐类 F1', ' '.join('%.2f' % v for v in per_class_f1(y, pr)))
    cm = np.zeros((10, 10), int)
    for a, b in zip(y, pr):
        cm[a, b] += 1
    print('准确率 %.4f' % (pr == y).mean())

    if out_csv:
        mem = fit_members(tags)
        probs = []
        for t in tags:
            sc, lr, lda = mem[t]
            Fte = sc.transform(np.load('cache/%s_test.npy' % t))
            probs += [lr.predict_proba(Fte), lda.predict_proba(Fte)]
        Pte = np.mean(probs, axis=0)
        Fte_all = np.hstack([normalize(sc.transform(np.load('cache/%s_test.npy' % t)))
                             for t, (sc, _, _) in mem.items()])
        Lte = laplacian(Fte_all)
        logp_te = np.log(np.clip(Pte, 1e-9, None))
        pred = (logp_te - best * (Lte @ logp_te)).argmax(1)
        pd.DataFrame({'image_id': idte, 'label': pred.astype(int)}).to_csv(out_csv, index=False)
        np.save('cache/cm_final3.npy', cm)
        np.save('cache/prob_final3.npy',
                np.exp((logp - best * (L @ logp)) - (logp - best * (L @ logp)).max(1, keepdims=True)))
        json.dump({'tags': tags, 'perfold': float(np.mean(per)), 'oof': macro_f1(y, Po.argmax(1)),
                   'lam': best, 'smoothed': sm[best],
                   'dist': np.bincount(pred, minlength=10).tolist()},
                  open('results_final.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('预测分布', np.bincount(pred, minlength=10).tolist(), '->', out_csv)


if __name__ == '__main__':
    main()
