# -*- coding: utf-8 -*-
"""通用提交生成：给定若干个特征标签，各自训练 LR 与 LDA，概率等权平均。

用法: python -I make_submission3.py out.csv tag1 tag2 ...
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from common import load_all

out = sys.argv[1]
tags = sys.argv[2:]
X, y, _, Xte, idte = load_all()

probs = []
for tag in tags:
    Ftr = np.load('cache/%s_train.npy' % tag)
    Fte = np.load('cache/%s_test.npy' % tag)
    sc = StandardScaler().fit(Ftr)
    Ztr, Zte = sc.transform(Ftr), sc.transform(Fte)
    for kind in ['LR', 'LDA']:
        clf = (LogisticRegression(max_iter=5000, class_weight='balanced', C=1)
               if kind == 'LR' else LDA(solver='lsqr', shrinkage='auto'))
        p = clf.fit(Ztr, y).predict_proba(Zte)
        probs.append(p)
        np.save('cache/prod_%s_%s.npy' % (tag, kind), p)
    print('done', tag, Ftr.shape, flush=True)

pred = np.mean(probs, axis=0).argmax(1)
pd.DataFrame({'image_id': idte, 'label': pred.astype(int)}).to_csv(out, index=False)
print('members', len(probs))
print('预测分布', np.bincount(pred, minlength=10))
print('wrote', out)
