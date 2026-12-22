# -*- coding: utf-8 -*-
"""转导式后处理：在测试集上构建 kNN 图，对 log 概率做一步拉普拉斯平滑。

用法: python -I postprocess_transductive.py out.csv [k] [lam]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.neighbors import kneighbors_graph
from common import load_all

out = sys.argv[1] if len(sys.argv) > 1 else 'submission_transductive.csv'
K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LAM = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
TAGS = os.environ.get('PP_TAGS', 'dinov2s448,eva02b448').split(',')

X, y, _, Xte, idte = load_all()

# 1) 集成的测试集概率（make_submission3.py 已保存各成员）
probs = [np.load('cache/prod_%s_%s.npy' % (t, k)) for t in TAGS for k in ('LR', 'LDA')]
P = np.mean(probs, axis=0)
print('成员数', len(probs), '集成 argmax 预测分布', np.bincount(P.argmax(1), minlength=10))

# 2) 拉普拉斯平滑（只在测试集内部，属于转导式推理）
F = np.hstack([StandardScaler().fit_transform(np.load('cache/%s_test.npy' % t)) for t in TAGS])
F = normalize(F)
A = kneighbors_graph(F, K, mode='connectivity', include_self=False).toarray()
A = 0.5 * (A + A.T)
d = A.sum(1)
Dm = np.diag(1.0 / np.sqrt(d + 1e-9))
L = Dm @ (np.diag(d) - A) @ Dm

logp = np.log(np.clip(P, 1e-9, None))
Z = logp - LAM * (L @ logp)
pred = Z.argmax(1)

pd.DataFrame({'image_id': idte, 'label': pred.astype(int)}).to_csv(out, index=False)
print('平滑后预测分布', np.bincount(pred, minlength=10))
print('与平滑前一致的样本数 %d / %d' % (int((pred == P.argmax(1)).sum()), len(pred)))
print('wrote', out)
