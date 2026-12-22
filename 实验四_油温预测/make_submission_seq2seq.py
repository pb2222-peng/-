# -*- coding: utf-8 -*-
"""用 seq2seq 模型（可多个 checkpoint 平均）生成提交文件。"""
import os, sys
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_seq2seq import Seq2Seq

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


@torch.no_grad()
def pred(cf, X):
    ck = torch.load(cf, weights_only=False)
    m = Seq2Seq(ck['hid']); m.load_state_dict(ck['state']); m.eval()
    xn = torch.tensor((X - ck['mu']) / ck['sd_'], dtype=torch.float32)
    return m(xn).numpy() * ck['ys'] + ck['ym']


if __name__ == '__main__':
    out = sys.argv[1]
    names = sys.argv[2:]
    Xt = np.load(os.path.join(DATA, 'test_x.npy'))
    Ps = [pred(os.path.join(HERE, n), Xt) for n in names]
    P = np.mean(Ps, axis=0)
    sub = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
    cols = [c for c in sub.columns if c != 'sample_id']
    assert len(cols) == 96
    sub[cols] = P
    sub.to_csv(out, index=False, encoding='utf-8')
    print('wrote', out, sub.shape, 'models', len(names))
    print('预测值 min %.2f max %.2f mean %.2f std %.2f' % (P.min(), P.max(), P.mean(), P.std()))
