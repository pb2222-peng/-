# -*- coding: utf-8 -*-
"""评估 seq2seq 模型：读 checkpoint，对验证集预测并输出统计。"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_seq2seq import Seq2Seq

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


def load_model(fname):
    ck = torch.load(fname, weights_only=False)
    m = Seq2Seq(ck['hid'])
    m.load_state_dict(ck['state'])
    m.eval()
    return m, ck


@torch.no_grad()
def predict(m, ck, X):
    xn = torch.tensor((X - ck['mu']) / ck['sd_'], dtype=torch.float32)
    return m(xn).numpy() * ck['ys'] + ck['ym']


if __name__ == '__main__':
    names = sys.argv[1:] or ['seq2seq_s0.pt']
    X = np.load(os.path.join(DATA, 'train_x.npy'))
    Y = np.load(os.path.join(DATA, 'train_y.npy'))
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X)); va = idx[11000:]
    Ps = []
    for n in names:
        m, ck = load_model(os.path.join(HERE, n))
        p = predict(m, ck, X[va]); Ps.append(p)
        e = np.abs(p - Y[va])
        print('%-16s MAE %.4f  逐日 %s' % (n, e.mean(),
              [round(float(e[:, i * 24:(i + 1) * 24].mean()), 3) for i in range(4)]))
        print('   逐 horizon(每12) %s' % e.mean(0)[::12].round(3))
    if len(Ps) > 1:
        P = np.mean(Ps, 0)
        print('集成 %d 个: %.4f' % (len(Ps), np.abs(P - Y[va]).mean()))
        np.save('val_pred_seq2seq_ens.npy', P)
    else:
        np.save('val_pred_seq2seq_s0.npy', Ps[0])
