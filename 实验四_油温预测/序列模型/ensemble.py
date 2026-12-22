# -*- coding: utf-8 -*-
"""集成评估与提交：统一加载旧版 seq2seq checkpoint 与新版 nm checkpoint。"""
import os, sys, json, glob
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
ROOT = os.path.dirname(WORK)
DATA = os.path.join(ROOT, 'data')
sys.path.insert(0, HERE)
sys.path.insert(0, WORK)
from common import Seq2Seq as NewSeq2Seq, add_features, add_features2, make_split
from train_seq2seq import Seq2Seq as OldSeq2Seq

CACHE = os.path.join(HERE, 'predcache')
os.makedirs(CACHE, exist_ok=True)


def _norm_key(name):
    return name.replace('.pt', '').replace(os.sep, '_')


@torch.no_grad()
def predict_ckpt(path, X):
    """返回 (N,96) 预测（原尺度）。"""
    ck = torch.load(path, weights_only=False, map_location='cpu')
    if 'n_in' in ck:  # 新版
        if ck.get('feat', True):
            Z = add_features2(X) if ck.get('featv', 1) == 2 else add_features(X)
        else:
            Z = X
        m = NewSeq2Seq(ck['n_in'], ck['hid'], ck['layers'], shared=ck.get('shared', False))
        m.load_state_dict(ck['state']); m.eval()
        mu, sd_ = ck['mu'], ck['sd_']
        xt = torch.tensor((Z - mu) / sd_, dtype=torch.float32)
        p = []
        for i in range(0, len(xt), 1024):
            p.append(m(xt[i:i + 1024]).numpy())
        p = np.concatenate(p, 0)
    else:  # 旧版 seq2seq_s*.pt
        m = OldSeq2Seq(ck['hid']); m.load_state_dict(ck['state']); m.eval()
        xt = torch.tensor((X - ck['mu']) / ck['sd_'], dtype=torch.float32)
        p = []
        for i in range(0, len(xt), 1024):
            p.append(m(xt[i:i + 1024]).numpy())
        p = np.concatenate(p, 0)
    return p * ck['ys'] + ck['ym']


def val_pred(path, Xv, Yv):
    cf = os.path.join(CACHE, _norm_key(os.path.basename(path)) + '_val.npy')
    if os.path.exists(cf):
        p = np.load(cf)
        if len(p) == len(Xv):
            return p
    p = predict_ckpt(path, Xv).astype(np.float32)
    np.save(cf, p)
    return p


def test_pred(path, Xt):
    cf = os.path.join(CACHE, _norm_key(os.path.basename(path)) + '_test.npy')
    if os.path.exists(cf):
        p = np.load(cf)
        if len(p) == len(Xt):
            return p
    p = predict_ckpt(path, Xt).astype(np.float32)
    np.save(cf, p)
    return p


def optimize_weights(Ps, Yv, n_iter=25):
    """贪心前向选择（带替换）最小化 MAE。返回 weights 数组 (整数次数/总次数)。"""
    K = len(Ps)
    sel = []
    best = 1e9
    for it in range(n_iter):
        cand = []
        for k in range(K):
            P = np.mean([Ps[j] for j in sel + [k]], axis=0)
            cand.append(float(np.abs(P - Yv).mean()))
        k = int(np.argmin(cand))
        if cand[k] >= best - 1e-5:
            break
        sel.append(k); best = cand[k]
        print('  iter %2d add %d -> %.4f' % (it, k, best), flush=True)
    w = np.bincount(sel, minlength=K).astype(np.float64)
    return w / w.sum(), best


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'eval'
    if mode == 'eval':
        names = sys.argv[2:]
        paths = []
        for n in names:
            if os.path.exists(n):
                paths.append(os.path.abspath(n))
            elif os.path.exists(os.path.join(HERE, 'ck', n)):
                paths.append(os.path.join(HERE, 'ck', n))
            elif os.path.exists(os.path.join(WORK, n)):
                paths.append(os.path.join(WORK, n))
            else:
                raise FileNotFoundError(n)
        X = np.load(os.path.join(DATA, 'train_x.npy'))
        Y = np.load(os.path.join(DATA, 'train_y.npy'))
        tr, va = make_split(len(X))
        Xv, Yv = X[va], Y[va]
        Ps = []
        for p in paths:
            pv = val_pred(p, Xv, Yv)
            Ps.append(pv)
            print('%-28s val MAE %.4f' % (os.path.basename(p), np.abs(pv - Yv).mean()), flush=True)
        if len(Ps) > 1:
            print('equal avg %.4f' % np.abs(np.mean(Ps, 0) - Yv).mean())
            w, best = optimize_weights(Ps, Yv)
            print('greedy weights', dict((os.path.basename(p), round(float(w[i]), 3)) for i, p in enumerate(paths) if w[i] > 0))
            print('greedy val MAE %.4f' % best)
            json.dump({'paths': paths, 'weights': w.tolist(), 'val_mae': best},
                      open(os.path.join(HERE, 'ens_best.json'), 'w'), ensure_ascii=False, indent=1)
            Pv = np.tensordot(w, np.array(Ps), axes=(0, 0))
            np.save(os.path.join(HERE, 'val_ens.npy'), Pv.astype(np.float32))
            np.save(os.path.join(HERE, 'val_ens_y.npy'), Yv.astype(np.float32))
    elif mode == 'submit':
        import pandas as pd
        wj = json.load(open(os.path.join(HERE, 'ens_best.json')))
        paths, w = wj['paths'], np.array(wj['weights'])
        Xt = np.load(os.path.join(DATA, 'test_x.npy'))
        P = np.zeros((len(Xt), 96), dtype=np.float64)
        for p, wi in zip(paths, w):
            if wi > 0:
                P += wi * test_pred(p, Xt)
        sub = pd.read_csv(os.path.join(DATA, 'sample_submission.csv'))
        cols = [c for c in sub.columns if c != 'sample_id']
        assert len(sub) == 3389 and len(cols) == 96
        sub[cols] = P
        out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'submission.csv')
        sub.to_csv(out, index=False, encoding='utf-8')
        print('wrote', out, sub.shape, 'val_mae(ensemble)=%.4f' % wj['val_mae'])
        print('pred stats min %.2f max %.2f mean %.2f std %.2f finite %s' % (
            P.min(), P.max(), P.mean(), P.std(), np.isfinite(P).all()))
