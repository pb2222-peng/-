# -*- coding: utf-8 -*-
"""小实验：EWMA 特征 / MLP readout / 加权损失（hid=64 共享 GRU）。"""
import os, sys, json, time
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, latch, add_features, Seq2Seq, make_split, predict


def add_features2(X):
    """9 基础特征 + 对通道 [v1,v2,v4,v6] 的 3 个尺度 EWMA。"""
    base = add_features(X)
    N, T, C = X.shape
    taus = (4.0, 16.0, 64.0)
    chans = [0, 1, 3, 5]
    extra = []
    for tau in taus:
        e = np.zeros((N, len(chans)), dtype=np.float32); w = 1.0 / tau
        tab = np.zeros((T, N, len(chans)), dtype=np.float32)
        for t in range(T):
            e = (1 - w) * e + w * X[:, t][:, chans]
            tab[t] = e
        extra.append(tab.transpose(1, 0, 2))
    return np.concatenate([base] + extra, axis=2).astype(np.float32)


class Seq2SeqMLP(Seq2Seq):
    def __init__(self, n_in, hid=64, layers=1, drop=0.0):
        super().__init__(n_in, hid, layers, drop, shared=False)
        # 单一 GRU 用于训练；输出用 MLP 头
        self.gru1 = nn.GRU(n_in, hid, layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.shared = True

    def forward(self, x):
        out, _ = self.gru1(x)
        return self.head(out[:, 72:]).squeeze(-1)


def run(cfg):
    torch.set_num_threads(cfg.get('threads', 1))
    X = np.load(os.path.join(DATA, 'train_x.npy')); Y = np.load(os.path.join(DATA, 'train_y.npy'))
    tr, va = make_split(len(X))
    featv = cfg.get('featv', 1)
    Z = add_features2(X) if featv == 2 else add_features(X)
    n_in = Z.shape[2]
    mu = Z[tr].reshape(-1, n_in).mean(0); sd_ = Z[tr].reshape(-1, n_in).std(0)
    ym = float(Y[tr].mean()); ys = float(Y[tr].std())
    M = latch(X[:, :, 4])[:, 72:]  # 未来 96 小时的有效模式
    wmat = np.ones(len(X), dtype=np.float32)[:, None] * np.ones((1, 96), dtype=np.float32)
    if cfg.get('mode_weight', 0) > 0:
        wmat = 1.0 + cfg['mode_weight'] * (M > 0).astype(np.float32)
        wmat = wmat[tr]
    else:
        wmat = wmat[tr]
    hid = cfg.get('hid', 64); epochs = cfg.get('epochs', 80); bs = cfg.get('bs', 256); lr = cfg.get('lr', 2e-3)
    torch.manual_seed(cfg.get('seed', 0)); np.random.seed(cfg.get('seed', 0))
    Ztr = Z[tr]; Zva = Z[va]
    xt = torch.tensor((Ztr - mu) / sd_, dtype=torch.float32); yt = torch.tensor((Y[tr] - ym) / ys, dtype=torch.float32)
    wt = torch.tensor(wmat, dtype=torch.float32)
    if cfg.get('head', 'linear') == 'mlp':
        m = Seq2SeqMLP(n_in, hid)
    else:
        m = Seq2Seq(n_in, hid, 1, 0.0, shared=True)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = 1e9; best_sd = None; t0 = time.time(); eval_every = cfg.get('eval_every', 4)
    Xva_n = Zva
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(xt)); tot = 0.0
        for i in range(0, len(xt), bs):
            b = perm[i:i + bs]
            p = m(xt[b]); err = (p - yt[b]).abs()
            wb = wt[b]
            loss = (err * wb).mean() / wb.mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step(); tot += float(loss.detach()) * len(b)
        sched.step()
        e = ep + 1
        if e % eval_every == 0 or e == epochs:
            pv = predict(m, Zva, mu, sd_, ym, ys)
            mae = float(np.abs(pv - Y[va]).mean())
            if mae < best:
                best = mae; best_sd = {k: v.clone() for k, v in m.state_dict().items()}
            print('%s ep %3d train %.4f val %.4f best %.4f (%.0fs)' % (cfg['name'], e, tot / len(xt), mae, best, time.time() - t0), flush=True)
    m.load_state_dict(best_sd)
    pv = predict(m, Zva, mu, sd_, ym, ys)
    Mv = M[va]
    print('DONE %s best %.4f | mode-1 %.4f mode+1 %.4f' % (cfg['name'], best,
          np.abs(pv - Y[va])[Mv == -1].mean(), np.abs(pv - Y[va])[Mv == 1].mean()), flush=True)
    torch.save({'state': m.state_dict(), 'mu': mu, 'sd_': sd_, 'ym': ym, 'ys': ys, 'hid': hid,
                'layers': 1, 'n_in': n_in, 'feat': True, 'featv': featv, 'shared': True,
                'head': cfg.get('head', 'linear'), 'best': best}, cfg['name'] + '.pt')
    np.save(cfg['name'] + '_val.npy', pv.astype(np.float32))

if __name__ == '__main__':
    run(json.loads(sys.argv[1]))
