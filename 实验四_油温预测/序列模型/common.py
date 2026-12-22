# -*- coding: utf-8 -*-
"""数据加载、特征派生、模型与训练循环（实验四 油温预测）。"""
import os, time
import numpy as np
import torch
import torch.nn as nn

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data')


def latch(v5):
    m = np.zeros_like(v5)
    cur = v5[:, 0].copy()
    for t in range(v5.shape[1]):
        cur = np.where(v5[:, t] != 0, v5[:, t], cur)
        m[:, t] = cur
    return m


def add_features(X):
    """X (N,168,6) 原始6列 → 派生特征。返回 (N,168,F)。"""
    v5 = X[:, :, 4]
    m = latch(v5)
    switched = (v5 != 0).astype(np.float32)
    # 距上次切换已经过的小时数（截断到 48）指示“刚切换”后的过渡阶段
    age = np.zeros_like(v5)
    cnt = np.zeros(len(X), dtype=np.float32)
    for t in range(v5.shape[1]):
        cnt = np.where(v5[:, t] != 0, 0.0, cnt + 1.0)
        age[:, t] = cnt
    age_c = np.minimum(age, 48.0) / 48.0 - 0.5
    return np.concatenate([X, m[:, :, None], switched[:, :, None], age_c[:, :, None]], axis=2).astype(np.float32)


class Seq2Seq(nn.Module):
    def __init__(self, n_in, hid=160, layers=1, drop=0.0, shared=False):
        super().__init__()
        self.shared = shared
        self.enc = nn.GRU(n_in, hid, layers, batch_first=True, dropout=drop if layers > 1 else 0.0)
        if not shared:
            self.dec = nn.GRU(n_in, hid, layers, batch_first=True, dropout=drop if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        else:
            self.head = nn.Linear(hid, 1)
        self.hid = hid; self.layers = layers; self.n_in = n_in

    def forward(self, x):
        if self.shared:
            out, _ = self.enc(x)
            return self.head(out[:, 72:]).squeeze(-1)
        pre, fut = x[:, :72], x[:, 72:]
        _, h = self.enc(pre)
        out, _ = self.dec(fut, h)
        return self.head(out).squeeze(-1)


def make_split(n, seed=0, n_val=2673):
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    return idx[:n - n_val], idx[n - n_val:]


@torch.no_grad()
def predict(model, Xn, mu, sd_, ym, ys, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(Xn), bs):
        xb = torch.tensor((Xn[i:i + bs] - mu) / sd_, dtype=torch.float32)
        out.append(model(xb).numpy() * ys + ym)
    return np.concatenate(out, 0)


def train_one(Xtr, Ytr, Xva=None, Yva=None, epochs=80, hid=160, layers=1, lr=2e-3, bs=256,
              seed=0, feat=True, drop=0.0, wd=0.0, log_every=10, tag='', ckpt=None, shared=False,
              eval_every=1, init_state=None):
    torch.manual_seed(seed); np.random.seed(seed)
    if feat:
        Xtr = add_features(Xtr)
        if Xva is not None:
            Xva = add_features(Xva)
    n_in = Xtr.shape[2]
    mu = Xtr.reshape(-1, n_in).mean(0); sd_ = Xtr.reshape(-1, n_in).std(0)
    ym = float(Ytr.mean()); ys = float(Ytr.std())
    Xn = (Xtr - mu) / sd_
    m = Seq2Seq(n_in, hid, layers, drop, shared)
    if init_state is not None:
        m.load_state_dict(init_state, strict=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.tensor(Xn, dtype=torch.float32)
    yt = torch.tensor((Ytr - ym) / ys, dtype=torch.float32)
    best, best_sd = 1e9, None
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(xt)); tot = 0.0
        for i in range(0, len(xt), bs):
            b = perm[i:i + bs]
            p = m(xt[b])
            loss = (p - yt[b]).abs().mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step(); tot += float(loss.detach()) * len(b)
        sched.step()
        if Xva is not None:
            if (ep + 1) % eval_every == 0 or ep == epochs - 1:
                pv = predict(m, Xva, mu, sd_, ym, ys)
                mae = float(np.abs(pv - Yva).mean())
                if mae < best:
                    best = mae
                    best_sd = {k: v.clone() for k, v in m.state_dict().items()}
            else:
                mae = float('nan')
            if (ep + 1) % log_every == 0 or ep == 0:
                print('%s ep %3d train %.4f val %.4f best %.4f (%.0fs)' % (tag, ep + 1, tot / len(xt), mae, best, time.time() - t0), flush=True)
        else:
            best_sd = {k: v.clone() for k, v in m.state_dict().items()}; best = tot / len(xt)
            if (ep + 1) % log_every == 0 or ep == 0:
                print('%s ep %3d train %.4f (%.0fs)' % (tag, ep + 1, tot / len(xt), time.time() - t0), flush=True)
    if Xva is not None:
        mae = float(np.abs(predict(m, Xva, mu, sd_, ym, ys) - Yva).mean())
        if mae < best:
            best, best_sd = mae, {k: v.clone() for k, v in m.state_dict().items()}
        print('%s ep %3d train %.4f val %.4f best %.4f (%.0fs)' % (tag, epochs, tot / len(xt), mae, best, time.time() - t0), flush=True)
    ck = {'state': best_sd, 'mu': mu, 'sd_': sd_, 'ym': ym, 'ys': ys, 'hid': hid, 'layers': layers,
          'n_in': n_in, 'feat': feat, 'best': best, 'shared': shared}
    if ckpt:
        torch.save(ck, ckpt)
    return ck, best


def make_split5(n, fold, seed=0):
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    va = idx[fold::5]
    tr = np.setdiff1d(idx, va)
    return tr, va


def predict_model(ck, X, feat=None):
    feat = ck['feat'] if feat is None else feat
    if feat:
        X = add_features2(X) if ck.get('featv', 1) == 2 else add_features(X)
    import torch as _t
    m = Seq2Seq(ck['n_in'], ck['hid'], ck['layers'], shared=ck.get('shared', False))
    m.load_state_dict(ck['state']); m.eval()
    return predict(m, X, ck['mu'], ck['sd_'], ck['ym'], ck['ys'])


def add_features2(X, taus=(4.0, 16.0, 64.0), chans=(0, 1, 3, 5)):
    """9 基础特征 + 对部分通道的多尺度 EWMA（给 GRU 提供显式的历史平滑状态）。"""
    base = add_features(X)
    N, T, C = X.shape
    extra = []
    for tau in taus:
        e = np.zeros((N, len(chans)), dtype=np.float32); w = 1.0 / tau
        tab = np.zeros((T, N, len(chans)), dtype=np.float32)
        for t in range(T):
            e = (1 - w) * e + w * X[:, t][:, list(chans)]
            tab[t] = e
        extra.append(tab.transpose(1, 0, 2))
    return np.concatenate([base] + extra, axis=2).astype(np.float32)
