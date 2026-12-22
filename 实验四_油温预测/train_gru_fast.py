# -*- coding: utf-8 -*-
"""快速版 seq2seq：编码器 GRU(prefix) + 解码器 GRU(future 整段) + 线性输出。

未来 96 步的输入全部已知，不需要自回归——解码器可以整段并行。
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn


class Seq2SeqFast(nn.Module):
    def __init__(self, hid=128, layers=1, n_in=6):
        super().__init__()
        self.enc = nn.GRU(n_in, hid, layers, batch_first=True)
        self.dec = nn.GRU(n_in, hid, layers, batch_first=True)
        self.out = nn.Linear(hid, 1)

    def forward(self, x):
        pre, fut = x[:, :72], x[:, 72:]
        _, h = self.enc(pre)
        out, _ = self.dec(fut, h)
        return self.out(out).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--hid', type=int, default=128)
    ap.add_argument('--layers', type=int, default=1)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--full', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    HERE = os.path.dirname(os.path.abspath(__file__))
    DATA = os.path.join(HERE, '..', 'data')
    X = np.load(os.path.join(DATA, 'train_x.npy'))
    Y = np.load(os.path.join(DATA, 'train_y.npy'))
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    if a.full:
        tr, va = idx, None
    else:
        tr, va = idx[:11000], idx[11000:]
    mu = X[tr].reshape(-1, 6).mean(0); sd_ = X[tr].reshape(-1, 6).std(0)
    Xn = (X - mu) / sd_
    ym, ys = Y[tr].mean(), Y[tr].std()
    m = Seq2SeqFast(a.hid, a.layers)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    xt = torch.tensor(Xn[tr], dtype=torch.float32)
    yt = torch.tensor((Y[tr] - ym) / ys, dtype=torch.float32)
    xv = torch.tensor(Xn[va], dtype=torch.float32) if va is not None else None
    best, best_sd = 1e9, None
    tag = 'fast_full_s%d' % a.seed if a.full else 'fast_s%d' % a.seed
    for ep in range(a.epochs):
        t0 = time.time()
        m.train()
        perm = torch.randperm(len(xt)); tot = 0.0
        for i in range(0, len(xt), a.bs):
            b = perm[i:i + a.bs]
            p = m(xt[b]); loss = (p - yt[b]).abs().mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step(); tot += float(loss.detach()) * len(b)
        sched.step()
        m.eval()
        if xv is not None:
            with torch.no_grad():
                pv = m(xv).numpy() * ys + ym
            mae = float(np.abs(pv - Y[va]).mean())
            if mae < best:
                best = mae; best_sd = {k: v.clone() for k, v in m.state_dict().items()}
            print('ep %2d train %.4f val %.4f best %.4f (%.1fs)' % (ep + 1, tot / len(xt), mae, best, time.time() - t0), flush=True)
        else:
            print('ep %2d train %.4f (%.1fs)' % (ep + 1, tot / len(xt), time.time() - t0), flush=True)
            best_sd = {k: v.clone() for k, v in m.state_dict().items()}; best = tot / len(xt)
    torch.save({'state': best_sd, 'mu': mu, 'sd_': sd_, 'ym': ym, 'ys': ys, 'hid': a.hid,
                'layers': a.layers, 'best': best}, tag + '.pt')
    print('saved', tag, 'best', best)


if __name__ == '__main__':
    main()
