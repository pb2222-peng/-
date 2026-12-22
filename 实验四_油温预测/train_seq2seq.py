# -*- coding: utf-8 -*-
"""实验四：编码器-解码器 GRU（修正保存，训练中保存最优权重）。

编码器读前 72 小时计划 → 隐状态（当前热状态）；
解码器逐小时读未来输入 → 每步输出一个油温。
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


class Seq2Seq(nn.Module):
    def __init__(self, hid=64, n_in=6):
        super().__init__()
        self.enc = nn.GRU(n_in, hid, batch_first=True)
        self.dec = nn.GRUCell(n_in, hid)
        self.out = nn.Linear(hid, 1)
        self.hid = hid

    def forward(self, x):
        pre, fut = x[:, :72], x[:, 72:]
        _, h = self.enc(pre)
        h = h[-1]
        outs = []
        for j in range(fut.shape[1]):
            h = self.dec(fut[:, j], h)
            outs.append(self.out(h).squeeze(-1))
        return torch.stack(outs, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--hid', type=int, default=64)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='seq2seq')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    X = np.load(os.path.join(DATA, 'train_x.npy'))
    Y = np.load(os.path.join(DATA, 'train_y.npy'))
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    tr, va = idx[:11000], idx[11000:]
    mu = X[tr].reshape(-1, 6).mean(0); sd_ = X[tr].reshape(-1, 6).std(0)
    Xn = (X - mu) / sd_
    ym, ys = Y[tr].mean(), Y[tr].std()

    m = Seq2Seq(a.hid)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    xt = torch.tensor(Xn[tr], dtype=torch.float32)
    yt = torch.tensor((Y[tr] - ym) / ys, dtype=torch.float32)
    xv = torch.tensor(Xn[va], dtype=torch.float32)

    best, best_sd = 1e9, None
    fname = '%s_s%d.pt' % (a.tag, a.seed)
    for ep in range(a.epochs):
        t0 = time.time()
        m.train()
        perm = torch.randperm(len(xt)); tot = 0.0
        for i in range(0, len(xt), a.bs):
            b = perm[i:i + a.bs]
            p = m(xt[b])
            loss = (p - yt[b]).abs().mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * len(b)
        sched.step()
        m.eval()
        with torch.no_grad():
            pv = m(xv).numpy() * ys + ym
        mae = float(np.abs(pv - Y[va]).mean())
        if mae < best:
            best = mae
            best_sd = {k: v.clone() for k, v in m.state_dict().items()}
        print('ep %2d train %.4f val MAE %.4f best %.4f (%.0fs)' % (ep + 1, tot / len(xt), mae, best, time.time() - t0), flush=True)
        if (ep + 1) % 10 == 0 or ep == 0:
            torch.save({'state': best_sd, 'mu': mu, 'sd_': sd_, 'ym': ym, 'ys': ys, 'hid': a.hid, 'best': best}, fname)
    torch.save({'state': best_sd, 'mu': mu, 'sd_': sd_, 'ym': ym, 'ys': ys, 'hid': a.hid, 'best': best}, fname)
    print('saved', fname, 'best', best)


if __name__ == '__main__':
    main()
