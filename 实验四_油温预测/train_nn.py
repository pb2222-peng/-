# -*- coding: utf-8 -*-
"""实验四：序列到序列神经网络（MLP / GRU / TCN）预测油温。"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def load():
    X = np.load(os.path.join(DATA, 'train_x.npy'))   # (N,168,6)
    Y = np.load(os.path.join(DATA, 'train_y.npy'))   # (N,96)
    return X, Y


class MLP(nn.Module):
    def __init__(self, n_in=168 * 6, n_out=96, hid=256, depth=2, drop=0.1):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hid), nn.ReLU(), nn.Dropout(drop)]
            d = hid
        layers += [nn.Linear(d, n_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GRU(nn.Module):
    def __init__(self, n_feat=6, hid=64, layers=2, n_out=96, drop=0.1):
        super().__init__()
        self.gru = nn.GRU(n_feat, hid, layers, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Linear(hid * 2, 128), nn.ReLU(), nn.Linear(128, n_out))

    def forward(self, x):
        out, _ = self.gru(x)
        last = out[:, -1]
        mean = out.mean(1)
        return self.head(torch.cat([last, mean], 1))


class TCN(nn.Module):
    def __init__(self, n_feat=6, ch=64, n_out=96, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.inp = nn.Conv1d(n_feat, ch, 1)
        blocks = []
        for d in dilations:
            blocks.append(nn.Sequential(
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.ReLU(),
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.ReLU()))
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(ch, n_out)

    def forward(self, x):
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h.mean(-1))


def train(model, Xtr, Ytr, Xva, Yva, epochs=30, lr=1e-3, bs=128, loss_type='l1', log=''):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.tensor(Xtr, dtype=torch.float32); yt = torch.tensor(Ytr, dtype=torch.float32)
    xv = torch.tensor(Xva, dtype=torch.float32); yv = torch.tensor(Yva, dtype=torch.float32)
    best = 1e9
    n = len(xt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            p = model(xt[idx])
            loss = (p - yt[idx]).abs().mean() if loss_type == 'l1' else ((p - yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(xv)
            mae = float((pv - yv).abs().mean())
            mae_first = float((pv[:, 0] - yv[:, 0]).abs().mean())
            mae_last = float((pv[:, -1] - yv[:, -1]).abs().mean())
        best = min(best, mae)
        print('%s ep %2d  train %.4f  val %.4f  (j0 %.3f, j95 %.3f)  best %.4f'
              % (log, ep + 1, tot / n, mae, mae_first, mae_last, best), flush=True)
    return best


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='mlp')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--hid', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    X, Y = load()
    # 输入标准化：用训练集统计量（每个通道）
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    ntr = 11000
    tr, va = idx[:ntr], idx[ntr:]
    mu = X[tr].reshape(-1, 6).mean(0); sd = X[tr].reshape(-1, 6).std(0)
    Xn = (X - mu) / sd
    ym, ys = Y[tr].mean(), Y[tr].std()

    if a.model == 'mlp':
        m = MLP(n_in=168 * 6, hid=a.hid)
        Xtr = Xn[tr].reshape(len(tr), -1); Xva = Xn[va].reshape(len(va), -1)
    elif a.model == 'gru':
        m = GRU(); Xtr = Xn[tr]; Xva = Xn[va]
    else:
        m = TCN(); Xtr = Xn[tr]; Xva = Xn[va]
    print('params %.2fM' % (sum(p.numel() for p in m.parameters()) / 1e6))
    t0 = time.time()
    if a.model == 'mlp':
        best = train(m, Xtr, (Y[tr] - ym) / ys, Xva, (Y[va] - ym) / ys, a.epochs, a.lr, log=a.model)
        # 还原尺度
        with torch.no_grad():
            pv = m(torch.tensor(Xva, dtype=torch.float32)).numpy() * ys + ym
        print('还原尺度后 val MAE %.4f  用时 %.0fs' % (np.mean(np.abs(pv - Y[va])), time.time() - t0))
        torch.save({'sd': m.state_dict(), 'mu': mu, 'sd': sd, 'ym': ym, 'ys': ys},
                   'nn_%s_s%d.pt' % (a.model, a.seed))
    else:
        best = train(m, Xtr, (Y[tr] - ym) / ys, Xva, (Y[va] - ym) / ys, a.epochs, a.lr, log=a.model)
        with torch.no_grad():
            pv = m(torch.tensor(Xva, dtype=torch.float32)).numpy() * ys + ym
        print('还原尺度后 val MAE %.4f  用时 %.0fs' % (np.mean(np.abs(pv - Y[va])), time.time() - t0))
        torch.save({'sd': m.state_dict(), 'mu': mu, 'sd': sd, 'ym': ym, 'ys': ys},
                   'nn_%s_s%d.pt' % (a.model, a.seed))
