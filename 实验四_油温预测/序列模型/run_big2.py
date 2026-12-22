# -*- coding: utf-8 -*-
"""较大的共享 GRU 训练：支持按 epoch 存快照、可选全量数据。"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

cfg = json.loads(sys.argv[1])
FEATV = cfg.get('featv', 1)
torch.set_num_threads(cfg.get('threads', 1))
X = np.load(os.path.join(DATA, 'train_x.npy'))
Y = np.load(os.path.join(DATA, 'train_y.npy'))
tr, va = make_split(len(X))
if cfg.get('full', False):
    tr_fit = np.arange(len(X))
else:
    tr_fit = tr
Xva, Yva = X[va], Y[va]
print('cfg', cfg, 'n_fit', len(tr_fit), flush=True)

feat = cfg.get('feat', True)
Z = (add_features2(X) if FEATV == 2 else add_features(X)) if feat else X
n_in = Z.shape[2]
mu = Z[tr_fit].reshape(-1, n_in).mean(0); sd_ = Z[tr_fit].reshape(-1, n_in).std(0)
Ytr = Y[tr_fit]; ym = float(Ytr.mean()); ys = float(Ytr.std())

hid, layers = cfg.get('hid', 128), cfg.get('layers', 1)
shared = cfg.get('shared', True)
drop, wd = cfg.get('drop', 0.0), cfg.get('wd', 0.0)
epochs, bs, lr = cfg.get('epochs', 80), cfg.get('bs', 256), cfg.get('lr', 2e-3)
seed = cfg.get('seed', 0)
torch.manual_seed(seed); np.random.seed(seed)
m = Seq2Seq(n_in, hid, layers, drop, shared)
opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
xt = torch.tensor((Z[tr_fit] - mu) / sd_, dtype=torch.float32)
yt = torch.tensor((Ytr - ym) / ys, dtype=torch.float32)
Xv_t = (Z[va] - mu) / sd_
Zva = Z[va]

ckdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ck')
os.makedirs(ckdir, exist_ok=True)
name = cfg['name']
eval_every = cfg.get('eval_every', 2)
snaps = set(cfg.get('snapshots', []))

def meta(state):
    return {'state': {k: v.clone() for k, v in state.items()}, 'mu': mu, 'sd_': sd_, 'ym': ym, 'ys': ys,
            'hid': hid, 'layers': layers, 'n_in': n_in, 'feat': feat, 'featv': FEATV, 'shared': shared}

best = 1e9; best_sd = None; t0 = time.time()
for ep in range(epochs):
    m.train()
    perm = torch.randperm(len(xt)); tot = 0.0
    for i in range(0, len(xt), bs):
        b = perm[i:i + bs]
        p = m(xt[b]); loss = (p - yt[b]).abs().mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step(); tot += float(loss.detach()) * len(b)
    sched.step()
    e = ep + 1
    if e % eval_every == 0 or e == epochs:
        pv = predict(m, Zva, mu, sd_, ym, ys)
        mae = float(np.abs(pv - Yva).mean())
        if mae < best:
            best = mae; best_sd = {k: v.clone() for k, v in m.state_dict().items()}
        print('%s ep %3d train %.4f val %.4f best %.4f (%.0fs)' % (name, e, tot / len(xt), mae, best, time.time() - t0), flush=True)
    else:
        if e % cfg.get('log_every', 10) == 0:
            print('%s ep %3d train %.4f (%.0fs)' % (name, e, tot / len(xt), time.time() - t0), flush=True)
    if e in snaps:
        ck = meta(m.state_dict()); ck['best'] = None
        torch.save(ck, os.path.join(ckdir, '%s_ep%d.pt' % (name, e)))
        print('snapshot ep', e, flush=True)
ck = meta(best_sd); ck['best'] = best
torch.save(ck, os.path.join(ckdir, name + '.pt'))
print('DONE', name, 'best %.4f' % best, flush=True)
