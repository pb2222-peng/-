# -*- coding: utf-8 -*-
"""在全量 13673 个样本上微调已训练好的模型（低学习率、少量 epoch）。"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

cfg = json.loads(sys.argv[1])
torch.set_num_threads(cfg.get('threads', 1))
X = np.load(os.path.join(DATA, 'train_x.npy'))
Y = np.load(os.path.join(DATA, 'train_y.npy'))
ckdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ck')
ck = torch.load(os.path.join(ckdir, cfg['src'] + '.pt'), weights_only=False)
feat = ck.get('feat', True)
Z = (add_features2(X) if ck.get('featv', 1) == 2 else add_features(X)) if feat else X
mu, sd_, ym, ys = ck['mu'], ck['sd_'], ck['ym'], ck['ys']
xt = torch.tensor((Z - mu) / sd_, dtype=torch.float32)
yt = torch.tensor((Y - ym) / ys, dtype=torch.float32)
torch.manual_seed(cfg.get('seed', 0)); np.random.seed(cfg.get('seed', 0))
m = Seq2Seq(ck['n_in'], ck['hid'], ck['layers'], 0.0, ck.get('shared', False))
m.load_state_dict(ck['state'])
epochs, bs, lr = cfg.get('epochs', 8), cfg.get('bs', 256), cfg.get('lr', 4e-4)
opt = torch.optim.Adam(m.parameters(), lr=lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
name = cfg['name']
t0 = time.time()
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
    print('%s ep %d train %.4f (%.0fs)' % (name, ep + 1, tot / len(xt), time.time() - t0), flush=True)
out = dict(ck); out['state'] = m.state_dict(); out['best'] = None
out['finetuned_full'] = True
torch.save(out, os.path.join(ckdir, name + '.pt'))
print('DONE', name, flush=True)
