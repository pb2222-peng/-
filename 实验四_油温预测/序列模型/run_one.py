# -*- coding: utf-8 -*-
"""训练单个配置：python run_one.py '<json config>'"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

cfg = json.loads(sys.argv[1])
torch.set_num_threads(cfg.get('threads', 2))
X = np.load(os.path.join(DATA, 'train_x.npy'))
Y = np.load(os.path.join(DATA, 'train_y.npy'))
fold = cfg.get('fold', None)   # None: 原验证划分; 0..4: K 折
if fold is None:
    tr, va = make_split(len(X))
else:
    tr, va = make_split5(len(X), fold)
print('cfg', cfg, 'n_tr', len(tr), 'n_va', len(va), flush=True)
ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ck', cfg['name'] + '.pt')
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
ck, best = train_one(X[tr], Y[tr], X[va], Y[va], epochs=cfg.get('epochs', 80),
                     hid=cfg.get('hid', 160), layers=cfg.get('layers', 1),
                     lr=cfg.get('lr', 2e-3), bs=cfg.get('bs', 256), seed=cfg.get('seed', 0),
                     feat=cfg.get('feat', True), drop=cfg.get('drop', 0.0),
                     wd=cfg.get('wd', 0.0), log_every=cfg.get('log_every', 10),
                     tag=cfg['name'], ckpt=ckpt, shared=cfg.get('shared', False),
                     eval_every=cfg.get('eval_every', 1))
# 保存验证预测以便集成评估
P = predict_model(ck, X[va])
np.save(os.path.join(os.path.dirname(ckpt), cfg['name'] + '_val.npy'), P.astype(np.float32))
np.save(os.path.join(os.path.dirname(ckpt), cfg['name'] + '_vaidx.npy'), va.astype(np.int32))
print('DONE', cfg['name'], 'best %.4f' % best, flush=True)
