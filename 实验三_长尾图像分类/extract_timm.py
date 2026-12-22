# -*- coding: utf-8 -*-
"""用 timm 的 ViT 类主干抽特征（DINOv2 / CLIP）。

用法: python -I extract_timm.py <model> <size> <tag>
特征 = [CLS 向量, patch 均值] 拼接，原图与水平翻转各一次后取平均。
"""
import os, sys
os.environ.setdefault('HTTPS_PROXY', 'http://127.0.0.1:7897')
os.environ.setdefault('HTTP_PROXY', 'http://127.0.0.1:7897')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as Fn
import timm
from common import load_all

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(X, size):
    x = torch.from_numpy(np.ascontiguousarray(X)).float().permute(0, 3, 1, 2) / 255.0
    x = Fn.interpolate(x, size=(size, size), mode='bicubic', align_corners=False)
    return (x - MEAN) / STD


@torch.no_grad()
def feats(model, X, size, flip=True, bs=32):
    outs = []
    for i in range(0, len(X), bs):
        xb = to_tensor(X[i:i + bs], size)
        t = model.forward_features(xb)
        if t.dim() == 3:
            f = torch.cat([t[:, 0], t[:, 1:].mean(1)], dim=1)
        else:
            f = t
        if flip:
            t2 = model.forward_features(torch.flip(xb, dims=[3]))
            f2 = torch.cat([t2[:, 0], t2[:, 1:].mean(1)], dim=1) if t2.dim() == 3 else t2
            f = 0.5 * (f + f2)
        outs.append(f.numpy())
    return np.concatenate(outs)


if __name__ == '__main__':
    name, size, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    Xtr, ytr, _, Xte, _ = load_all()
    m = timm.create_model(name, pretrained=True, num_classes=0, img_size=size,
                          dynamic_img_size=True)
    m.eval()
    n_par = sum(p.numel() for p in m.parameters())
    print('model', name, 'params %.1fM' % (n_par / 1e6), flush=True)
    Ftr = feats(m, Xtr, size)
    print('train', Ftr.shape, flush=True)
    Fte = feats(m, Xte, size)
    np.save('cache/%s_train.npy' % tag, Ftr)
    np.save('cache/%s_test.npy' % tag, Fte)
    print('saved', tag)
