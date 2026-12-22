# -*- coding: utf-8 -*-
"""用 ImageNet 预训练 EfficientNet-B0 提取全局特征。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as Fn
from common import load_all
from efficientnet_pytorch import EfficientNet

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(X, size):
    x = torch.from_numpy(X).float().permute(0, 3, 1, 2) / 255.0
    if size != 32:
        x = Fn.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)
    return (x - MEAN) / STD


@torch.no_grad()
def features(model, X, size=224, flip=True, bs=32):
    outs = []
    for i in range(0, len(X), bs):
        xb = to_tensor(X[i:i + bs], size)
        f = model.extract_features(xb).mean([2, 3])
        if flip:
            f = 0.5 * (f + model.extract_features(torch.flip(xb, dims=[3])).mean([2, 3]))
        outs.append(f.numpy())
    return np.concatenate(outs)


if __name__ == '__main__':
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 224
    tag = sys.argv[2] if len(sys.argv) > 2 else 'eff_%d' % size
    name = sys.argv[3] if len(sys.argv) > 3 else 'efficientnet-b0'
    Xtr, ytr, _, Xte, _ = load_all()
    m = EfficientNet.from_pretrained(name, weights_path='weights/%s.pth' % name)
    m.eval()
    Ftr = features(m, Xtr, size)
    print('train feats', Ftr.shape)
    Fte = features(m, Xte, size)
    np.save('cache/%s_train.npy' % tag, Ftr)
    np.save('cache/%s_test.npy' % tag, Fte)
    print('saved', tag)
