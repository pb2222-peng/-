# -*- coding: utf-8 -*-
"""手工特征：HOG 与颜色直方图（环境无 skimage / cv2）。"""
import numpy as np


def rgb_to_gray(X):
    X = X.astype(np.float32) / 255.0
    return 0.299 * X[..., 0] + 0.587 * X[..., 1] + 0.114 * X[..., 2]


def hog(gray, cell=8, bins=9, block=2):
    """单张灰度图的基本 HOG（cell 单元直方图 + block L2-Hys 归一化）。"""
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    h, w = gray.shape
    nc, nr = w // cell, h // cell
    hist = np.zeros((nr, nc, bins), dtype=np.float32)
    binw = 180.0 / bins
    pos = ang / binw - 0.5
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    lo %= bins
    hi = (lo + 1) % bins
    for i in range(nr):
        for j in range(nc):
            m = mag[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
            l = lo[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
            hh = hi[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
            f = frac[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].ravel()
            np.add.at(hist[i, j], l, m * (1 - f))
            np.add.at(hist[i, j], hh, m * f)
    # block 归一化（2x2 cell，步长 1）
    blocks = []
    for i in range(nr - block + 1):
        for j in range(nc - block + 1):
            v = hist[i:i + block, j:j + block].ravel().copy()
            v /= np.sqrt((v ** 2).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            v /= np.sqrt((v ** 2).sum() + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks)


def hog_batch(X, **kw):
    g = rgb_to_gray(X)
    return np.stack([hog(im, **kw) for im in g])


def color_hist(X, bins=8):
    """RGB 每通道直方图 + 灰度直方图。"""
    Xf = X.astype(np.float32) / 255.0
    out = []
    for im in Xf:
        h = [np.histogram(im[..., c], bins=bins, range=(0, 1))[0] for c in range(3)]
        g = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
        h.append(np.histogram(g, bins=bins, range=(0, 1))[0])
        v = np.concatenate(h).astype(np.float32)
        out.append(v / (v.sum() + 1e-6))
    return np.stack(out)


def color_stats(X):
    """每通道均值/标准差 + 上下半区差异（捕捉天空/地面等粗结构）。"""
    Xf = X.astype(np.float32) / 255.0
    feats = []
    for im in Xf:
        f = [im.mean((0, 1)), im.std((0, 1))]
        f.append(im[:16].mean((0, 1)))
        f.append(im[16:].mean((0, 1)))
        feats.append(np.concatenate(f))
    return np.stack(feats)
