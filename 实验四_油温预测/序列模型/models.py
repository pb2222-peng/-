# -*- coding: utf-8 -*-
"""候选模型：TCN (因果膨胀卷积) / 简化 Transformer / GRU。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k=3, d=1):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, ch, k=3, d=1, drop=0.0):
        super().__init__()
        self.c1 = CausalConv(ch, ch, k, d)
        self.c2 = CausalConv(ch, ch, k, d)
        self.n1 = nn.GroupNorm(8, ch)
        self.n2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        h = self.drop(h)
        h = self.n2(self.c2(h))
        return F.gelu(x + h)


class TCN(nn.Module):
    """输入 (N,T,F) → 输出未来 96 小时温度。因果卷积，仅用 t 及以前输入。"""
    def __init__(self, n_in, ch=128, dilations=(1, 2, 4, 8, 16, 32), k=3, drop=0.0, head=64):
        super().__init__()
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.blocks = nn.ModuleList([TCNBlock(ch, k, d, drop) for d in dilations])
        self.head = nn.Sequential(nn.Conv1d(ch, head, 1), nn.GELU(), nn.Conv1d(head, 1, 1))

    def forward(self, x):
        h = x.transpose(1, 2)
        h = F.gelu(self.inp(h))
        for b in self.blocks:
            h = b(h)
        h = self.head(h).squeeze(1)  # (N,T)
        return h[:, 72:168]


class AttnSeq(nn.Module):
    """输入投影 + 若干 pre-norm Transformer 层（对 168 步全序列，带时间嵌入），输出未来 96 步。"""
    def __init__(self, n_in, d=128, layers=4, heads=4, drop=0.0):
        super().__init__()
        self.proj = nn.Linear(n_in, d)
        self.pos = nn.Parameter(torch.zeros(1, 168, d))
        nn.init.normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True,
                                         activation='gelu', norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        h = self.proj(x) + self.pos
        h = self.norm(self.enc(h))
        return self.head(h[:, 72:168]).squeeze(-1)
