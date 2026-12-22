# -*- coding: utf-8 -*-
"""生成报告用图。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from common import load_all, per_class_f1

plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.dpi': 160, 'savefig.dpi': 160,
    'axes.grid': True, 'grid.alpha': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
})
FIG = 'figs'
os.makedirs(FIG, exist_ok=True)
CN = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']

Xtr, ytr, _, Xte, _ = load_all()
cnt = np.bincount(ytr, minlength=10)

# ---------------- 图1：类别分布 + 样图 ----------------
fig = plt.figure(figsize=(9, 3.2))
gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.5], wspace=0.25)
ax = fig.add_subplot(gs[0, 0])
order = np.argsort(-cnt)
ax.barh([CN[c] for c in order], cnt[order], color='#4C72B0')
ax.invert_yaxis()
for i, c in enumerate(order):
    ax.text(cnt[c] + 2, i, str(cnt[c]), va='center', fontsize=8)
ax.set_xlabel('训练样本数')
ax.set_xlim(0, 115)
ax.set_title('(a) 训练集类别分布（共 378 张）', fontsize=9.5)

ax2 = fig.add_subplot(gs[0, 1])
ax2.axis('off')
canvas = np.zeros((2 * 40, 10 * 40, 3), dtype=np.uint8) + 255
rng = np.random.default_rng(0)
for c in range(10):
    idx = rng.choice(np.where(ytr == c)[0], size=2, replace=False)
    for r, i in enumerate(idx):
        canvas[r * 40:r * 40 + 32, c * 40:c * 40 + 32] = Xtr[i]
ax2.imshow(canvas)
ax2.set_title('(b) 每类 2 张样图（按类别 0–9 排列）', fontsize=9.5)
fig.savefig(os.path.join(FIG, 'fig1_data.png'), bbox_inches='tight')
plt.close(fig)

# ---------------- 图2：版本对比 ----------------
res = json.load(open('results_versions.json', encoding='utf-8'))
labels = ['V1 原始像素\n+逻辑回归', 'V2 HOG+颜色\n+RBF SVM',
          'V3 B0 特征\n+逻辑回归', 'V4 B3 特征\n+逻辑回归',
          'V4 B3 特征\n+LDA', 'V5 多主干\n集成（最终）']
keys = ['V1 原始像素 + 逻辑回归', 'V2 HOG+颜色 + RBF SVM',
        'V3 B0特征 + 逻辑回归', 'V5 B3特征 + 逻辑回归',
        'V5 B3特征 + LDA', 'V6 集成（最终）']
vals = [res[k] for k in keys]
fig, ax = plt.subplots(figsize=(8.6, 3.2))
ax.bar(range(len(vals)), vals, color=['#B0B0B0', '#8FA3B8', '#7FA6D9', '#4C72B0', '#3A5F8F', '#C44E52'])
for i, v in enumerate(vals):
    ax.text(i, v + 0.012, '%.3f' % v, ha='center', fontsize=9)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel('Macro-F1（OOF）')
ax.set_ylim(0, 0.68)
ax.set_title('各版本在训练集 OOF 上的 Macro-F1（5 折 × 6 次重复）', fontsize=10)
fig.savefig(os.path.join(FIG, 'fig2_versions.png'), bbox_inches='tight')
plt.close(fig)

# ---------------- 图3：混淆矩阵 ----------------
cm = np.load('cache/cm_final.npy')
cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(5.4, 4.6))
im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(CN, fontsize=8); ax.set_yticklabels(CN, fontsize=8)
ax.set_xlabel('预测类别'); ax.set_ylabel('真实类别')
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=7,
                    color='white' if cmn[i, j] > 0.55 else '#333333')
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label='按行归一化')
fig.savefig(os.path.join(FIG, 'fig3_confusion.png'), bbox_inches='tight')
plt.close(fig)

# ---------------- 图4：逐类 F1 ----------------
P = np.load('cache/oof_best.npy')
f1 = per_class_f1(ytr, P.argmax(1))
fig, ax = plt.subplots(figsize=(8.6, 3.0))
ax.bar(range(10), f1, color='#4C72B0')
for i, v in enumerate(f1):
    ax.text(i, v + 0.015, '%.2f' % v, ha='center', fontsize=8)
ax.set_xticks(range(10))
ax.set_xticklabels(['%s\n(n=%d)' % (CN[i], cnt[i]) for i in range(10)], fontsize=8)
ax.set_ylim(0, 1.0)
ax.set_ylabel('F1')
ax.set_title('最终集成的逐类 F1 与训练样本数', fontsize=10)
fig.savefig(os.path.join(FIG, 'fig4_perclass.png'), bbox_inches='tight')
plt.close(fig)
print('figs done')
