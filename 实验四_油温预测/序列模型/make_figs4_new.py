# -*- coding: utf-8 -*-
"""重新生成第四章图（序列模型版本）。"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
ROOT = os.path.dirname(WORK)
FIG = os.path.join(WORK, 'figs')
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.dpi': 160, 'savefig.dpi': 160,
    'axes.grid': True, 'grid.alpha': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
})
res = json.load(open(os.path.join(HERE, 'results.json'), encoding='utf-8'))
Y = np.load(os.path.join(ROOT, 'data', 'train_y.npy'))
rng = np.random.default_rng(0)
va = rng.permutation(len(Y))[11000:]
Yv = Y[va]
Pens = np.load(os.path.join(HERE, 'val_ens.npy'))
if os.path.exists(os.path.join(HERE, 'val_ens_y.npy')):
    assert np.allclose(np.load(os.path.join(HERE, 'val_ens_y.npy')), Yv)
Psingle = np.load(os.path.join(HERE, 'predcache', res['single_pred_name'] + '_val.npy'))

# 图 4-1 版本对比
names = ['常数均值', '线性 FIR', 'HGB 摘要\n特征', '序列 MLP', 'HGB+EWMA\n(V4)', '特征增强\n(V5)',
         'HGB 最终\n(V6)', 'GRU\n(V7, hid160)', '共享GRU+特征\n(V9)', 'V11 单模型\n(EWMA输入)', '最终集成\n(V11)']
vals = [6.100, 3.090, 2.987, 2.73, 1.236, 1.167, res['v6_smooth'], res['v7_e'], res['v9'], res['v11_single'], res['v11_ens']]
fig, ax = plt.subplots(figsize=(10.4, 3.3))
colors = ['#B0B0B0', '#9AA7B8', '#8FA3B8', '#7FA6D9', '#4C72B0', '#3A5F8F', '#5479A8',
          '#DD8452', '#E39A6C', '#E8915A', '#C44E52']
ax.bar(range(len(vals)), vals, color=colors)
for i, v in enumerate(vals):
    ax.text(i, v + 0.08, ('%.3f' % v), ha='center', fontsize=7.6)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(names, fontsize=7.8)
ax.set_ylabel('验证集 MAE')
ax.set_ylim(0, 7.0)
ax.set_title('各方案的验证 MAE（训练 11000 / 验证 2673）', fontsize=10)
fig.savefig(os.path.join(FIG, 'fig4_versions.png'), bbox_inches='tight')
plt.close(fig)

# 图 4-2 逐 horizon MAE
m_single = np.abs(Psingle - Yv).mean(0)
m_ens = np.abs(Pens - Yv).mean(0)
fig, ax = plt.subplots(figsize=(8.6, 3.0))
ax.plot(range(1, 97), m_single, label='单模型：EWMA 输入 + 共享 GRU（hid=128）', color='#DD8452', lw=1.4)
ax.plot(range(1, 97), m_ens, label='最终集成（V11）', color='#C44E52', lw=1.6)
ax.set_xlabel('预测步长 j（小时）'); ax.set_ylabel('验证集 MAE')
ax.set_title('逐 horizon 的验证 MAE', fontsize=10)
ax.legend(fontsize=8.5)
fig.savefig(os.path.join(FIG, 'fig4_horizon.png'), bbox_inches='tight')
plt.close(fig)

# 图 4-3 三个验证样本
fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8))
for k, ax in enumerate(axes):
    i = k * 37
    ax.plot(range(1, 97), Yv[i], label='真实', color='#333333', lw=1.6)
    ax.plot(range(1, 97), Pens[i], label='预测（集成）', color='#C44E52', lw=1.4)
    ax.set_title('验证样本 %d' % i, fontsize=9)
    ax.set_xlabel('未来小时')
    if k == 0:
        ax.set_ylabel('油温')
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig4_example.png'), bbox_inches='tight')
plt.close(fig)

# 图 4-4 残差分布 + 单模型/集成对比
resid = (Pens - Yv).ravel()
fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.9))
axes[0].hist(resid, bins=60, color='#4C72B0', alpha=0.85)
axes[0].set_xlabel('预测 - 真实'); axes[0].set_ylabel('频数')
axes[0].set_title('最终集成模型残差分布', fontsize=9.5)
mae_single = float(np.abs(Psingle - Yv).mean())
vals2 = [mae_single, res['v11_ens']]
axes[1].bar([0, 1], vals2, color=['#E8915A', '#C44E52'])
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(['单模型', '最终集成'], fontsize=8.5)
for i, v in enumerate(vals2):
    axes[1].text(i, v + 0.003, '%.3f' % v, ha='center', fontsize=8.5)
axes[1].set_ylim(0, max(vals2) * 1.15)
axes[1].set_title('单模型与集成模型的验证 MAE', fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig4_resid.png'), bbox_inches='tight')
plt.close(fig)
print('figs done')
