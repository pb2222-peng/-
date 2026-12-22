# -*- coding: utf-8 -*-
"""
实验二实验脚本：KNN + 从零实现的神经网络
========================================
运行：python run_experiments.py

产出
----
figs/fig1_cleaning.png        清洗前后缺失值对比
figs/fig2_knn.png             KNN：k 与测试准确率 / 预测耗时
figs/fig3_knn_k_scan.png      KNN：k 从 1 到 100 的训练集交叉验证曲线（补充证据）
figs/fig4_ann_loss.png        神经网络：四组学习率的训练集 loss 曲线
results.json                  报告里所有数字的唯一来源
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import clean_data
from clean_data import build_features
from ann_numpy import MLP

# ------------------------------------------------------------------ 配置
SEED = 42
KS = [3, 5, 7, 11]
LRS = [0.1, 0.01, 0.001, 0.0001]
HIDDEN = (32, 16)
EPOCHS = 400
BATCH = 32

FEATS = ['Sex_female', 'Pclass_1', 'Pclass_2', 'Pclass_3', 'F_x_P1', 'F_x_P2', 'F_x_P3',
         'FamilySize', 'IsAlone', 'SibSp', 'Parch', 'Fam_x_P3', 'Age', 'IsChild',
         'Child_x_Male', 'logFare', 'logFarePerPerson', 'Sex_female_x_logFare',
         'HasCabin', 'NCabin', 'Emb_C', 'Emb_Q']

FIG = os.path.join(HERE, 'figs')
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.dpi': 160,
    'savefig.dpi': 160,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

R = {}          # 结果容器


# ================================================================== 数据
def raw_stats(path):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return raw


def col_missing(df):
    return {c: int((df[c].astype(str).str.strip() == '').sum()) for c in df.columns}


def col_unique(df):
    return {c: int(df[c].astype(str).str.strip().replace('', np.nan).nunique(dropna=True))
            for c in df.columns}


def main():
    log = []
    t0 = time.perf_counter()
    tr, te = clean_data.load_clean(raw_dir=ROOT, log=log, save=True)
    R['clean_seconds'] = round(time.perf_counter() - t0, 2)
    R['audit'] = log

    y = tr['Survived'].values.astype(int)
    Ftr, Fte = build_features(tr), build_features(te)
    Xtr_raw, Xte_raw = Ftr[FEATS].values, Fte[FEATS].values

    # ---- 清洗前后对比 ----
    tr_raw = raw_stats(os.path.join(ROOT, 'titanic_student_train_polluted.csv'))
    te_raw = raw_stats(os.path.join(ROOT, 'titanic_student_test_polluted.csv'))
    R['shape'] = {'train_raw': list(tr_raw.shape), 'test_raw': list(te_raw.shape),
                  'train_clean': list(tr.shape), 'test_clean': list(te.shape)}
    R['before'] = {
        'train': {'missing': col_missing(tr_raw), 'unique': col_unique(tr_raw)},
        'test': {'missing': col_missing(te_raw), 'unique': col_unique(te_raw)},
    }
    R['after'] = {
        'train': {'missing': {c: int(tr[c].isna().sum()) for c in tr.columns},
                  'unique': {c: int(tr[c].nunique(dropna=True)) for c in tr.columns}},
        'test': {'missing': {c: int(te[c].isna().sum()) for c in te.columns},
                 'unique': {c: int(te[c].nunique(dropna=True)) for c in te.columns}},
    }
    R['n_features'] = len(FEATS)
    R['feats'] = FEATS

    # 标准化：只用训练集统计量
    sc = StandardScaler().fit(Xtr_raw)
    Xtr, Xte = sc.transform(Xtr_raw), sc.transform(Xte_raw)
    yte = pd.read_csv(os.path.join(ROOT, 'titanic_teacher_test_ground_truth.csv'))['Survived'] \
        .values.astype(int)
    R['n_train'], R['n_test'] = int(len(y)), int(len(yte))
    R['train_pos_rate'] = round(float(y.mean()), 4)

    # ============================================================== KNN
    knn_rows, knn_preds = [], {}
    for k in KS:
        m = KNeighborsClassifier(n_neighbors=k)
        tf0 = time.perf_counter()
        m.fit(Xtr, y)
        fit_s = time.perf_counter() - tf0

        m.predict(Xte)                  # 预热：排除首次调用的初始化开销
        reps = 300
        times = np.empty(reps)
        for i in range(reps):
            tp0 = time.perf_counter()
            m.predict(Xte)
            times[i] = time.perf_counter() - tp0
        pred = m.predict(Xte)

        acc = float(np.mean(pred == yte))
        knn_preds[k] = pred
        knn_rows.append({'k': k, 'acc': round(acc, 4), 'fit_s': round(fit_s, 6),
                         'med_s': round(float(np.median(times)), 6),
                         'mean_s': round(float(times.mean()), 6),
                         'sd_s': round(float(times.std()), 6),
                         'n_pos': int(pred.sum())})
        print('KNN k=%-3d test_acc=%.4f  predict_median=%.6f s' % (k, acc, np.median(times)))
    R['knn'] = knn_rows
    best_k = max(knn_rows, key=lambda r: (r['acc'], -r['med_s']))
    R['knn_best_k'] = best_k['k']

    # ---- 特征集消融（只在训练集上做重复交叉验证，不触碰测试集）----
    Ftr2 = Ftr.copy()
    Ftr2['Pclass_ord'] = tr['Pclass'].astype(float)
    FULL24 = ['Sex_female', 'Pclass_1', 'Pclass_2', 'Pclass_3', 'F_x_P1', 'F_x_P2', 'F_x_P3',
              'FamilySize', 'IsAlone', 'SibSp', 'Parch', 'Fam_x_P3', 'Age', 'IsChild',
              'Child_x_Male', 'Age_was_missing', 'logFare', 'logFarePerPerson',
              'Fare_was_invalid', 'Sex_female_x_logFare', 'HasCabin', 'NCabin', 'Emb_C', 'Emb_Q']
    KNN12 = ['Sex_female', 'Pclass_ord', 'Age', 'SibSp', 'Parch', 'FamilySize', 'IsAlone',
             'logFare', 'HasCabin', 'IsChild', 'Emb_C', 'Emb_Q']
    KNN14 = ['Sex_female', 'Pclass_1', 'Pclass_2', 'Pclass_3', 'Age', 'SibSp', 'Parch',
             'FamilySize', 'IsAlone', 'logFare', 'HasCabin', 'IsChild', 'Emb_C', 'Emb_Q']
    sets = [('FULL24（实验一的 24 个特征）', FULL24),
            ('FULL24 - 两个缺失标记 = 22（采用）', FEATS),
            ('FULL24 - 4 个交互项（20）', [c for c in FULL24
                                          if c not in ('F_x_P1', 'F_x_P2', 'F_x_P3', 'Fam_x_P3')]),
            ('KNN14（无派生特征，舱级 one-hot）', KNN14),
            ('KNN12（无派生特征，舱级用序数）', KNN12)]
    cv_ab = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    abl = []
    for name, cols in sets:
        row = {'set': name, 'n': len(cols), 'acc': []}
        for k in KS:
            pipe = Pipeline([('sc', StandardScaler()),
                             ('knn', KNeighborsClassifier(n_neighbors=k))])
            row['acc'].append(round(float(cross_val_score(pipe, Ftr2[cols].values, y,
                                                          cv=cv_ab).mean()), 4))
        abl.append(row)
        print('消融 %-32s %s' % (name, row['acc']))
    R['ablation'] = abl

    # 补充证据：训练集上 k=1..100 的重复交叉验证
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    scan_k, scan_acc = [], []
    for k in list(range(1, 21)) + [25, 30, 40, 60, 80, 100]:
        pipe = Pipeline([('sc', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=k))])
        s = float(cross_val_score(pipe, Xtr_raw, y, cv=cv).mean())
        scan_k.append(k)
        scan_acc.append(round(s, 4))
    R['knn_scan'] = {'k': scan_k, 'cv_acc': scan_acc}
    R['majority_rate'] = round(max(float(y.mean()), 1 - float(y.mean())), 4)

    # ============================================================== ANN
    ann_rows, curves, ann_preds = [], {}, {}
    for lr in LRS:
        t1 = time.perf_counter()
        m = MLP(hidden=HIDDEN, lr=lr, epochs=EPOCHS, batch_size=BATCH, seed=SEED).fit(Xtr, y)
        train_s = time.perf_counter() - t1
        h = m.history_
        loss = np.asarray(h['loss'], dtype=float)
        d = np.diff(loss)
        pred = m.predict(Xte)
        ann_preds[lr] = pred
        m.predict(Xte)                  # 预热
        ptimes = np.empty(300)
        for i in range(300):
            tp0 = time.perf_counter()
            m.predict(Xte)
            ptimes[i] = time.perf_counter() - tp0
        ann_rows.append({
            'lr': lr,
            'train_s': round(train_s, 2),
            'loss_first': round(float(loss[0]), 4),
            'loss_last': round(float(loss[-1]), 4),
            'loss_min': round(float(loss.min()), 4),
            'train_acc': round(float(h['acc'][-1]), 4),
            'test_acc': round(float(np.mean(pred == yte)), 4),
            'n_rise': int((d > 0).sum()),          # 损失上升的轮次数（锯齿）
            'rise_pct': round(float((d > 0).mean() * 100), 1),
            'diverged_at': m.diverged_at_,
            'pred_pos': int(pred.sum()),
            'pred_s': round(float(np.median(ptimes)), 6),
        })
        curves['%.4g' % lr] = [round(float(v), 6) for v in loss]
        print('ANN lr=%-8g train=%.1fs loss %.4f -> %.4f  test_acc=%.4f'
              % (lr, train_s, loss[0], loss[-1], np.mean(pred == yte)))
    R['ann'] = ann_rows

    # ---- 稳定性补充实验：同一组超参数换 5 个随机种子 ----
    stab = []
    for lr in LRS:
        accs = []
        for s in [SEED + i for i in range(5)]:
            mm = MLP(hidden=HIDDEN, lr=lr, epochs=EPOCHS, batch_size=BATCH, seed=s).fit(Xtr, y)
            accs.append(float(mm.score(Xte, yte)))
        stab.append({'lr': lr, 'mean': round(float(np.mean(accs)), 4),
                     'sd': round(float(np.std(accs, ddof=1)), 4),
                     'min': round(min(accs), 4), 'max': round(max(accs), 4),
                     'accs': [round(a, 4) for a in accs]})
        print('ANN 稳定性 lr=%-8g %.4f ± %.4f' % (lr, np.mean(accs), np.std(accs, ddof=1)))
    R['ann_stability'] = stab

    # ---- 配对显著性检验（McNemar，精确二项检验）----
    from scipy.stats import binomtest
    best_lr = max(ann_rows, key=lambda r: r['test_acc'])['lr']
    R['ann_best_lr'] = best_lr
    pk, pa = knn_preds[best_k['k']], ann_preds[best_lr]
    ok_k, ok_a = (pk == yte), (pa == yte)
    b = int(np.sum(ok_k & ~ok_a))          # KNN 对 / ANN 错
    c = int(np.sum(~ok_k & ok_a))          # ANN 对 / KNN 错
    pval = float(binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) else 1.0
    R['mcnemar'] = {'knn_k': best_k['k'], 'ann_lr': best_lr, 'knn_only': b,
                    'ann_only': c, 'n_test': int(len(yte)), 'p': round(pval, 4)}
    print('McNemar  KNN(k=%d) 独对 %d 例 / ANN(lr=%g) 独对 %d 例  p=%.4f'
          % (best_k['k'], b, best_lr, c, pval))
    R['ann_curves'] = curves
    R['ann_cfg'] = {'hidden': list(HIDDEN), 'epochs': EPOCHS, 'batch': BATCH,
                    'l2': 0.0, 'seed': SEED, 'init': 'He', 'act': 'ReLU + Sigmoid output'}

    # ============================================================== 图
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()

    with io.open(os.path.join(HERE, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(R, f, ensure_ascii=False, indent=1)

    # 便于阅读的文本版
    lines = []
    a = lines.append
    a('=' * 70)
    a('特征集消融：RepeatedStratifiedKFold(5 折 x 10 次)，只用训练集')
    a('%-34s %-4s %s' % ('特征集', '维数', '  '.join('k=%-5d' % k for k in KS)))
    for r in abl:
        a('%-34s %-4d %s' % (r['set'], r['n'], '  '.join('%.4f' % v for v in r['acc'])))
    a('')
    a('=' * 70)
    a('KNN 实验结果（训练集 %d 行，测试集 %d 行，特征 %d 个）' % (len(y), len(yte), len(FEATS)))
    a('-' * 70)
    a('%-5s %-12s %-16s %-12s %-10s' % ('k', '测试准确率', '预测耗时(s)', '拟合耗时(s)', '预测为1'))
    for r in knn_rows:
        a('%-5d %-12.4f %-16.6f %-12.6f %-10d'
          % (r['k'], r['acc'], r['med_s'], r['fit_s'], r['n_pos']))
    a('最优 k = %d（准确率优先，耗时作参考；四组耗时几乎相同）' % R['knn_best_k'])
    a('')
    a('=' * 70)
    a('ANN 实验结果  hidden=%s  epochs=%d  batch=%d  L2=0  seed=%d'
      % (HIDDEN, EPOCHS, BATCH, SEED))
    a('-' * 70)
    a('%-9s %-11s %-9s %-10s %-9s %-9s %-8s' %
      ('学习率', '末轮loss', '训练acc', '测试acc', '上升轮次', '上升占比', '训练(s)'))
    for r in ann_rows:
        a('%-9g %-11.4f %-9.4f %-10.4f %-9d %-9.1f%% %-8.2f'
          % (r['lr'], r['loss_last'], r['train_acc'], r['test_acc'],
             r['n_rise'], r['rise_pct'], r['train_s']))
    a('')
    a('稳定性（5 个随机种子 42..46）')
    for s in R['ann_stability']:
        a('  lr=%-8g %.4f ± %.4f   [%.4f, %.4f]  %s'
          % (s['lr'], s['mean'], s['sd'], s['min'], s['max'], s['accs']))
    m = R['mcnemar']
    a('')
    a('McNemar 配对检验：KNN(k=%d) 独对 %d 例，ANN(lr=%g) 独对 %d 例，精确二项 p = %.4f'
      % (m['knn_k'], m['knn_only'], m['ann_lr'], m['ann_only'], m['p']))
    with io.open(os.path.join(HERE, 'results.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


# ================================================================== 图
def make_fig1():
    """2x2：行=训练集/测试集，列=缺失值个数 / 类别取值个数。"""
    cols = ['Pclass', 'Sex', 'Cabin', 'Embarked']       # 类别列：看取值个数
    miss_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']  # 不含 Cabin
    x = np.arange(len(cols))
    xm = np.arange(len(miss_cols))
    w = 0.36
    C_B, C_A = '#d98a7a', '#5b8fb9'

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.2))
    for i, (key, title) in enumerate([('train', '训练集'), ('test', '测试集')]):
        b_m = R['before'][key]['missing']
        a_m = R['after'][key]['missing']
        b_u = R['before'][key]['unique']
        a_u = R['after'][key]['unique']

        ax = axes[i][0]
        ax.bar(xm - w / 2, [b_m[c] for c in miss_cols], w, label='清洗前', color=C_B)
        ax.bar(xm + w / 2, [a_m[c] for c in miss_cols], w, label='清洗后', color=C_A)
        for j, c in enumerate(miss_cols):
            if b_m[c]:
                ax.text(j - w / 2, b_m[c] + 2, str(b_m[c]), ha='center', fontsize=7.5)
            if a_m[c]:
                ax.text(j + w / 2, a_m[c] + 2, str(a_m[c]), ha='center', fontsize=7.5)
        ax.set_xticks(xm)
        ax.set_xticklabels(miss_cols, fontsize=9)
        ax.set_ylabel('缺失个数')
        ax.set_title('%s：缺失值个数（不含 Cabin，其缺失 %d → %d 未插补）'
                     % (title, b_m['Cabin'], a_m['Cabin']), fontsize=9.5)
        ax.legend(fontsize=8, frameon=False, loc='upper right')
        ax.set_ylim(0, max([b_m[c] for c in miss_cols] + [10]) * 1.45)

        ax = axes[i][1]
        ax.bar(x - w / 2, [b_u[c] for c in cols], w, label='清洗前', color=C_B)
        ax.bar(x + w / 2, [a_u[c] for c in cols], w, label='清洗后', color=C_A)
        for j, c in enumerate(cols):
            ax.text(j - w / 2, b_u[c] * 1.08, str(b_u[c]), ha='center', fontsize=7.5)
            ax.text(j + w / 2, a_u[c] * 1.08, str(a_u[c]), ha='center', fontsize=7.5)
        ax.set_yscale('log')
        ax.set_ylim(1.4, max(b_u.values()) * 3.2)
        ax.set_xticks(x)
        ax.set_xticklabels(cols, fontsize=9)
        ax.set_ylabel('不同取值个数（对数刻度）')
        ax.set_title('%s：类别取值个数（空串不计）' % title, fontsize=9.5)
        ax.legend(fontsize=8, frameon=False, loc='upper left')

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig1_cleaning.png'), bbox_inches='tight')
    plt.close(fig)


def make_fig2():
    rows = R['knn']
    ks = [r['k'] for r in rows]
    acc = [r['acc'] for r in rows]
    t = [r['med_s'] * 1000 for r in rows]
    b = R['knn_best_k']

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    ax.plot(ks, acc, 'o-', color='#2f6f9f', lw=1.8, ms=7)
    for k, v in zip(ks, acc):
        ax.annotate('%.4f' % v, (k, v), textcoords='offset points', xytext=(0, 9),
                    ha='center', fontsize=8)
    ax.axvline(b, ls='--', color='#b04a3a', lw=1)
    ax.set_xticks(ks)
    ax.set_xlabel('近邻数 k')
    ax.set_ylabel('测试集准确率')
    ax.set_ylim(min(acc) - 0.02, max(acc) + 0.03)
    ax.set_title('(a) 准确率随 k 的变化（红虚线为最优 k）', fontsize=10)

    ax = axes[1]
    ax.plot(ks, t, 's-', color='#7d6ba8', lw=1.8, ms=7)
    for j, (k, v) in enumerate(zip(ks, t)):
        ax.annotate('%.2f ms' % v, (k, v), textcoords='offset points',
                    xytext=(0, -16) if j == 0 else (0, 9), ha='center', fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlabel('近邻数 k')
    ax.set_ylabel('预测耗时 / 毫秒（300 次重复的中位数）')
    ax.set_title('(b) 预测耗时随 k 的变化', fontsize=10)
    ax.set_ylim(min(t) * 0.9, max(t) * 1.08)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig2_knn.png'), bbox_inches='tight')
    plt.close(fig)


def make_fig3():
    d = R['knn_scan']
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.plot(d['k'], d['cv_acc'], 'o-', color='#3a7d5d', lw=1.6, ms=4)
    ax.axhline(R['majority_rate'], ls=':', color='grey', lw=1.2)
    ax.text(38, R['majority_rate'] + 0.004, '多数类基线 %.3f（全员预测为「未生还」的准确率）'
            % R['majority_rate'], fontsize=7.5, color='grey')
    for k in KS:
        i = d['k'].index(k)
        ax.plot(k, d['cv_acc'][i], 'o', ms=9, mfc='none', mec='#b04a3a', mew=1.6)
    ax.set_xlabel('近邻数 k')
    ax.set_ylabel('5 折交叉验证准确率（5 次重复均值）')
    ax.set_ylim(R['majority_rate'] - 0.02, max(d['cv_acc']) + 0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig3_knn_k_scan.png'), bbox_inches='tight')
    plt.close(fig)


def make_fig4():
    colors = ['#b04a3a', '#c98a2b', '#3a7d5d', '#4a6fa5']
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for (lr_key, loss), c in zip(R['ann_curves'].items(), colors):
        ax.plot(np.arange(1, len(loss) + 1), loss, lw=1.6, color=c,
                label='lr = %s' % lr_key)
    ax.set_xlabel('训练轮次 epoch')
    ax.set_ylabel('训练集损失（二元交叉熵）')
    ax.set_ylim(0.1, 0.9)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig4_ann_loss.png'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    if '--figs-only' in sys.argv:          # 只重画图，不重跑实验
        with io.open(os.path.join(HERE, 'results.json'), encoding='utf-8') as f:
            R.update(json.load(f))
        make_fig1(); make_fig2(); make_fig3(); make_fig4()
    else:
        main()
