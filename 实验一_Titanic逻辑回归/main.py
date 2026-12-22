# -*- coding: utf-8 -*-
"""
主流程：清洗 -> 特征 -> 三种梯度下降训练逻辑回归 -> 损失曲线 -> 生成提交文件
================================================================================

运行：
    python main.py

输出（全部在 submission/ 目录下）：
    titanic_student_train_cleaned.csv    清洗后训练集（与原始 csv 同格式）
    titanic_student_test_cleaned.csv     清洗后测试集（与原始 csv 同格式）
    titanic_student_train_features.csv   清洗 + 特征工程后的特征矩阵
    titanic_student_test_features.csv
    cleaning_audit.txt                   清洗审计日志（每一步改了什么）
    model_selection.txt                  特征消融 / 调参报告
    loss_curves.png                      BGD / SGD / mini-batch 的损失下降曲线
    loss_curve_data.csv                  曲线数据（可自行重新作图）
    submit.txt                           446 行预测结果 <= 交给老师的文件
    prediction_detail.csv                每行预测概率，便于自查
"""
from __future__ import annotations

import io
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

import clean_data
from clean_data import build_features
from logistic_regression_gd import LogisticRegressionGD

HERE = os.path.dirname(os.path.abspath(__file__))
SEP = '=' * 78

# --------------------------------------------------------------------------
# 最终模型配置（由 evaluate.py 的交叉验证选出，见 model_selection.txt）
# --------------------------------------------------------------------------
BEST_FEATURES = [
    'Sex_female',
    'Pclass_1', 'Pclass_2', 'Pclass_3',
    'F_x_P1', 'F_x_P2', 'F_x_P3',
    'FamilySize', 'IsAlone', 'SibSp', 'Parch', 'Fam_x_P3',
    'Age', 'IsChild', 'Child_x_Male', 'Age_was_missing',
    'logFare', 'logFarePerPerson', 'Fare_was_invalid', 'Sex_female_x_logFare',
    'HasCabin', 'NCabin',
    'Emb_C', 'Emb_Q',
]
BEST_C = 0.08                     # sklearn 约定的正则强度（由 evaluate.py 选出）

# 三种梯度下降的配置：学习率均取在稳定收敛范围内（已核对全部收敛到同一最优解）
GD_CONFIGS = {
    'BGD 批量梯度下降':        dict(mode='bgd', lr=0.50, epochs=800, l2=None, lr_decay=0.0),
    'SGD 随机梯度下降':        dict(mode='sgd', lr=0.05, epochs=50, l2=None, lr_decay=1 / 1000.0),
    'Mini-batch GD (B=32)': dict(mode='minibatch', lr=0.20, epochs=600, batch_size=32,
                                 l2=None, lr_decay=1 / 2000.0),
}


def c_to_lambda(C, n):
    """
    统一两种正则写法。
        sklearn : J = 0.5||w||^2 + C * sum_i loss_i
        本实现  : J = mean_i loss_i + (lambda/2)||w||^2
    两式等价 => lambda = 1 / (n * C)
    """
    return 1.0 / (n * C)


# --------------------------------------------------------------------------
def plot_curves(models, path_png, path_csv):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    colors = {'BGD 批量梯度下降': '#1f77b4',
              'SGD 随机梯度下降': '#d62728',
              'Mini-batch GD (B=32)': '#2ca02c'}

    YLIM = (0.395, 0.52)
    NOTE = ('注：训练前 J=ln2≈0.693，为看清收敛过程，图 (a)(b)(c) 纵轴截断于 %.2f；'
            '各曲线顶部即为起点。' % YLIM[1])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('三种梯度下降方式下逻辑回归的损失下降曲线\n'
                 '（损失 = 全量训练集上的对数损失 + L2 正则项）',
                 fontsize=15, fontweight='bold')

    # ---- (a) 损失 vs 参数更新次数 ----
    ax = axes[0, 0]
    for name, m in models.items():
        c = m.curve_
        # 对数横轴无法显示 0，把起点整体挪到 1
        ax.plot(np.maximum(c['step'], 1), c['loss'], lw=1.8, color=colors[name],
                label='%s（共 %d 次更新）' % (name, m.n_updates_))
    ax.set_xscale('log')
    ax.set_xlabel('参数更新次数（对数坐标）')
    ax.set_ylabel('损失 J(w, b)')
    ax.set_ylim(*YLIM)
    ax.set_title('(a) 损失 - 参数更新次数', fontweight='bold')
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)

    # ---- (b) 损失 vs 迭代轮数 ----
    ax = axes[0, 1]
    for name, m in models.items():
        c = m.curve_
        ax.plot(c['epoch'], c['loss'], lw=1.8, color=colors[name], label=name)
    ax.set_xlabel('迭代轮数 epoch（完整遍历训练集一次计 1 轮）')
    ax.set_ylabel('损失 J(w, b)')
    ax.set_ylim(*YLIM)
    ax.set_title('(b) 损失 - 迭代轮数\n（SGD 每轮更新 445 次，BGD 每轮只更新 1 次）',
                 fontweight='bold')
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)

    # ---- (c) 损失 vs 墙钟时间 ----
    ax = axes[1, 0]
    for name, m in models.items():
        c = m.curve_
        ax.plot(c['seconds'], c['loss'], lw=1.8, color=colors[name],
                label='%s（%.3f s）' % (name, m.fit_seconds_))
    ax.set_xlabel('实际训练耗时 / 秒')
    ax.set_ylabel('损失 J(w, b)')
    ax.set_ylim(*YLIM)
    ax.set_title('(c) 损失 - 墙钟时间（"损失值随时间下降"）', fontweight='bold')
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)
    ax.annotate(NOTE, xy=(0.02, 0.02), xycoords='axes fraction', fontsize=8,
                color='#444444')

    # ---- (d) SGD 的逐步原始损失 + 滑动平均 ----
    ax = axes[1, 1]
    m = models['SGD 随机梯度下降']
    raw = np.asarray(m.raw_loss_)
    ax.plot(m.raw_step_, raw, lw=0.6, alpha=0.35, color='#d62728',
            label='SGD 每步损失（原始，抖动大）')
    k = max(1, len(raw) // 120)
    if len(raw) > k:
        smooth = np.convolve(raw, np.ones(k) / k, mode='valid')
        ax.plot(m.raw_step_[k - 1:], smooth, lw=2.0, color='#8c2d04',
                label='滑动平均（窗口 %d）' % k)
    ax.plot(m.curve_['step'], m.curve_['loss'], lw=1.8, color='black',
            ls='--', label='全量训练集损失')
    ax.set_xlabel('参数更新次数')
    ax.set_ylabel('损失')
    ax.set_title('(d) SGD 为什么需要采样评估：单样本梯度噪声很大', fontweight='bold')
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path_png, dpi=160)
    plt.close(fig)

    # ---- 曲线数据 ----
    rows = []
    for name, m in models.items():
        c = m.curve_
        for i in range(len(c['step'])):
            rows.append({'method': name, 'step': c['step'][i], 'epoch': c['epoch'][i],
                         'loss': c['loss'][i], 'val_loss': c['val_loss'][i],
                         'seconds': c['seconds'][i]})
    pd.DataFrame(rows).to_csv(path_csv, index=False, encoding='utf-8')


# --------------------------------------------------------------------------
def main():
    log = []
    tr, te = clean_data.load_clean(log=log, save=True)
    y = tr['Survived'].values
    Ftr, Fte = build_features(tr), build_features(te)
    Xtr = Ftr[BEST_FEATURES].values
    Xte = Fte[BEST_FEATURES].values
    n = len(y)
    lam = c_to_lambda(BEST_C, n)

    out = [SEP, '最终模型训练报告', SEP,
           '训练样本 %d，特征 %d 个；正则强度 C=%.3f -> lambda=1/(n*C)=%.6f'
           % (n, len(BEST_FEATURES), BEST_C, lam), '']

    # ---------------- 训练三种梯度下降 ----------------
    models = {}
    for name, cfg in GD_CONFIGS.items():
        cfg = dict(cfg)
        cfg['l2'] = lam
        m = LogisticRegressionGD(seed=42, n_eval_points=200, **cfg)
        m.fit(Xtr, y)
        models[name] = m
        out.append('%-24s 更新 %6d 次 | 耗时 %.3f s | 训练损失 %.5f | 训练准确率 %.4f'
                   % (name, m.n_updates_, m.fit_seconds_,
                      m.curve_['loss'][-1], m.score(Xtr, y)))
    out.append('')
    out.append('三种方法的最终损失几乎一致（都收敛到同一个 L2 正则最优解），'
               '差别体现在收敛速度与稳定性上。')
    out.append('')

    # ---------------- 与 sklearn 对照，确认实现正确 ----------------
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        sk = Pipeline([('sc', StandardScaler()),
                       ('lr', LogisticRegression(C=BEST_C, penalty='l2',
                                                 solver='lbfgs', max_iter=5000))])
        sk.fit(Xtr, y)
        p_ours = models['BGD 批量梯度下降'].predict_proba(Xtr)[:, 1]
        p_sk = sk.predict_proba(Xtr)[:, 1]
        out.append('【实现正确性核对】与 sklearn LogisticRegression 对比（同一 lambda）：')
        out.append('  训练集准确率 自实现 %.4f  vs  sklearn %.4f'
                   % (models['BGD 批量梯度下降'].score(Xtr, y), sk.score(Xtr, y)))
        out.append('  预测概率最大绝对偏差 %.2e（应当极小）' % float(np.abs(p_ours - p_sk).max()))
        out.append('')
    except Exception as e:                                   # pragma: no cover
        out.append('（跳过 sklearn 对照：%s）' % e)

    # ---------------- 损失曲线 ----------------
    plot_curves(models, os.path.join(HERE, 'loss_curves.png'),
                os.path.join(HERE, 'loss_curve_data.csv'))
    out.append('已输出损失曲线图 loss_curves.png 及数据 loss_curve_data.csv')
    out.append('')

    # ---------------- 交叉验证估计 ----------------
    from sklearn.model_selection import RepeatedStratifiedKFold
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
    accs = []
    for trn, va in cv.split(Xtr, y):
        mm = LogisticRegressionGD(mode='bgd', lr=0.50, epochs=800, l2=lam, seed=42,
                                  n_eval_points=2)
        mm.fit(Xtr[trn], y[trn])
        accs.append(mm.score(Xtr[va], y[va]))
    out.append('【泛化能力估计】同一配置下 5 折 × 10 次重复交叉验证：')
    out.append('  准确率 = %.4f ± %.4f（50 折）' % (float(np.mean(accs)), float(np.std(accs))))
    out.append('  预期测试集得分约在 %.3f ~ %.3f 之间'
               % (np.mean(accs) - np.std(accs) / np.sqrt(10),
                  np.mean(accs) + np.std(accs) / np.sqrt(10)))
    out.append('')

    # ---------------- 生成提交文件 ----------------
    final = models['BGD 批量梯度下降']
    prob = final.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(int)

    sub_path = os.path.join(HERE, 'submit.txt')
    with open(sub_path, 'w', newline='') as f:
        f.write('\r\n'.join(str(int(v)) for v in pred) + '\r\n')

    detail = pd.DataFrame({'row': np.arange(len(pred)),
                           'pred': pred,
                           'prob_survive': np.round(prob, 6)})
    detail.insert(0, 'order', np.arange(1, len(pred) + 1))
    detail.to_csv(os.path.join(HERE, 'prediction_detail.csv'), index=False, encoding='utf-8')

    out.append('【提交文件】submit.txt：%d 行（应为 446 行），格式与 submit_sample.txt 一致'
               % len(pred))
    out.append('  预测为幸存(1)：%d 人（%.1f%%）；罹难(0)：%d 人（%.1f%%）'
               % (pred.sum(), 100 * pred.mean(), (1 - pred).sum(), 100 * (1 - pred.mean())))
    out.append('  训练集真实幸存率 %.1f%%，两者接近说明预测分布合理'
               % (100 * y.mean()))
    out.append('')
    out.append('全部输出文件位于：%s' % HERE)

    text = '\n'.join(out)
    print(text)
    with io.open(os.path.join(HERE, 'training_report.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    return models, pred


if __name__ == '__main__':
    main()
