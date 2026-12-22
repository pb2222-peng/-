# -*- coding: utf-8 -*-
"""
模型选择：清洗效果验证 + 特征消融 + 正则强度调参
================================================

评价方式：重复分层 K 折交叉验证
    RepeatedStratifiedKFold(n_splits=5, n_repeats=8) -> 40 个验证折，
    在 445 条训练样本上给出均值和标准差，避免单次划分的偶然性。

说明：本脚本用 sklearn 的 LogisticRegression(lbfgs, L2) 做 *选择*，
      因为它与我们自实现的 BGD 收敛到同一个最优解，但速度快得多。
      最终提交模型仍由 self-implemented 的三种梯度下降训练（见 main.py），
      并在 main.py 中核对两者得分一致。
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import clean_data
from clean_data import build_features

warnings.filterwarnings('ignore')
SEP = '=' * 78

# --------------------------------------------------------------------------
# 特征集合定义
# --------------------------------------------------------------------------
BASE = ['Sex_female', 'Pclass_1', 'Pclass_2', 'Pclass_3', 'Age', 'SibSp',
        'Parch', 'logFare', 'Emb_C', 'Emb_Q']
INTER = ['F_x_P1', 'F_x_P2', 'F_x_P3']
FAMILY = ['FamilySize', 'IsAlone']
CABIN = ['HasCabin', 'Deck_A', 'Deck_B', 'Deck_C', 'Deck_D', 'Deck_E',
         'Deck_F', 'Deck_G', 'Deck_T', 'NCabin']
EXTRA = ['logFarePerPerson', 'IsChild', 'Child_x_Male', 'Age_was_missing',
         'Fare_was_invalid', 'Sex_female_x_logFare']

FEATURE_SETS = {
    'S0 仅清洗(无交互/无特征工程)': BASE,
    'S1 +性别x舱级交互': BASE + INTER,
    'S2 +家庭规模': BASE + INTER + FAMILY,
    'S3 +客舱信息(Deck)': BASE + INTER + FAMILY + CABIN,
    'S4 全量(再+人均票价/儿童/缺失标记)': BASE + INTER + FAMILY + CABIN + EXTRA,
    'S5 全量但去掉 Deck': BASE + INTER + FAMILY + EXTRA + ['HasCabin', 'NCabin'],
    'S6 全量但去掉交互': BASE + FAMILY + CABIN + EXTRA,
    'S7 最终选定 = S5 + 家庭规模x三等舱':
        BASE + INTER + FAMILY + EXTRA + ['HasCabin', 'NCabin', 'Fam_x_P3'],
}


def cv_score(X, y, C=1.0, n_splits=5, n_repeats=8, seed=0):
    """返回 (平均准确率, 标准差, 平均AUC)。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=seed)
    accs, aucs = [], []
    for tr, va in cv.split(X, y):
        pipe = Pipeline([
            ('sc', StandardScaler()),
            ('lr', LogisticRegression(C=C, penalty='l2', solver='lbfgs',
                                      max_iter=5000)),
        ])
        pipe.fit(X[tr], y[tr])
        accs.append(pipe.score(X[va], y[va]))
        aucs.append(_auc(y[va], pipe.predict_proba(X[va])[:, 1]))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(aucs))


def _auc(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    order = np.argsort(p)
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --------------------------------------------------------------------------
# 未清洗基线：用来量化「数据清洗」本身带来的收益
# --------------------------------------------------------------------------
def unclean_baseline():
    raw_dir = clean_data._resolve_raw_dir()
    import os
    tr = pd.read_csv(os.path.join(raw_dir, 'titanic_student_train_polluted.csv'))
    X = pd.DataFrame(index=tr.index)
    X['Sex'] = (tr['Sex'].astype(str).str.strip().str.lower()
                .str[0].map({'m': 1.0, 'f': 0.0}))
    X['Sex'] = X['Sex'].fillna(0.0)
    X['Pclass'] = pd.to_numeric(tr['Pclass'], errors='coerce')
    X['Pclass'] = X['Pclass'].fillna(X['Pclass'].median())
    for c in ['Age', 'Fare', 'SibSp', 'Parch']:
        s = pd.to_numeric(tr[c], errors='coerce')
        s = s.where(s.between(s.quantile(.01), s.quantile(.99)))   # 只做最粗暴的截断
        X[c] = s.fillna(s.median())
    emb = tr['Embarked'].astype(str).str.strip().str.upper().str[0]
    X['Emb_C'] = (emb == 'C').astype(float)
    X['Emb_Q'] = (emb == 'Q').astype(float)
    return X, tr['Survived'].values


# --------------------------------------------------------------------------
def main():
    log = []
    tr, te = clean_data.load_clean(log=log, save=False)
    y = tr['Survived'].values
    Ftr, Fte = build_features(tr), build_features(te)

    out = [SEP, '模型选择报告', SEP,
           '训练集 %d 行，正例比例 %.3f；交叉验证 = RepeatedStratifiedKFold(5 折 × 8 次)'
           % (len(y), y.mean()),
           '评价指标：准确率 / AUC', '']

    # ---------------- 1. 清洗本身的收益 ----------------
    Xraw, yraw = unclean_baseline()
    a_raw = cv_score(Xraw, yraw)
    out.append('【1】数据清洗的收益（同一套重复交叉验证）')
    out.append('  %-34s 准确率 %.4f ± %.4f   AUC %.4f'
               % ('未清洗（原始值 + 中位数填充）', a_raw[0], a_raw[1], a_raw[2]))

    # ---------------- 2. 特征消融 ----------------
    out.append('')
    out.append('【2】特征消融（均为清洗后数据，C=1.0）')
    results = {}
    for name, cols in FEATURE_SETS.items():
        acc, sd, auc = cv_score(Ftr[cols].values, y)
        results[name] = (acc, sd, auc, cols)
        out.append('  %-34s 准确率 %.4f ± %.4f   AUC %.4f   (特征数 %2d)'
                   % (name, acc, sd, auc, len(cols)))
    best_name = max(results, key=lambda k: results[k][0])
    best_cols = results[best_name][3]
    out.append('  -> 最优特征集：%s' % best_name)
    out.append('     （清洗前 %.4f -> 清洗+特征工程后 %.4f，提升 %.4f）'
               % (a_raw[0], results[best_name][0], results[best_name][0] - a_raw[0]))

    # ---------------- 3. 正则强度调参 ----------------
    out.append('')
    out.append('【3】L2 正则强度 C 调参（C 越小正则越强；lambda = 1/C）')
    out.append('     每个 C 取 3 个随机种子的平均，避免被单次划分的噪声带偏')
    grid = [0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 5.0]
    seeds = (0, 1, 2)
    rows = []
    for C in grid:
        res = [cv_score(Ftr[best_cols].values, y, C=C, seed=s) for s in seeds]
        acc, sd = float(np.mean([r[0] for r in res])), float(np.mean([r[1] for r in res]))
        auc = float(np.mean([r[2] for r in res]))
        rows.append((C, acc, sd, auc))
        out.append('  C=%-7s 准确率 %.4f ± %.4f   AUC %.4f' % (C, acc, sd, auc))
    best_C = max(rows, key=lambda r: r[1])[0]
    out.append('  -> 最优 C = %s（lambda = %.3f）' % (best_C, 1.0 / best_C))

    # ---------------- 4. 最终配置 ----------------
    out.append('')
    out.append('【4】最终配置')
    out.append('  特征集 : %s' % best_name)
    out.append('  特征列 : %s' % ', '.join(best_cols))
    out.append('  C      : %s  (lambda = %.3f)' % (best_C, 1.0 / best_C))
    final = cv_score(Ftr[best_cols].values, y, C=best_C)
    out.append('  交叉验证得分（seed=0）：准确率 %.4f ± %.4f，AUC %.4f'
               % (final[0], final[1], final[2]))

    text = '\n'.join(out)
    print(text)
    import os
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'model_selection.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    return best_cols, best_C


if __name__ == '__main__':
    main()
