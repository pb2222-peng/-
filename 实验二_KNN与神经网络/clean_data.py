# -*- coding: utf-8 -*-
"""
Titanic 训练 / 测试数据清洗模块
===============================

把老师给出的 *污染版* 数据恢复成一份干净、可直接建模的数据。

污染类型（由 EDA 归纳得到）
--------------------------
A. 字符串格式污染
   - 首尾空格 / 多余内部空格        ' male ' , ' S ' , 'F  G73'
   - 大小写不一致                  'MALE', 'Male', 's', 'c'
   - 同义 / 冗长写法              'man', 'woman', 'M', 'F',
                                  'Southampton', 'Cherbourg', 'Queenstown'
B. Pclass 取值被破坏
   - 出现非法取值 'First' / 'Second' / 'Third' / '0' / '4'
   - 注意：文字标签并不可信。例如训练集 idx=250 的 Pclass='Third'，
     但其票价为 93.5、舱位为 B73（B 甲板在数据中 100% 属于 1 等舱），
     说明 'Third' 是被随机替换过的 *错误值*，而不是单纯的格式差异。
     因此所有非 {1,2,3} 的取值一律交给 repair_pclass() 依据 Fare/Cabin 重新推断。
C. 数值越界 / 哨兵值 (sentinel)
   - Age   : -5, 150, 999
   - Fare  : -1, -10, 9999
   - SibSp : -1, 20, 99        （合理上限 8）
   - Parch : -1, 20, 99        （合理上限 6）
D. 文本型缺失占位符
   - Cabin    : 'UNKNOWN'
   - Embarked : 'X'
E. 真实缺失（需要插补）
   - Age 缺失约 20%，Embarked 缺失少量
   - Cabin 缺失约 77%，属原始真实缺失，不做编造式插补，
     而是用 HasCabin / Deck_x / NCabin 等特征表达

清洗流程
--------
 1. 字符串规范化                normalize_strings()
 2. 类别标准化与非法编码还原      standardize_categories()
 3. 数值越界 / 哨兵值 -> NaN      mask_out_of_range()
 4. 交叉字段一致性修复 Pclass     repair_pclass()   （参数只在训练集上拟合）
 5. 迭代式缺失值插补              impute_fit_apply()（模型只在训练集上拟合）
 6. 导出同格式干净表 + 特征矩阵    build_features()

第 4、5 步的统计量 / 模型都只在训练集上估计，再应用到测试集，
因此测试集信息不会回流到训练集，也不存在标签泄漏。
所有修复动作记录在审计日志中。
"""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 全局配置：合法取值域
# --------------------------------------------------------------------------
AGE_MIN, AGE_MAX = 0.0, 100.0     # 人类合理年龄区间
FARE_MIN, FARE_MAX = 0.0, 600.0   # 票价非负；已知最高单票约 512.33，600 为安全上界
SIBS_MAX = 8                      # 同船兄弟姐妹 / 配偶数的合理上限
PARCH_MAX = 6                     # 同船父母 / 子女数的合理上限

DECKS = list('ABCDEFGT')          # 甲板（Cabin 首字母）
CLASSES = (1, 2, 3)

SEX_SYNONYMS = {
    'male': 'male', 'm': 'male', 'man': 'male', 'men': 'male', 'boy': 'male',
    'female': 'female', 'f': 'female', 'woman': 'female', 'women': 'female',
    'girl': 'female',
}
EMBARKED_SYNONYMS = {
    's': 'S', 'southampton': 'S',
    'c': 'C', 'cherbourg': 'C',
    'q': 'Q', 'queenstown': 'Q',
    # 'x' 等视为缺失
}
# 只接受数字形式；文字形式（First/Third/...）视为被破坏的取值，交给 repair_pclass()
PCLASS_NUMERIC = {'1': 1, '2': 2, '3': 3}

MISSING_TOKENS = {'unknown', 'none', 'null', 'nan', 'na', 'n/a', '?', '-', '--',
                  'missing', 'not available', 'unk', 'x'}

REQUIRED_COLS = ['Survived', 'Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
                 'Fare', 'Cabin', 'Embarked']
# Cabin 的缺失是原始真实缺失，不计入「残留缺失」
NON_IMPUTED = ['Cabin']


# ==========================================================================
# 小工具
# ==========================================================================
def _norm_str(v):
    """去首尾空白、把连续空白（含 nbsp）压成一个空格；空串 -> None。"""
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    s = ' '.join(str(v).split())
    return s if s else None


def _is_null(v):
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _looks_like_missing(v):
    return isinstance(v, str) and v.strip().lower() in MISSING_TOKENS


def _n_changed(before, after):
    """统计 before 与 after 之间发生变化的单元格数。"""
    n = 0
    for x, y in zip(before.astype(object).to_numpy(), after.astype(object).to_numpy()):
        if _is_null(x) and _is_null(y):
            continue
        if _is_null(x) != _is_null(y) or str(x) != str(y):
            n += 1
    return n


def _deck_of(v):
    if isinstance(v, str) and v:
        return v[0]
    return None


# ==========================================================================
# 步骤 1：字符串规范化
# ==========================================================================
def normalize_strings(df, log):
    df = df.copy()
    log.append('【步骤1】字符串规范化：去首尾空白 / 压缩连续空白 / Cabin 转大写')
    total = 0
    for c in ['Pclass', 'Sex', 'Cabin', 'Embarked']:
        if c not in df.columns:
            continue
        raw = df[c].copy()
        df[c] = raw.map(_norm_str)
        if c == 'Cabin':
            df[c] = df[c].map(lambda v: v.upper() if isinstance(v, str) else v)
        n = _n_changed(raw, df[c])
        total += n
        if n:
            log.append('        %-9s 修正 %d 个' % (c, n))
    log.append('        合计修正 %d 个单元格（如 " male "、" S "、"F  G73"）' % total)
    return df


# ==========================================================================
# 步骤 2：类别标准化 + 非法编码置空
# ==========================================================================
def standardize_categories(df, log):
    df = df.copy()
    log.append('【步骤2】类别标准化 / 非法编码识别')

    raw = df['Sex'].copy()
    df['Sex'] = raw.map(lambda v: SEX_SYNONYMS.get(str(v).strip().lower())
                        if not _is_null(v) else None)
    unmapped = sorted({str(v) for v in raw if not _is_null(v)
                       and str(v).strip().lower() not in SEX_SYNONYMS})
    log.append('        Sex      : 归并 %d 个单元格 -> {male, female}；未识别取值 %s'
               % (_n_changed(raw, df['Sex']), unmapped))

    raw = df['Embarked'].copy()
    df['Embarked'] = raw.map(lambda v: EMBARKED_SYNONYMS.get(str(v).strip().lower())
                             if not _is_null(v) else None)
    log.append('        Embarked : 归并 %d 个单元格 -> {S, C, Q}（"X" 视为缺失）'
               % _n_changed(raw, df['Embarked']))

    raw = df['Pclass'].copy()
    df['Pclass'] = raw.map(lambda v: PCLASS_NUMERIC.get(str(v).strip())
                           if not _is_null(v) else None)
    bad = sorted({str(v) for v in raw if not _is_null(v)
                  and str(v).strip() not in PCLASS_NUMERIC})
    log.append('        Pclass   : 非法 / 被破坏取值 %s 共 %d 行 -> 待步骤4 依据 Fare+Cabin 重新推断'
               % (bad, int(df['Pclass'].isna().sum())))

    raw = df['Cabin'].copy()
    df['Cabin'] = raw.map(lambda v: None if _looks_like_missing(v) else v)
    n = _n_changed(raw, df['Cabin'])
    if n:
        log.append('        Cabin    : 文本占位符（"UNKNOWN" 等）%d 个 -> 置为缺失' % n)

    return df


# ==========================================================================
# 步骤 3：数值越界 / 哨兵值 -> NaN
# ==========================================================================
def mask_out_of_range(df, log):
    df = df.copy()
    log.append('【步骤3】数值越界 / 哨兵值检测（依据物理合理性与数据支撑）')
    rules = [
        ('Age', '(0, 100]', lambda s: s.between(AGE_MIN, AGE_MAX, inclusive='right')),
        ('Fare', '[0, 600]', lambda s: s.between(FARE_MIN, FARE_MAX, inclusive='both')),
        ('SibSp', '[0, 8]', lambda s: s.between(0, SIBS_MAX, inclusive='both')),
        ('Parch', '[0, 6]', lambda s: s.between(0, PARCH_MAX, inclusive='both')),
    ]
    for col, desc, ok in rules:
        s = pd.to_numeric(df[col], errors='coerce').astype(float)
        bad = s.notna() & ~ok(s)
        if bad.any():
            log.append('        %-6s 合法%s：置空 %d 个，原取值 %s'
                       % (col, desc, int(bad.sum()), sorted({float(x) for x in s[bad]})))
        else:
            log.append('        %-6s 合法%s：无异常' % (col, desc))
        s[bad] = np.nan
        df[col] = s
    return df


# ==========================================================================
# 步骤 4：交叉字段一致性 —— 修复 Pclass
# ==========================================================================
def fare_per_person(df):
    """票价按「票」计价，大家庭共享一张票，换算成人均票价后才能跨等级比较。"""
    persons = (df['SibSp'].fillna(0) + df['Parch'].fillna(0) + 1).replace(0, 1)
    return df['Fare'] / persons


def fit_pclass_repair(df, log):
    """
    在「Pclass 合法」的行上估计两组描述性参数：
      * 各等级 log1p(人均票价) 的高斯分布  (mu, sd)
      * 各等级的甲板分布 P(deck | class)   （拉普拉斯平滑）
    依据：
      - 各等级人均票价分布几乎不重叠（1 等 > 2 等 > 3 等）；
      - Cabin 记录率 1 等约 81%、2 等约 8%、3 等约 3%；
        且甲板与舱级高度绑定（A/B/C 甲板只出现在 1 等）。
    """
    fpp = fare_per_person(df)
    clean = df['Pclass'].notna() & fpp.notna() & (fpp >= 0)
    lf = np.log1p(fpp[clean])
    cls = df.loc[clean, 'Pclass']

    mu, sd = {}, {}
    for k in CLASSES:
        v = lf[cls == k]
        mu[k], sd[k] = float(v.mean()), float(v.std())

    deck = df['Cabin'].map(_deck_of)
    alpha = 1.0
    p_deck = {}
    for k in CLASSES:
        sel = cls == k
        n_k = int(sel.sum())
        cnt = deck.loc[clean][sel].value_counts()
        p_deck[k] = {d: (int(cnt.get(d, 0)) + alpha) / (n_k + alpha * len(DECKS))
                     for d in DECKS}

    log.append('        拟合样本 %d 行（仅用训练集合法行）' % int(clean.sum()))
    log.append('        log1p(人均票价) 高斯参数 μ=%s  σ=%s'
               % ({k: round(mu[k], 3) for k in mu}, {k: round(sd[k], 3) for k in sd}))
    return {'mu': mu, 'sd': sd, 'p_deck': p_deck, 'alpha': alpha}


def apply_pclass_repair(df, params, log, tag):
    df = df.copy()
    bad_idx = df.index[df['Pclass'].isna()]
    if len(bad_idx) == 0:
        df['Pclass'] = df['Pclass'].astype(int)
        return df

    fpp = fare_per_person(df)
    deck = df['Cabin'].map(_deck_of)
    mu, sd, p_deck, alpha = params['mu'], params['sd'], params['p_deck'], params['alpha']

    if tag:
        log.append('【步骤4】Pclass 交叉字段一致性修复 —— %s' % tag)
    for idx in bad_idx:
        f, d = fpp.loc[idx], deck.loc[idx]
        scores = {}
        for k in CLASSES:
            s = 0.0
            if pd.notna(f) and f >= 0:
                z = (np.log1p(f) - mu[k]) / sd[k]
                s += -0.5 * z * z - np.log(sd[k])              # 人均票价似然
            if d is not None:
                s += np.log(p_deck[k].get(d, alpha / 100.0))   # 甲板似然
            scores[k] = s
        best = max(scores, key=scores.get)
        df.loc[idx, 'Pclass'] = best
        log.append('        %s idx=%-4s 人均票价=%-8s Cabin=%-9s -> Pclass=%d   [score 1/2/3 = %.2f / %.2f / %.2f]'
                   % (tag, idx, ('%.2f' % f) if pd.notna(f) else 'NaN',
                      d if d else '-', best, scores[1], scores[2], scores[3]))

    df['Pclass'] = df['Pclass'].astype(int)
    log.append('        %s 共修复 %d 行；修复后等级分布 %s'
               % (tag, len(bad_idx), df['Pclass'].value_counts().sort_index().to_dict()))
    return df


# ==========================================================================
# 步骤 5：迭代式缺失值插补（模型只在训练集拟合，不适用标签）
# ==========================================================================
def _impute_design(df):
    """插补模型的设计矩阵（不使用 Survived，避免标签泄漏）。"""
    X = pd.DataFrame(index=df.index)
    X['Pclass'] = df['Pclass'].astype(float)
    X['SexM'] = (df['Sex'] == 'male').astype(float)
    X['SibSp'] = df['SibSp']
    X['Parch'] = df['Parch']
    X['FamSize'] = df['SibSp'].fillna(0) + df['Parch'].fillna(0) + 1
    X['Age'] = df['Age']
    X['logFare'] = np.log1p(df['Fare'].clip(lower=0))
    first = df['Cabin'].map(lambda v: _deck_of(v) or '')
    X['HasCabin'] = (first != '').astype(float)
    for d in DECKS:
        X['Deck_' + d] = (first == d).astype(float)
    emb = df['Embarked'].fillna('__NA__')
    for e in ['C', 'Q', 'S']:
        X['Emb_' + e] = (emb == e).astype(float)
    X['Emb_NA'] = (emb == '__NA__').astype(float)
    return X


def _clip_pred(t, pred):
    if t == 'SibSp':
        return np.clip(np.round(pred), 0, SIBS_MAX)
    if t == 'Parch':
        return np.clip(np.round(pred), 0, PARCH_MAX)
    if t == 'Age':
        return np.clip(np.round(pred, 1), AGE_MIN + 0.1, AGE_MAX)
    if t == 'Fare':
        return np.clip(pred, FARE_MIN, FARE_MAX)
    return pred


def impute_fit_apply(tr, te, log, n_rounds=2, random_state=0):
    """
    迭代插补：在「该字段已知的训练行」上训练 HistGradientBoosting，
    同时填补训练集与测试集的缺失；多轮迭代互相利用插补结果。
    HistGradientBoosting 原生支持 NaN 输入，无需先做单变量填充。
    """
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)

    log.append('【步骤5】迭代式缺失值插补（HistGradientBoosting，%d 轮，模型仅在训练集拟合）'
               % n_rounds)
    targets = ['Age', 'Fare', 'SibSp', 'Parch', 'Embarked']

    for rnd in range(n_rounds):
        Xtr, Xte = _impute_design(tr), _impute_design(te)
        for t in targets:
            m_tr, m_te = tr[t].isna(), te[t].isna()
            if not m_tr.any() and not m_te.any():
                continue
            obs = ~m_tr
            if int(obs.sum()) < 30:
                log.append('        第%d轮 %-9s 跳过（训练集已知样本不足）' % (rnd + 1, t))
                continue
            if t == 'Embarked':
                model = HistGradientBoostingClassifier(random_state=random_state)
                model.fit(Xtr[obs], tr.loc[obs, t])
            else:
                model = HistGradientBoostingRegressor(random_state=random_state)
                model.fit(Xtr[obs], tr.loc[obs, t].astype(float))

            def _fill(frame, Xf, miss):
                if not miss.any():
                    return
                p = model.predict(Xf[miss])
                frame.loc[miss, t] = p if t == 'Embarked' else _clip_pred(t, p)

            _fill(tr, Xtr, m_tr)
            _fill(te, Xte, m_te)
            log.append('        第%d轮 %-9s 训练样本 %d；填补 训练集 %d 个 / 测试集 %d 个'
                       % (rnd + 1, t, int(obs.sum()), int(m_tr.sum()), int(m_te.sum())))

    for f in (tr, te):
        f['SibSp'] = f['SibSp'].round().astype(int)
        f['Parch'] = f['Parch'].round().astype(int)
    return tr, te


# ==========================================================================
# 步骤 6：特征工程
# ==========================================================================
def build_features(df):
    """构造建模用设计矩阵（含关键交互项）。"""
    X = pd.DataFrame(index=df.index)

    X['Sex_female'] = (df['Sex'] == 'female').astype(float)

    pc = df['Pclass'].astype(int)
    for k in CLASSES:
        X['Pclass_%d' % k] = (pc == k).astype(float)

    # 最关键的交互：性别 x 舱级（"女士优先" 在不同舱级的兑现程度完全不同）
    X['F_x_P1'] = X['Sex_female'] * X['Pclass_1']
    X['F_x_P2'] = X['Sex_female'] * X['Pclass_2']
    X['F_x_P3'] = X['Sex_female'] * X['Pclass_3']

    fam = (df['SibSp'] + df['Parch'] + 1).astype(float)
    X['FamilySize'] = fam
    X['IsAlone'] = (fam == 1).astype(float)
    X['SibSp'] = df['SibSp'].astype(float)
    X['Parch'] = df['Parch'].astype(float)
    # 家庭规模的影响随舱级而变：三等舱的大家庭生还率极低（交叉验证中稳定有效）
    X['Fam_x_P3'] = fam * X['Pclass_3']

    X['Age'] = df['Age'].astype(float)
    X['Age_was_missing'] = df['Age_was_missing'].astype(float)
    X['IsChild'] = (df['Age'] < 12).astype(float)
    X['Child_x_Male'] = X['IsChild'] * (1.0 - X['Sex_female'])

    X['logFare'] = np.log1p(df['Fare'].astype(float).clip(lower=0))
    X['logFarePerPerson'] = np.log1p((df['Fare'] / fam.replace(0, 1)).clip(lower=0))
    X['Fare_was_invalid'] = df['Fare_was_invalid'].astype(float)
    X['Sex_female_x_logFare'] = X['Sex_female'] * X['logFare']

    first = df['Cabin'].map(lambda v: _deck_of(v) or '')
    X['HasCabin'] = (first != '').astype(float)
    for d in DECKS:
        X['Deck_' + d] = (first == d).astype(float)
    X['NCabin'] = df['Cabin'].map(
        lambda v: len(str(v).split()) if isinstance(v, str) and v else 0).astype(float)

    for e in ['C', 'Q']:                       # S 作为基准类
        X['Emb_' + e] = (df['Embarked'] == e).astype(float)

    return X


# ==========================================================================
# 主流程
# ==========================================================================
def prepare(df_raw, log):
    df = normalize_strings(df_raw, log)
    df = standardize_categories(df, log)
    df = mask_out_of_range(df, log)
    # 越界值置空之后再记录「是否曾被污染 / 缺失」，供特征工程使用
    df['Age_was_missing'] = df['Age'].isna().astype(int)
    df['Fare_was_invalid'] = (df['Fare'].isna() | (df['Fare'] <= 0)).astype(int)
    return df


def export_same_format(df, path, with_label):
    """导出与原始 csv 完全相同列结构的干净表。"""
    cols = list(REQUIRED_COLS) if with_label else [c for c in REQUIRED_COLS if c != 'Survived']
    o = pd.DataFrame(index=df.index)
    if with_label:
        o['Survived'] = df['Survived'].astype(int)
    o['Pclass'] = df['Pclass'].astype(int)
    o['Sex'] = df['Sex']
    o['Age'] = df['Age'].round(1)
    o['SibSp'] = df['SibSp'].astype(int)
    o['Parch'] = df['Parch'].astype(int)
    o['Fare'] = df['Fare'].round(4)
    o['Cabin'] = df['Cabin'].fillna('')
    o['Embarked'] = df['Embarked']
    o = o[cols]
    o.to_csv(path, index=False, encoding='utf-8')
    return o


def _resolve_raw_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in [os.path.dirname(here), here]:
        if os.path.exists(os.path.join(cand, 'titanic_student_train_polluted.csv')):
            return cand
    return os.path.dirname(here)


def load_clean(raw_dir=None, log=None, save=True):
    """供建模脚本调用：返回 (train_clean, test_clean)。"""
    raw_dir = raw_dir or _resolve_raw_dir()
    out_dir = os.path.join(raw_dir, 'submission')
    os.makedirs(out_dir, exist_ok=True)
    own_log = log is None
    log = log if log is not None else []

    tr_raw = pd.read_csv(os.path.join(raw_dir, 'titanic_student_train_polluted.csv'))
    te_raw = pd.read_csv(os.path.join(raw_dir, 'titanic_student_test_polluted.csv'))

    if own_log:
        log += ['=' * 78, 'Titanic 数据清洗审计日志', '=' * 78,
                '训练集 %d 行 × %d 列；测试集 %d 行 × %d 列'
                % (tr_raw.shape[0], tr_raw.shape[1], te_raw.shape[0], te_raw.shape[1]), '']

    log.append('>>> 训练集 <<<')
    tr = prepare(tr_raw, log)
    log.append('')
    log.append('>>> 测试集 <<<')
    te = prepare(te_raw, log)
    log.append('')

    # 步骤 4：统计量只在训练集上估计，再同时修复两边
    params = fit_pclass_repair(tr, log)
    tr = apply_pclass_repair(tr, params, log, '训练集')
    te = apply_pclass_repair(te, params, log, '测试集')

    # 步骤 5：插补模型只在训练集上拟合，再同时填补两边
    tr, te = impute_fit_apply(tr, te, log)

    if save:
        export_same_format(tr, os.path.join(out_dir, 'titanic_student_train_cleaned.csv'), True)
        export_same_format(te, os.path.join(out_dir, 'titanic_student_test_cleaned.csv'), False)
        build_features(tr).to_csv(os.path.join(out_dir, 'titanic_student_train_features.csv'),
                                  index=False, encoding='utf-8')
        build_features(te).to_csv(os.path.join(out_dir, 'titanic_student_test_features.csv'),
                                  index=False, encoding='utf-8')

        def residual(f, label):
            cols = [c for c in REQUIRED_COLS if c not in NON_IMPUTED]
            if not label:
                cols = [c for c in cols if c != 'Survived']
            return int(f[cols].isna().sum().sum())

        log.append('')
        log.append('【结果】清洗后残留缺失（不含 Cabin）：训练集 %d 个，测试集 %d 个'
                   % (residual(tr, True), residual(te, False)))
        log.append('        Cabin 的缺失属原始真实缺失（训练集 %.1f%%、测试集 %.1f%%），'
                   % (tr_raw['Cabin'].isna().mean() * 100, te_raw['Cabin'].isna().mean() * 100))
        log.append('        不做编造式插补，改用 HasCabin / Deck_x / NCabin 特征表达。')
        log.append('        清洗后训练集 Survived 分布：%s'
                   % tr['Survived'].value_counts().to_dict())
        log.append('        清洗后训练集 Pclass 分布：%s'
                   % tr['Pclass'].value_counts().sort_index().to_dict())
        log.append('        清洗后测试集 Pclass 分布：%s'
                   % te['Pclass'].value_counts().sort_index().to_dict())
        log.append('')
        log.append('输出：titanic_student_train_cleaned.csv / titanic_student_test_cleaned.csv')
        log.append('      titanic_student_train_features.csv / titanic_student_test_features.csv')

        with io.open(os.path.join(out_dir, 'cleaning_audit.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(log))

    return tr, te


if __name__ == '__main__':
    _log = []
    load_clean(log=_log)
    print('\n'.join(_log))
