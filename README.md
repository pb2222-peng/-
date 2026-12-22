<div align="center">

# 数据分析方法 · 四次实验代码

**对外经济贸易大学 · 2026 年秋季学期**

彭博 · 学号 202610411413 · 人工智能与数据科学学院

![Python](https://img.shields.io/badge/Python-3.11.5-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?logo=scikit-learn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0--cpu-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26.4-013243?logo=numpy&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%2011%20·%20CPU-lightgrey)

</div>

---

本仓库是《数据分析方法》课程四次课堂实验的代码、结果与说明。
四次实验从经典的表格数据（泰坦尼克号）出发，逐步走向图像分类与时序预测，
每一次都围绕同一个问题：**在数据受限时，如何把模型做到最好**。

## 目录

- [实验总览](#实验总览)
- [目录结构](#目录结构)
- [实验一 · Titanic 数据处理与逻辑回归](#实验一--titanic-数据处理与逻辑回归)
- [实验二 · Titanic 的 KNN 与神经网络](#实验二--titanic-的-knn-与神经网络)
- [实验三 · 长尾图像分类](#实验三--长尾图像分类)
- [实验四 · 变压器油温预测](#实验四--变压器油温预测)
- [运行环境](#运行环境)
- [如何复现](#如何复现)
- [关键结论](#关键结论)

## 实验总览

| # | 实验 | 一句话方法 | 核心指标 | 结果 |
|:--:|---|---|---|:--|
| 一 | Titanic 数据处理与逻辑回归 | 六步清洗 → 24 特征 → 手写逻辑回归（BGD / SGD / mini-batch 对比） | 交叉验证准确率 | **0.8218 ± 0.0348**（清洗前 0.7843） |
| 二 | Titanic 的 KNN 与神经网络 | KNN（k=3/5/7/11）+ 从零手写的 numpy 神经网络（22–32–16–1，四种学习率） | 测试准确率 | KNN(k=11) **0.8251**；ANN 最优 0.8341，五种子均值 0.8215 |
| 三 | 长尾图像分类 | 冻结自监督 ViT 特征 + 线性头 + 多主干集成 + 转导式平滑 | Macro-F1 | 第一次提交 0.5026 → 最终 **0.7608** |
| 四 | 变压器油温预测 | 共享权重 GRU 序列模型（派生特征 + 多尺度 EWMA 输入通道）+ 加权集成 | MAE | 常数基线 6.10 → **0.635**（实测 0.6381） |

## 目录结构

```text
.
├── README.md
├── 实验一_Titanic逻辑回归/
│   ├── clean_data.py              # 六步清洗规则（污染识别 / Pclass 交叉修复 / 迭代插补）
│   ├── logistic_regression_gd.py  # 手写逻辑回归：BGD / SGD / mini-batch
│   ├── main.py                    # 训练与提交
│   ├── evaluate.py                # 模型选择（特征消融、C 调参、阈值扫描）
│   ├── loss_curves.png            # 三种梯度下降的损失曲线
│   ├── cleaning_audit.txt / model_selection.txt / training_report.txt
│   └── submit.txt                 # 446 行预测
├── 实验二_KNN与神经网络/
│   ├── ann_numpy.py               # 从零实现的神经网络（前向 / 反向 / mini-batch SGD）
│   ├── run_experiments.py         # KNN 四组 k + ANN 四组学习率 + 稳定性 + McNemar
│   ├── results.json / results.txt
│   └── figs/                      # 图 1–4
├── 实验三_长尾图像分类/
│   ├── common.py / feats.py       # 数据读取、Macro-F1、HOG 手工特征
│   ├── extract_effnet.py          # EfficientNet 特征提取（V3–V5）
│   ├── extract_timm.py            # DINOv2 / DINOv3 / CLIP / EVA-02 特征提取（V6–V8）
│   ├── make_submission3.py        # 多主干集成推理
│   ├── postprocess_transductive.py# 转导式拉普拉斯平滑
│   ├── eval_448.py / finalize.py / make_figs.py
│   └── figs/ · submission.csv
└── 实验四_油温预测/
    ├── train_nn.py                # 序列 MLP / GRU / TCN 早期基线
    ├── train_gbdt.py / model_v2.py / run_gbdt_all.py   # 多尺度 EWMA 特征 + HGB（V1–V6）
    ├── train_seq2seq.py           # 编码器-解码器 GRU（逐时刻输出 96 步）
    ├── train_gru_fast.py          # 并行解码 GRU 变体
    ├── eval_seq2seq.py / make_submission_seq2seq.py
    └── 序列模型/                   # 最终方案：共享权重 GRU + 派生特征 + 加权集成
        ├── common.py              # 数据加载、派生特征、模型与训练循环
        ├── models.py              # TCN / Transformer 候选结构对比
        ├── run_one.py / run_big.py / run_big2.py   # 单模型训练（保存快照）
        ├── exp_small.py           # 小规模消融：EWMA 输入、MLP 读出、加权损失
        ├── finetune.py            # 全量 13673 样本上的低学习率微调
        ├── ensemble.py            # 验证集贪心加权集成 + 生成 submission.csv
        ├── make_figs4_new.py / new_ch4.py          # 报告第四章图与正文
        └── results.json / ens_best.json            # 各版本验证 MAE 汇总
```

> 原始数据（`train_x.npy` 等）体积较大，未随仓库提交。把课程提供的 `data/` 目录放在仓库同级即可，
> 各脚本按相对路径读取。

## 实验一 · Titanic 数据处理与逻辑回归

**任务**：两份被“污染”的泰坦尼克号数据（训练 445 行、测试 446 行）→ 清洗 → 逻辑回归 → 预测幸存。

**做法**
- 逐列检查出六类污染：字符串格式、类别编码被破坏、数值越界与哨兵值、文本占位符、跨字段不一致、真实缺失；
- 两步关键处理：**Pclass 的跨字段一致性修复**（用票价与甲板证据重新推断）、**迭代式缺失值插补**（HistGradientBoosting）；
- `Cabin` 缺失 77.8%，不插补，改为 `HasCabin` / `NCabin` 特征；
- 逻辑回归手写三种梯度下降：BGD（全量）、SGD（1 条）、mini-batch（32 条）。

| 方式 | 参数更新次数 | 耗时 | 最终训练损失 | 训练准确率 |
|:--|--:|--:|--:|--:|
| BGD | 800 | 1.26 s | 0.40796 | 0.8449 |
| SGD | 22 250 | 3.60 s | 0.40798 | 0.8472 |
| Mini-batch GD (B=32) | 8 400 | 1.72 s | 0.40798 | 0.8472 |

**结果**：清洗使交叉验证准确率从 0.7843 提到 0.8239（C=0.08）；最终配置 **0.8218 ± 0.0348**（5 折 × 10 次）。
同一批特征上逻辑回归（0.8197）优于随机森林（0.7938）与梯度提升树（0.7944）。

## 实验二 · Titanic 的 KNN 与神经网络

**任务**：同一份清洗后数据（22 个特征），对比 KNN 与从零手写的神经网络。

**KNN（k=3 / 5 / 7 / 11，其余参数一致）**

| k | 测试准确率 | 预测耗时（秒/446 行） |
|:-:|--:|--:|
| 3 | 0.8072 | 0.008046 |
| 5 | 0.8139 | 0.008047 |
| 7 | 0.8094 | 0.008154 |
| **11** | **0.8251** | 0.008255 |

**神经网络**：22–32–16–1（1281 个参数）、He 初始化、ReLU 隐层 + Sigmoid 输出 + 二元交叉熵、mini-batch SGD（batch=32）、400 轮。

| 学习率 η | 末轮 loss | 训练准确率 | 测试准确率 | 五种子均值 |
|:-:|--:|--:|--:|--:|
| 0.1 | 0.1779 | 0.9326 | 0.7937 | 0.8036 ± 0.0091 |
| 0.01 | 0.2843 | 0.8809 | 0.8206 | **0.8215 ± 0.0056** |
| 0.001 | 0.3702 | 0.8382 | **0.8341** | 0.8126 ± 0.0139 |
| 0.0001 | 0.5827 | 0.6809 | 0.6839 | 0.6978 ± 0.0602 |

**结论**：两者测试准确率无统计显著差异（McNemar 精确检验 p = 0.6076）；
但 KNN 确定、训练免费、只需 1 个超参，在这份数据上更合适。

## 实验三 · 长尾图像分类

**任务**：378 张 32×32 图像（10 类，最多 100 张、最少 8 张），按 Macro-F1 评分，最多 3 次提交。

**迭代路线**（OOF Macro-F1）：

| 版本 | 改动 | OOF Macro-F1 |
|---|---|--:|
| V1 | 原始像素 + 逻辑回归 | 0.248 |
| V2 | HOG + 颜色直方图 + RBF SVM | 0.288 |
| V3 | EfficientNet-B0（ImageNet 预训练）特征 + 逻辑回归 | 0.512 |
| V4 | EfficientNet-B3 + 收缩 LDA | 0.542 |
| V5 | 三主干 × 两判别器（6 成员） | 0.582 |
| V6 | 自监督 ViT（DINOv2 / DINOv3 / CLIP） | 0.683 |
| V7 | 输入放大到 448（patch 与原始像素 1:1） | 0.753 |
| **V8** | **加 ViT-L + 转导式平滑（最终）** | **0.786** |

**最终模型**：DINOv2-small@448 + EVA-02-base@448 + DINOv2-large@448，每个主干配逻辑回归与收缩 LDA
（6 个成员概率平均），再在测试集特征上做一步拉普拉斯平滑（余弦 kNN 图，k=10，λ=0.4）。

**提交记录**：第一次 0.5026 → 最终 **0.7608**。

## 实验四 · 变压器油温预测

**任务**：输入 168 条计划 × 6 列（负荷、冷却、扰动、环境温度、运行模式、辅助热负荷），
预测未来 96 小时的油温；训练 13 673 个样本、测试 3 389 个；指标 MAE；样本独立，只可用 `test_x[i]`。

**两个阶段**（验证集 MAE，常数基线 6.100）：

| 阶段 | 方法 | 验证 MAE |
|---|---|--:|
| V1 | 线性 FIR（逐 horizon 岭回归） | 3.090 |
| V3 | 序列 MLP | 2.730 |
| V6 | 多尺度 EWMA 特征 + HGB（逐 horizon）+ 平滑 | 1.148 → 1.115 |
| V7 | 编码器-解码器 GRU（seq2seq） | 0.70–0.67 |
| V8–V11 | 共享权重 GRU + 锁存模式派生特征 + 多尺度 EWMA 输入通道 + 100 轮 | 0.66 → 0.642 |
| **最终** | **V11 + 验证集贪心加权集成（9 个 checkpoint）** | **0.635** |

**关键收获**
- 温度对计划是**长记忆响应**：单步线性回归的残差是白噪声，说明系统近似二阶线性系统；
- 把「时间上的依赖」变成好特征是核心：多尺度 EWMA（τ 从 1 到 144）比任何模型结构都重要；
- 但最终突破来自**共享权重 GRU 序列模型**：用前 72 小时的计划推断“当前热状态”，再逐小时解码未来 96 小时。

## 运行环境

| 依赖 | 版本 | 用途 |
|---|---|---|
| Python | 3.11.5 | — |
| numpy / pandas | 1.26.4 / 3.0.2 | 数据处理 |
| scikit-learn | 1.9.0 | 逻辑回归、LDA、HGB、交叉验证 |
| scipy | 1.10.1 | 统计检验 |
| matplotlib | 3.11.1 | 报告用图 |
| torch (CPU) | 2.15.0+cpu | 实验四序列模型；实验三不需要 |
| efficientnet_pytorch / timm | 0.7.1 / 1.0.31 | 实验三、四的预训练主干（仅前向推理） |

硬件：Windows 11，CPU（16 核），无 GPU。所有随机种子固定（脚本内注明），结果可复现。

## 如何复现

```bash
# 实验一
python 实验一_Titanic逻辑回归/main.py          # 清洗 + 训练 + 生成 submit.txt
python 实验一_Titanic逻辑回归/evaluate.py      # 模型选择（消融 / C 调参）

# 实验二
python 实验二_KNN与神经网络/run_experiments.py

# 实验三：先抽特征，再评估，最后生成提交
python 实验三_长尾图像分类/extract_timm.py vit_small_patch14_dinov2.lvd142m 448 dinov2s448
python 实验三_长尾图像分类/eval_448.py dinov2s448 eva02b448 dinov2l448
python 实验三_长尾图像分类/make_submission3.py sub.csv dinov2s448 eva02b448 dinov2l448
python 实验三_长尾图像分类/postprocess_transductive.py submission.csv 10 0.4

# 实验四（最终方案，序列模型/ 目录）
python 实验四_油温预测/序列模型/run_one.py '{"name":"m128_s1","hid":128,"epochs":100,"seed":1}'
python 实验四_油温预测/序列模型/ensemble.py       # 集成 + 生成 submission.csv
```

## 关键结论

1. **数据质量 > 模型复杂度**。泰坦尼克数据上，清洗带来 +4 个百分点，换模型反而 −2.5 个百分点。
2. **小样本场景下，表示比分类器重要一个数量级**。长尾图像分类上，原始像素 → 自监督 ViT 特征
   把 Macro-F1 从 0.248 提到 0.68；之后再换更强主干、提分辨率、做转导式平滑，才到 0.786。
3. **统计检验比单次结果可靠**。KNN 与 ANN 的 4 个样本差距（McNemar p=0.61）并不显著；
   五种子的平均才看得出 η=0.01 最稳。
4. **时间依赖要显式建模**。油温预测中，多尺度 EWMA 特征把 MAE 从 3.1 降到 1.15，
   共享权重 GRU 序列模型再降到 0.635——**结构对了，数据自己会说话**。

---

<div align="center">

*本仓库仅用于课程作业展示。实验三的测试标签全程未使用；预训练权重为 ImageNet 公开权重。*

</div>
