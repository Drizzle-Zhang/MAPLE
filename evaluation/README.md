# MAPLE 预测与评测

请在 **MAPLE 仓库根目录**（包含 `evaluation/` 和 `test_data/` 的目录）运行以下命令。两种方式都使用 `uv` 和 Python 3.11，依赖见 [requirements.txt](requirements.txt)。

## 从 H5 开始完整评测

首次运行、更新测试矩阵或更换模型权重后，使用 [run.py](run.py)。它会计算 MAPLE、CSL 和 Direct EpiScore 的分数，再对六个疾病终点进行评测。重新运行会覆盖下方列出的两份预测和三份评测文件。

```bash
uv run --no-project --python 3.11 \
  --with-requirements evaluation/requirements.txt \
  python evaluation/run.py
```

已在 Python 环境中安装所需依赖时，也可以在 MAPLE 根目录执行 `python3 evaluation/run.py`。

## 复用已有预测，只重跑评测

已有两份预测文件时，使用 [evaluate.py](evaluate.py) 可以跳过模型推理。脚本读取两份分数和 `test_data/matched_draws.csv`。如需保留上一轮评测结果，将 `--output-dir` 改为新目录。

```bash
uv run --no-project --python 3.11 \
  --with-requirements evaluation/requirements.txt \
  python evaluation/evaluate.py \
  --maple-scores results/predictions/MAPLE_scores.csv \
  --cox-scores results/predictions/Cox_scores.csv \
  --output-dir results/evaluation
```

## 查看结果

运行完成后，终端会打印 `comparison.csv` 的路径。以下路径均相对于 MAPLE 根目录。

| 文件 | 内容 |
|---|---|
| `results/evaluation/comparison.csv` | 按对照方案和疾病终点并排比较 MAPLE、对比方法和 Random 的 AUC、AUPRC 及区间 |
| `results/evaluation/summary.csv` | 各方法的完整精度指标、区间上下限、病例数和对照数 |
| `results/evaluation/bootstrap.csv` | 每轮抽样的 AUC 和 AUPRC |
| `results/predictions/MAPLE_scores.csv` | MAPLE 逐样本分数 `Risk_score_norm` |
| `results/predictions/Cox_scores.csv` | CVD 的 CSL 和 T2D 的 Direct EpiScore 逐样本分数 `Risk_score` |

当前测试集包含 7,926 个 CVD 样本和 3,298 个 T2D 样本。完整评测得到 18 行对比结果、54 行汇总和 54,000 行逐轮指标，均不计表头。

## 输入文件与抽样规则

完整评测读取以下文件。为复现对比方法的分数，`run.py` 将 OpenBLAS 设为单线程。

- 测试矩阵 `test_data/CVD_T2D_test_methylation.h5` 中的 CpG 列须按各自模型的输入顺序排列。
- MAPLE 从 `config.json` 读取配置，加载 `checkpoints/CVD_ckpt.pt` 和 `checkpoints/T2D_ckpt.pt`，使用 `data/cvd_risk_scores.h5ad` 和 `data/t2d_risk_scores.h5ad` 作为参考数据。
- 基线权重位于 `baselines/CVD_CSL/weights.json` 和 `baselines/T2D_DirectEpiScore/weights.json`。

两种运行方式都使用 `test_data/matched_draws.csv`。评测按 `group`、`row_0based` 和 `sample_id` 关联分数，按 `position_1based` 恢复抽样顺序，用 `case` 标记病例（1）和对照（0）。CVD 包含 Stroke、CAE、AS，T2D 包含 T2D、PreD、SIR。`scheme` 仅接受下表中的三种取值。

| 方案 | 首次抽样的对照 |
|---|---|
| ordinary | 成人对照。AS 和 PreD 限 60 岁以下，SIR 限 45 岁以下。 |
| health | 18 至 29 岁且 0 < BMI < 25 的对照。每个终点仅抽到 20 个不同的对照 ID。 |
| same_age | 按成年年龄段匹配。部分病例的匹配年龄来自预先模拟。 |

- 固定首次 1∶10 有放回抽取的病例与对照清单，保留重复行和顺序。每个终点和方案从种子 123 开始，按合并后的行数等量、有放回重抽。模型和指标共用每轮的索引。
- 病例为正类，高分代表病例。AUC 为 ROC 曲线下面积，低于 0.5 的结果原样保留。AUPRC 在阳性数 P 对应的 k/P 节点和 0.001 召回率网格的并集上积分。同分组内按比例插值真阳性和假阳性计数。
- 固定 1,000 轮，报告两项指标的均值及第 2.5 和第 97.5 百分位数。模型的 95% 置信区间以首次抽样为条件。

## Random 随机打分基线

每轮为首次抽样清单里每个不同的样本 ID 生成一个独立的均匀随机分数，范围为 `[0, 1)`。同一 ID 重复出现时共用该分数，下一轮重新打分。Random 与两种模型共用抽样行，AUC 和 AUPRC 使用同一组随机分数，无需额外预测文件。

打分与抽样使用独立的随机数流。用 `SeedSequence(123)` 按 Stroke、CAE、AS、T2D、PreD、SIR 的顺序分配子种子，各对照方案从对应终点的子种子重新开始。Random 的 95% 参考区间反映重抽样和重新打分的共同波动，保存在 `summary.csv` 的相应上下限列中。
