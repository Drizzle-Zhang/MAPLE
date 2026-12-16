# CVD CSL 与 T2D Direct EpiScore

本目录保存两套模型的原始 R 脚本和权重，提供独立的 MAPLE 输入适配脚本 `score.py`。运行需要 Python 3 和 NumPy，读取 HDF5 时还需要 h5py。评分只用 CPU，无需重新训练或联网。

## 在 MAPLE 根目录运行

使用测试矩阵一次计算两组分数。结果写入新文件，已有同名文件时脚本会停止。

```bash
python3 baselines/score.py \
  --input_path test_data/CVD_T2D_test_methylation.h5 \
  --output_path results/predictions/Cox_standalone.csv
```

- 只算 CSL 时追加 `--model CVD`。只算 Direct EpiScore 时追加 `--model T2D`。默认按各自的 HDF5 分组分别计算。
- 各组使用 `X`（样本 × CpG）、`sample_id` 和 `cpg_id`。可选列为 `project_id` 和 `disease`。不依赖已从精简版矩阵中移除的元数据。
- 输出的 `group`、`row_0based` 和 `sample_id` 用于对齐输入，`model` 和 `Risk_score` 给出模型和甲基化分数，`n_cpg_used` 和 `n_cpg_model` 给出匹配数和模型总位点数。

## 使用 MAPLE 示例 CSV

CSV 第一列为 CpG 编号，其余列为样本，首行含样本编号。两组模型默认对同一批列评分。示例含缺失值，以下命令显式排除在任一样本中缺失的模型位点。该预处理只用于 CSV，默认遇到缺失值时报错。实际分析时请先确定适合该数据的缺失值处理方式。

```bash
python3 baselines/score.py \
  --input_path examples/input_data/Beta_values.csv \
  --drop-incomplete --output_path results/predictions/examples/Cox_output.csv
```

## 评分定义与来源

| 模型 | 官方文件与版本 | 计算方法 |
|---|---|---|
| CVD CSL | [Westerman 等 · 8d97f77](https://github.com/kwesterman/meth_cvd/tree/8d97f779ba278dee49bc5b076fe4d701eac9e493/output/mrs_calculation) · `CVD_CSL/` | 用 `ssl_mrs_coefs.rds` 计算 WHI、FHS JHU、FHS UofMinn 和 LBC36 四项分数，在整批 CVD 样本内分别减均值并除以样本标准差，再按 `csl_weights.rds` 合并。共 1,275 个不同的非零权重位点。 |
| T2D Direct EpiScore | [Cheng 等 · 22eebea](https://github.com/marioni-group/episcores-diabetes-prediction/tree/22eebea219b23cc0d80a1333326b11b08fdbe91c/kora_validation) · `T2D_DirectEpiScore/` | 使用 `directEpiScoreCoefficients.rds` 的 145 个权重，在输入可用位点上计算 β 值加权和。不加入临床变量，不转换为十年发病概率。 |

CSL 的标准化依赖同批样本，需一次输入整个待评估队列，并确保四个子分数均有变异。两种模型均按 CpG 编号取交集，不补齐未测位点。输入应为 0 至 1 的 β 值。

各目录中的 R 文件是原作者的完整参考脚本，保留了原始输入占位符和其他分析分支。只随附本次两个评分分支所需的 RDS。直接处理 MAPLE 矩阵请使用 `score.py`。它从各自的 `weights.json` 读取同一组双精度系数。原件版本、Git 对象标识和 SHA-256 记录在 `sources.json` 中。
