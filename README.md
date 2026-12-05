# Numerical Study

当前仓库采用“顶层实验编排 + 独立方法包”的单仓库结构，只保留两项正式实验和
对应的最新结果：

1. `synthetic`：简化 MDCEV ground truth 下的受控 20 组性能实验；
2. `real`：2013–2018 训练、2019 测试的真实 10 组实验。

## 两层代码结构

顶层负责跨方法的数据、DGP、评价、推断和实验编排：

```text
configs/
  synthetic.yaml
  real.yaml
scripts/
  run_synthetic.py
  run_real.py
  check_git_privacy.py
src/dat_study/
  data/
  dgp/                  # 受控实验的简化 MDCEV ground truth
  experiments/
  inference.py
  io.py
  metrics.py
tests/                  # 跨方法契约与两项实验入口测试
```

四个方法族分别是独立的标准 `src-layout` 包：

```text
E2E/
  configs/
  src/e2e/{core.py, linear.py, nn.py, set.py}
  scripts/
  tests/
PTO/
  configs/
  src/pto/{core.py, linear.py, nn.py, set.py, flat.py, distributions.py}
  scripts/
  tests/
wSAA/
  configs/
  src/wsaa/{knn.py, kernel.py, rf.py, neighbors.py, forest.py, quantile.py}
  scripts/
  tests/
SAA/
  configs/
  src/saa/estimator.py
  scripts/
  tests/
```

Normal/Lognormal 是 PTO 的正交分布族参数，不重复建立两套 L/NN/Set 代码。

预训练 DGP 是独立方法包：

```text
EC-MoPE-DGP/
  configs/
  src/ec_mope_dgp/{marginal.py, experts.py, gate.py, generator.py, cli.py}
  scripts/
  tests/
```

其固定语义是：分层经验边际、冻结 L/NN/Set PTO 专家、两自由度常数 Softmax
门控 MLE，以及等权门控对照。

## 数据与结果

```text
Data/
  real/
    preprocess.py
    raw/                 # 私有原始表，不提交
    processed/           # train_2013_2018、test_2019、test_2020，不提交
  synthetic/
    generate.py
    generated/           # 受控 MDCEV train、diagnostic、test，不提交
outputs/
  synthetic/             # 最新合成 20 组完整明细
  real/                  # 最新真实 10 组完整明细
```

EC-MoPE-DGP 用于未来大规模预训练；它不替代受控实验的简化 MDCEV ground
truth，也没有在本次代码整理中重新估计或生成数据。

## 实验契约

合成 20 组包括 E2E 的 L/NN/Set，PTO 的 L/NN/Set × Normal/Lognormal，
wSAA-day、wSAA-aggregate、Flat-PTO、SAA 和 Perfect。

真实 10 组包括 E2E-L、E2E-NN、E2E-Set、PTO-L、PTO-NN、PTO-Set、wSAA、
Flat-PTO、SAA 和 Perfect。2019 是正式测试；2020 仅保留为可选压力测试数据。

两项实验均使用 `tau=0.9`，指标 `P` 以 SAA 和 Perfect 为两端基准。

## 入口

只读查看已有完成状态：

```powershell
python scripts/run_synthetic.py status
python scripts/run_real.py status
```

E2E-Set 的独立超参数敏感性入口为：

```powershell
python scripts/tune_e2e_set.py plan
python scripts/tune_e2e_set.py screen --device cuda
python scripts/tune_e2e_set.py confirm --device cuda
```

其配置位于 `configs/real_e2e_set_tuning.yaml`，结果写入
`outputs/tuning/e2e_set_2019_v1`，不覆盖正式真实实验。

调用链固定为：

```text
顶层 configs -> 顶层 scripts -> dat_study.experiments
                              -> E2E / PTO / wSAA / SAA
```

本次整理没有重跑、重新评估或覆盖正式实验。现有结果目录作为只读基准；未来新
运行必须使用空输出目录。

## 验证与隐私

```powershell
python -m pytest
python -m ruff check E2E PTO wSAA SAA EC-MoPE-DGP src tests scripts
python scripts/check_git_privacy.py --all-tracked
```

`Historical-Receipt`、参考文献和理论保证未改动。原始临床表、处理后数据、合成
样本、checkpoint 和实验结果均只保存在本机，不提交远程。
