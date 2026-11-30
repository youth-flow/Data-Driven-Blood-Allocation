# MDCEV-Based Empirically Calibrated Hierarchical DGP

当前经验校准实现简称 **MECH-DGP**，与冻结的旧 v10/S4 生成器分开保存。它只读取本机预处理后的隐私安全派生表，按以下层级校准和生成：

1. 无绝对年份的日历状态；
2. 日历条件的 8 维滞后状态；
3. 日历与滞后条件的 \(N^-\)、\(N^+\) 负二项回归；
4. 17 维患者特征与由 \(\mathcal A^-\) 推导的 11 个日级汇总；
5. 固定 \(G=280\)、\(0\leq Y_i\leq20\) 的有界 MDCEV 分配层。

特征层参数使用训练期 MLE、矩条件、经验 PMF/CDF 与潜高斯相关校准；MDCEV 的 \(\gamma,\phi\) 用闭式联合似然估计，交互 rank 在 0、1、2 中按 BIC 选择。2020 年数据不参与任何校准。

```powershell
python Data/数据预处理.py --data-root Data --output tmp/preprocess_mech --fold final2020
python scripts/run_mech_dgp.py calibrate --processed tmp/preprocess_mech/final2020 --output tmp/mech_calibration.json
python scripts/run_mech_dgp.py fit-mdcev --processed tmp/preprocess_mech/final2020 --calibration tmp/mech_calibration.json --output tmp/mech_mdcev.npz
python scripts/run_mech_dgp.py generate --calibration tmp/mech_calibration.json --mdcev tmp/mech_mdcev.npz --output tmp/mech_synthetic --n-train 10000 --n-test 2000
```

实现位于 `mech_calibration.py`、`mdcev_ech.py` 与 `generator_mech.py`；冻结配置见 `configs/mech_dgp.yaml`。

---

# S4 完全人工 AXID 实验（旧版）

生成器 v4 与 S4-only 实验入口。全部参数是人工设定，不读取真实原表、派生数据或已有预测模型。
完整生成公式见[02_Synthetic_DGP_S4.md](../数值实验方案/02_Synthetic_DGP_S4.md)，理论组见[03](../数值实验方案/03_Theory_Experiments_S4.md)，性能组见[04](../数值实验方案/04_Performance_Experiments_S4.md)。

## 数据合同

- A：非空、无序、最多 M=8 条的可见患者集合；每条为归一化申请、备血和已知风险。
- X：固定八维 `(c1,c2,I,N/M,sum u/M,sum v/M,risk mean,risk second moment)`，库存位于索引 2。
- I：`315 + 20*c1 + Uniform(-70,70)`；不滚动库存。
- D：患者实际用血 + 新增需求 + `Uniform(0,0.5)` 连续余量，位于 `[0,36.5]`。
- 日级 IID；日期只是 ID；事后 U、Y、L、J 不进入预测输入。
- 性能数据：每次重复 **2,500 训练 + 3,000 测试**，无验证集；理论数据按训练日数在内存生成。

## 入口

```powershell
python MECH-DGP/scripts/check_protocol.py
python scripts/run_synthetic_experiments.py --family theory --smoke --name s4_theory_smoke
python scripts/run_synthetic_experiments.py --family performance --smoke --name s4_perf_smoke
python scripts/run_synthetic_experiments.py --family all --name s4_all
```

单独生成 S4 性能数据：

```powershell
python MECH-DGP/scripts/generate.py --output MECH-DGP/generated/s4 --n-train 2500 --n-test 3000
```

正式协议：10 个独立数据重复；随机方法 3 个固定 seed；无超参数搜索；主 `tau=0.9`；五个 G；最终只有 `MeanCost` 与 `SL_G`。

## 代码

| 组 | 入口参数 | 代码 |
| --- | --- | --- |
| T1 | theory / estimation | `theory.py`（C0 精确 ERM + S4 DAT） |
| T2 | theory / approximation | `theory.py`（S4 Oracle L1 vs P） |
| T3 | theory / consistency | `theory.py`（S4 固定/增长容量） |
| P1 | performance / comparison | `performance.py`（九方法） |
| P2 | performance / ablation | `performance.py`（七 DAT 变体） |
| P3 | performance / information | `performance.py`（L0–L4） |

DGP 在 `src/axid_synthetic/generator.py`，Oracle 在 `oracle.py`。所有生成样本、权重、结果均在 `outputs/` 或 `MECH-DGP/generated/`，Git 忽略。
