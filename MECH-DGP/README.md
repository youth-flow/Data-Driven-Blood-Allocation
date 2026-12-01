# MECH-DGP

MECH-DGP 是真实实验的合成预训练桥接层，不承担 P1/P2/P3 性能结论。
所有拟合和经验校准截止于 2018-12-28；2019 为结构验证期，2020 为最终测试期，两个边界均留 3 日隔离。

它只读取预处理后的隐私安全派生表，并依次生成：

1. 日历条件的 8 维滞后状态；
2. 条件患者数与 17 维患者画像；
3. 由可见患者集合计算的 9 维日级汇总；
4. 由 2019 决策成本选定 `rank=0`、`gamma` 锚点 `64` 的线性 outside-good MDCEV 生成患者发血量。

医院层模型为

```text
max R + sum_i gamma_i phi_it log(1 + Y_it/gamma_i)
s.t. R + sum_i Y_it = I_t,  R >= 0,  Y_it >= 0.
```

医院层没有目标库存 `G`，患者发血量没有结构上限。`log(gamma)` 仅使用 17 维患者特征；
`log(phi)` 使用患者特征和 22 维标准化日级运营特征，候选模型可增加低秩患者×日级项。
期初库存不进入 `phi`，只进入资源约束。血液中心的 `G=280` 仅用于下游补货决策与评价。

估计与选择分开：候选 rank 为 `[0,1,2,4,8]`，`gamma` 锚点自适应检验
`[2,3,4,4.5,6,8,12,16,24,32,48,64,128]`。每个候选只用 2013–2018 约束边际 MLE
估计 `gamma` 斜率、`phi`、交互、患者 Gumbel 尺度 `sigma` 和共享日级 Normal 冲击尺度 `tau`；
只有正式 MLE 收敛候选可按 2019 `MeanCost` 竞争，最终冻结为 `rank=0`、锚点 `64`。
`rank=0` 只去掉额外的双线性项；共同资源约束、影子价格与 KKT 分配产生的患者间交互仍保留。
`64` 是验证集选择的数值锚点，不是临床量。零发血保留精确角点概率，正发血量按 0.5 U
网格使用分组区间似然；日级随机效应以 61 节点 Gauss-Hermite 积分并用 101 节点复核。

当前实现仅保留：

- `mech_calibration.py`：经验分布、条件模型和相关结构校准；
- `linear_mdcev.py`：分组边际似然、约束 MLE 与无上限 KKT 分配；
- `generator_mech.py`：合成预训练数据与 MDCEV-PTO 条件模拟。

唯一执行入口在仓库根目录：

```powershell
python scripts/run_new_study.py bridge --stage calibrate
python scripts/run_new_study.py bridge --stage fit-mdcev
python scripts/run_new_study.py bridge --stage generate
python scripts/run_new_study.py bridge --stage pretrain
```

活动协议见根目录 `configs/new_study.yaml`。拟合仅用 2013–2018，2019 只作结构选择，2020 只作最终评价。
所有下游产物必须记录选定 rank、锚点、`sigma`、`tau` 与 MDCEV 参数文件散列，旧产物无效。
