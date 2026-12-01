# MECH-DGP

MECH-DGP 是真实实验的合成预训练桥接层，不承担 P1/P2/P3 性能结论。

它只读取预处理后的隐私安全派生表，并依次生成：

1. 日历条件的 8 维滞后状态；
2. 条件患者数与 17 维患者画像；
3. 由可见患者集合计算的 9 维日级汇总；
4. 由 rank-2、线性 outside-good MDCEV 生成患者发血量。

医院层模型为

```text
max R + sum_i gamma_i phi_it log(1 + Y_it/gamma_i)
s.t. R + sum_i Y_it = I_t,  R >= 0,  Y_it >= 0.
```

医院层没有目标库存 `G`，患者发血量没有结构上限。`log(gamma)` 仅使用 17 维患者特征；
`log(phi)` 使用患者特征、22 维标准化日级运营特征及 rank-2 患者×日级交互。期初库存不进入
`phi`，只进入资源约束。血液中心的 `G=280` 仅用于下游补货决策与评价。

估计采用两阶段经验尺度锚定的约束边际 MLE：先由训练期正发血量得到
`Q0.9(Y_i | Y_i>0)=4 U`，固定基准 `gamma` 截距为 `log(4)`；再估计 `gamma` 斜率、`phi`、
rank-2 交互、患者 Gumbel 尺度 `sigma` 和共享日级 Normal 冲击尺度 `tau`。零发血保留精确
角点概率，正发血量按 0.5 U 网格使用分组区间似然；日级随机效应以 61 节点
Gauss-Hermite 积分并用 101 节点复核。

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

固定参数见 `configs/new_study.yaml`。正式程序只用训练期计算 4 U 锚点并估计模型参数；所有下游
产物必须记录锚点、`sigma`、`tau` 与 MDCEV 参数文件散列，旧产物无效。当前 2020 结果属于
模型开发阶段的探索性时间外评价；确认性评价需重新冻结协议并使用新的未触碰时间留出集。
