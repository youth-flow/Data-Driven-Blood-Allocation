# MECH-DGP

MECH-DGP 是真实实验的合成预训练桥接层，不承担 P1/P2/P3 性能结论。

它只读取预处理后的隐私安全派生表，并依次生成：

1. 日历条件的 8 维滞后状态；
2. 条件患者数与 17 维患者画像；
3. 由可见患者集合计算的 9 维日级汇总；
4. 固定 `rank=2`、`kappa=1`、`G=280`、`0<=Y_i<=20`，并联合极大似然估计
   患者Gumbel尺度 `sigma` 与共享日级Normal冲击尺度 `tau` 的有界MDCEV发血量。

MDCEV 固定为 M1：`log(gamma)` 仅使用17维患者特征；`log(phi)` 使用17维患者特征、
23维标准化日级状态（含期初库存）及 rank-2 患者×日级交互。原始库存仍单独进入资源约束。

当前实现仅保留：

- `mech_calibration.py`：经验分布、条件模型和相关结构校准；
- `mdcev_ech.py`：条件闭式MDCEV似然与301节点Gauss-Hermite边际极大似然；
- `generator_mech.py`：合成预训练数据与 MDCEV-PTO 条件模拟。

唯一执行入口在仓库根目录：

```powershell
python scripts/run_new_study.py bridge --stage calibrate
python scripts/run_new_study.py bridge --stage fit-mdcev
python scripts/run_new_study.py bridge --stage generate
python scripts/run_new_study.py bridge --stage pretrain
```

固定参数见 `configs/new_study.yaml`；2020测试数据不参与校准、拟合、扰动尺度估计或选择。
所有下游产物必须记录MDCEV参数文件散列以及估计得到的 `sigma`、`tau`；旧产物无效。
