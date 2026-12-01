# `new` 研究流程

`configs/new_study.yaml` 是唯一活动配置，`scripts/run_new_study.py` 是唯一活动入口；旧版
S4/v10 生成器、配置和执行脚本已从本分支移除。

## 数据与决策契约

- 训练期：2013-01-18 至 2019-12-28；2019-12-29 至 2019-12-31 为隔离期。
- 测试期：固定为 `final2020` 的 2020-01-01 至 2020-11-30；正式程序不读取测试结果拟合参数或计算经验锚点。
- 患者画像 17 维；日级运营特征 22 维；库存 1 维。
- 分位数水平 `tau=0.9`；血液中心补货目标为 `G=280`。医院发血模型没有 `G`。
- 真实数据训练采用固定步数，不划分验证集，不按 2020 表现早停或调参。

## 唯一入口

所有正式命令均在 `attention` conda 环境中运行。入口先校验完整配置，再派发任务；`--dry-run`
只打印计划，不写文件。

```powershell
python scripts/run_new_study.py --dry-run theory
python scripts/run_new_study.py theory

python scripts/run_new_study.py bridge --stage calibrate
python scripts/run_new_study.py bridge --stage fit-mdcev
python scripts/run_new_study.py bridge --stage generate
python scripts/run_new_study.py bridge --stage pretrain

python scripts/run_new_study.py real --group comparison
python scripts/run_new_study.py real --group ablation
python scripts/run_new_study.py real --group information
python scripts/run_new_study.py real --group iid-mdcev-saa
python scripts/run_new_study.py real --group all

python scripts/run_new_study.py summarize --run <run-id-or-path>
```

每个执行命令均可先用全局 `--dry-run` 检查配置和派发计划。`theory`、`bridge`、`real`
还提供 `--smoke`，仅用于接口联通检查，不形成正式结果。
所有 smoke 产物单独写入 `outputs/new/smoke`，不会占用或被误读为正式检查点与正式结果。

## 研究管线

### 理论实验

使用具有解析条件分位数的简单 ground truth，分别检验估计误差、逼近误差、联合一致性和
置换不变性。理论实验不运行对比、消融或信息实验。

### MECH-DGP 桥接

MECH-DGP 只承担合成预训练数据的生成，不作为合成性能试验。

1. `calibrate`：用真实训练期校准患者层、日级层和相关结构。
2. `fit-mdcev`：医院层采用线性 outside good，约束为 `R+sum(Y_i)=I`、`R>=0`、`Y_i>=0`；
   不含医院目标库存，不设患者发血量上限。`log(gamma)` 只使用 17 维患者特征；`log(phi)`
   使用患者特征、22 维日级运营特征及 rank-2 交互，期初库存不进入 `phi`，只作为资源约束。
   结构零点保留精确角点概率，正发血量按经验 0.5 U 袋装网格使用分组区间似然。
3. 参数估计分两阶段：先用训练期正发血量计算
   `Q0.9(Y_i | Y_i>0)=4 U`，令基准患者的 `gamma` 截距为 `log(4)`；再条件于该经验量纲锚点，
   以约束边际 MLE 估计 `gamma` 斜率、`phi` 主效应、rank-2 交互、患者 Gumbel 尺度 `sigma`
   与共享日级 Normal 冲击尺度 `tau`。日级随机效应使用 61 节点 Gauss-Hermite 积分，并以
   101 节点复核。
   当前正式估计为 `sigma=0.31017`、`tau=0.08540`、`LL=-100864.0422`，平均负对数似然梯度
   无穷范数为 `9.59e-6`。
4. `generate`：一次生成 262,144 个预训练日和 4,096 个独立诊断日，五种结构共同复用。
5. `pretrain`：DAT、No-SA、No-State-Patient、Mean-Pool、Sum-Pool 各自固定 4,096 个优化步，
   保存五个结构匹配的 DAT 基座检查点。

MDCEV-PTO 的条件蒙特卡洛固定为 2,048 条路径，每块 256 条；每条路径抽取一个所有患者共享的
日级冲击，再独立抽取患者扰动。这两个路径数是算法预算，不参与调参。MDCEV 参数文件、合成数据、
DAT 预训练检查点与真实实验记录均保存经验锚点、`sigma`、`tau` 和参数文件散列，旧产物不能复用。
真实数据的主迁移方法为 LoRA；全参数微调和仅合成训练只作为 P2 消融。

DAT 固定为宽度 64、4 头、1 层患者 self-attention 和 1 层状态-患者 cross-attention；患者编码器为
`17-64-64`，日级编码器为 `23-64-64`，融合 FFN 为 `64-128-64`，标量输出为 0.9 分位数。
模型共 61,313 个基础参数，dropout 固定为 0，输出限制在 `[0,70]`。

合成预训练采用 batch 128、AdamW、学习率 `1e-3`、weight decay `1e-4`、256 步 warmup 和
cosine 衰减至 `1e-4`；4,096 步使每个结构恰好看到 524,288 个日场景，即完整合成集 2 遍。
真实 DAT 使用 rank 4、alpha 8 的 LoRA，覆盖患者编码器、两类 attention、日级编码器、融合 FFN
和输出头，共训练 6,564 个 adapter 参数。微调使用 batch 64、固定 800 步、学习率 `5e-4`、
80 步 warmup、cosine 衰减至 `5e-5`，不划分验证集。

### P1：方法对比

`DAT`、`MDCEV-PTO`、`SAA`、`wSAA`、`LQR`、`GBQR`、`DeepQR`、
`DeepSets-ETO` 和 `DAT-Scratch`。`DeepSets-ETO` 对应仓库现有的 `Set-ETO` 实现。

其中 `DAT` 专指“MECH-DGP 合成预训练 + 真实数据 LoRA 微调”的完整主方法；`MDCEV-PTO`
专指“rank-2 MDCEV 参数估计 + 条件模拟 + 分位数决策”的结构化 predict-then-optimize 方法。

当前冻结实现的 2020 IID 基线为：

| 方法 | MeanCost | Coverage_0.9 | SL_280 | P_vs_SAA |
|---|---:|---:|---:|---:|
| MDCEV-PTO | 2.576 | 0.887 | 0.904 | -0.056 |
| SAA | 2.440 | 0.857 | 0.890 | 0 |

MDCEV-PTO 相对 SAA 的成本差为 0.136，7 日配对移动块 Bootstrap 的 95% 区间为
`[-0.257, 0.493]`，不显著。该结果形成于模型规范迭代期间，属于探索性时间外评价；不得表述为
未触碰测试集上的确认性优越性证据。

### P2：消融实验

结构面板：`DAT`、`No-SA`、`No-State-Patient`、`Mean-Pool`、`Sum-Pool`，全部采用同一
MECH 预训练与 LoRA 迁移。迁移面板：`DAT`、`DAT-Scratch`、`Synthetic-Only`、`PT-Full-FT`，
全部采用完整 DAT 结构。两个面板共享唯一的 `DAT` 基准单元，不设置重复别名。

`No-State-Patient` 对应常量 cross query：保留患者贡献，但去掉由日级状态调节的患者权重。

### P3：信息实验

| 层级 | 日初可见信息 | 患者 token |
|---|---|---:|
| L0 | 5 维日历 + 8 维历史 + 库存 | 否 |
| L1 | L0 + `n_orders`、申请用血汇总、申请备血汇总 | 否 |
| L2 | 5 维日历 + 8 维历史 + 全部 9 维患者汇总 + 库存 | 否 |
| L3 | 与 L2 相同 | 是 |

因此 `L0 < L1 < L2`，而 L2 与 L3 的唯一区别是能否看到患者集合。
主信息价值检验按相邻增量报告 `L1-L0`、`L2-L1`、`L3-L2`；同时保留各层相对 L3 的总差距。

## 评价与派发接口

主指标为 `MeanCost`、`Coverage_0.9`、`SL_280`、`Pinball` 和相对 SAA 的改进比例。
`Coverage_0.9` 与 `SL_280` 是两项不同的服务指标；真实实验不报告 `P_Oracle`。统计推断使用
2,000 次同日配对移动块 Bootstrap，主块长 7 天，并以 14 天作稳健性检查。随机方法按 5 个
固定 seed 分别评价，先在日级损失/服务指示量上对 seed 取均值，再进行区组 Bootstrap；不把
5 个模型的分位数平均成一个集成决策，另报告 seed 间标准差。

CLI 只负责校验与派发。真实实验模块提供：

```python
run_real_group(config, group, smoke=False)
run_bridge_pretrain(config, smoke=False)
summarize_real_study(config, run=run_id_or_path)
```

其中 `group` 为 `comparison`、`ablation`、`information` 或 `all`；完整且已解析的配置 mapping
作为首个参数传入。所有正式产物写入 `outputs/new`，并在 manifest 中记录配置哈希。
