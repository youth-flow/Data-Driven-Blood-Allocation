# `new` 研究流程

`configs/new_study.yaml` 是唯一活动配置，`scripts/run_new_study.py` 是唯一活动入口；旧版
S4/v10 生成器、配置和执行脚本已从本分支移除。

## 数据与决策契约

- 训练期：2013-01-18 至 2019-12-28；2019-12-29 至 2019-12-31 为隔离期。
- 测试期：固定为 `final2020` 的 2020-01-01 至 2020-11-30，测试数据不参与拟合、模型选择或阈值设定。
- 患者画像 17 维；日级运营特征 22 维；库存 1 维。
- 分位数水平 `tau=0.9`，共同目标库存 `G=280`。
- 真实数据训练采用固定步数，不划分验证集，不按 2020 表现早停或调参。

## 唯一入口

先校验完整配置，再派发任务；`--dry-run` 只打印计划，不写文件。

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
2. `fit-mdcev`：固定 MDCEV `rank=2`。
3. `generate`：生成 524,288 个预训练日和 2,048 个诊断日。
4. `pretrain`：Full、No-SA、No-State-Patient、Mean-Pool、Sum-Pool 各自固定 16,384 个优化步，
   保存五个结构匹配的 DAT 基座检查点。

PTO-MECH 的条件蒙特卡洛固定为 2,048 条路径，每块 256 条；这两个数是算法预算，不参与调参。
真实数据的主迁移方法为 LoRA；全参数微调和仅合成训练只作为 P2 消融。

### P1：方法对比

`DAT-PT-LoRA`、`PTO-MECH`、`SAA`、`wSAA`、`LQR`、`GBQR`、`DeepQR`、
`DeepSets-ETO` 和 `DAT-Scratch`。`DeepSets-ETO` 对应仓库现有的 `Set-ETO` 实现。

### P2：消融实验

结构面板：`Full`、`No-SA`、`No-State-Patient`、`Mean-Pool`、`Sum-Pool`，全部采用同一
MECH 预训练与 LoRA 迁移。迁移面板：`DAT-Scratch`、`Synthetic-Only`、`PT-Full-FT`、
`PT-LoRA`，全部采用完整 DAT 结构。`Full` 与 `PT-LoRA` 是两个面板共享的同一基准单元，
代码只拟合一次并复用同一预测，也不把两个名称重复计入多重检验。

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
