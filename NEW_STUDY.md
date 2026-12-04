# `new` 研究流程

`configs/new_study.yaml` 是唯一活动配置，`scripts/run_new_study.py` 是唯一活动入口；旧版
S4/v10 生成器、配置和执行脚本已从本分支移除。

## 数据与决策契约

- 训练期：2013-01-18 至 2018-12-28；2018-12-29 至 2018-12-31 为隔离期。
- 测试期：2019-01-01 至 2019-12-28；不设置独立验证期。
- 患者画像 17 维；日级运营特征 22 维；库存 1 维。
- 分位数水平 `tau=0.9`；血液中心补货目标为 `G=280`。医院发血模型没有 `G`。
- 所有拟合、缺失填补、截断、标准化和经验分布参数只用 2013–2018；2019 标签不回流训练、超参数或 checkpoint 选择，2020 不进入正式真实实验。
- 需要梯度训练的真实神经模型使用预先固定的 800 个优化步和最终 checkpoint；五个固定种子全部报告，不择优。

## 唯一入口

所有正式命令均在 `attention` conda 环境中运行。入口先校验完整配置，再派发任务；`--dry-run`
只打印计划，不写文件。

```powershell
python scripts/run_new_study.py --dry-run theory
python scripts/run_new_study.py theory

python scripts/run_new_study.py bridge --stage calibrate
python scripts/run_new_study.py real --group ec-mope
python scripts/run_new_study.py bridge --stage generate
python scripts/run_new_study.py bridge --stage pretrain

python scripts/run_new_study.py real --group comparison
python scripts/run_new_study.py real --group ablation
python scripts/run_new_study.py real --group information
python scripts/run_new_study.py real --group all

python scripts/run_new_study.py summarize --run <run-id-or-path>
```

`EC-MoPE`（Empirically Calibrated Mixture of Predictive Experts，经验校准混合预测专家）
冻结已有的 L-PTO、NN-PTO 和 Set-PTO 训练期专家；NN-PTO/Set-PTO 先在密度层
等权混合五个种子，再仅用 2013--2018 的 2,171 个训练日分别估计直接单纯形权重与
softmax 双 logit。`EC-MoPE-MLE` 使用单纯形 MLE 权重，`EC-MoPE-EW` 固定使用三个
专家各 $1/3$，作为只改变混合权重的对照。训练期 in-sample MLE 不替代后续时间 OOF 权重。

每个执行命令均可先用全局 `--dry-run` 检查配置和派发计划。`theory`、`bridge`、`real`
还提供 `--smoke`，仅用于接口联通检查，不形成正式结果。
所有 smoke 产物单独写入 `outputs/new/smoke`，不会占用或被误读为正式检查点与正式结果。

## 研究管线

### 理论实验

使用具有解析条件分位数的简单 ground truth，分别检验估计误差、逼近误差、联合一致性和
置换不变性。理论实验不运行对比、消融或信息实验。

### EC-MoPE 预训练桥接

EC-MoPE 是正式真实方法的唯一合成预训练 DGP。MDCEV/MECH 代码仅保留为结构研究与合成实验模块，不进入正式 P1/P2/P3 比较。

1. `calibrate`：仅用 2013--2018 校准患者集合、日级状态及相关结构；9 个患者汇总由生成的
   可见患者集合现场计算，库存与 8 个历史特征联合生成。
2. `real --group ec-mope`：冻结 L-PTO、NN-PTO、Set-PTO 及训练期
   混合权重。标签按“先抽专家族、再抽族内种子、最后抽 NB2 计数”的层级生成，不平均专家参数。
3. `generate`：生成 262,144 个预训练日和 4,096 个独立诊断日。MLE 与等权版本共享同一套
   17 维患者集合、23 维日级状态和底层随机数，只改变混合权重；公共特征只存一份。
4. `pretrain`：主 `EC-MoPE-MLE` 分别训练 DAT、No-SA、No-State-Patient、Mean-Pool、Sum-Pool；
   `EC-MoPE-EW` 只训练完整 DAT，形成六个基座检查点。每个模型固定 4,096 个优化步。

EC-MoPE 合成数据和 DAT 检查点保存专家、权重、训练期 scaler、特征校准及输入文件散列；
由于训练边界未变，已有合成预训练产物可以复用。
真实数据的主迁移方法为 LoRA；全参数微调和仅合成训练只作为 P2 消融。

DAT 固定为宽度 64、4 头、1 层患者 self-attention 和 1 层状态-患者 cross-attention；患者编码器为
`17-64-64`，日级编码器为 `23-64-64`，融合 FFN 为 `64-128-64`，标量输出为 0.9 分位数。
模型共 61,313 个基础参数，dropout 固定为 0，输出限制在 `[0,70]`。

合成预训练采用 FP32、batch 512、AdamW、学习率 `1e-3`、weight decay `1e-4`、256 步 warmup
和 cosine 衰减至 `1e-4`；4,096 步使每个结构恰好看到 2,097,152 个日场景，即完整合成集 8 遍。
训练固定使用 6 个 CPU threads、4 个 DataLoader workers、锁页内存、持久 worker、prefetch 4
与集合长度分桶；训练结束后在独立诊断集上验收并原子保存最终检查点，不早停，不用诊断集选择训练步数。
真实 DAT 使用 rank 4、alpha 8 的 LoRA，覆盖患者编码器、两类 attention、日级编码器、融合 FFN
和输出头，共训练 6,564 个 adapter 参数。微调使用 batch 64、固定 800 步、学习率 `5e-4`、
80 步 warmup、cosine 衰减至 `5e-5`；直接使用第 800 步最终 checkpoint，2019 不参与 early stopping 或选模。

### P1：方法对比

`L-PTO`、`NN-PTO`、`Set-PTO`、`LQR`、`NN-QR`、`Set-QR` 和 `DAT`；
`SAA` 与 Perfect Foresight 作为统一评价基准自动加入。

其中 `DAT` 专指“EC-MoPE-MLE 合成预训练 + 真实数据 LoRA 微调”的完整主方法。

`NN-PTO` 使用标准化的 22 维日级运营特征与期初库存组成固定 23 维输入，以两层 MLP 估计半单位
日需求计数的负二项条件均值，并学习一个全局离散参数；其 0.9 条件分位数除以 2 后进入同一补货决策。
模型只用 2013--2018 训练，采用五个固定种子。

旧 `final2020` 模型开发结果不属于当前协议，不得与新测试结果混合或作为选择依据。正式表格由重跑后的
`study2019_2020` 产物生成，不在本说明中手工固化数值。

### P2：消融实验

结构面板：`DAT`、`No-SA`、`No-State-Patient`、`Mean-Pool`、`Sum-Pool`，全部采用同一
EC-MoPE-MLE 预训练与 LoRA 迁移。迁移面板：`DAT`、`DAT-Scratch`、`Synthetic-Only`、`PT-Full-FT`，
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
