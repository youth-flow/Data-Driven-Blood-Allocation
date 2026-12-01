# DAT numerical study — `new`

本分支只保留当前研究流程：

1. 解析 ground truth 的受控合成实验，用于估计误差、逼近误差、渐进一致性和置换不变性；
2. 由 2019 决策成本选定 `rank=0`、`gamma` 锚点 `64` 的 MECH-DGP，用于 DAT 合成预训练与 MDCEV-PTO；
3. 2013–2018 训练、2019 验证、2020 测试的真实 P1/P2/P3。

唯一配置是 `configs/new_study.yaml`，唯一总入口是：

```powershell
python scripts/run_new_study.py --dry-run real --group comparison
python scripts/run_new_study.py theory
python scripts/run_new_study.py bridge --stage calibrate
python scripts/run_new_study.py bridge --stage fit-mdcev
python scripts/run_new_study.py bridge --stage generate
python scripts/run_new_study.py bridge --stage pretrain
python scripts/run_new_study.py real --group iid-mdcev-saa
python scripts/run_new_study.py real --group iid-nb
python scripts/run_new_study.py real --group iid-hpto
python scripts/run_new_study.py real --group all
```

完整实验定义、命令和输出说明见 [NEW_STUDY.md](NEW_STUDY.md)。

## 固定研究契约

- 患者 token：17 维；日级运营特征：22 维；期初库存：1 维。
- 训练期：2013-01-18 至 2018-12-28；2018-12-29 至 2018-12-31 为隔离期。
- 验证期：2019-01-01 至 2019-12-28，只用于预先定义的结构/决策超参选择；2019-12-29 至 2019-12-31 为隔离期。
- 测试期：2020-01-01 至 2020-11-30，只作最终评价，不回流任何拟合、标准化或选择步骤。
- `tau=0.9`；`G=280` 只属于血液中心补货决策与评价，医院 MDCEV 层没有目标库存。
- 医院层采用线性 outside good、`R>=0`、患者发血量无结构上限；期初库存只进入资源约束。
- 候选 rank 为 `[0,1,2,4,8]`，`gamma` 锚点自适应扩展至
  `[2,3,4,4.5,6,8,12,16,24,32,48,64,128]`；仅 MLE 收敛候选可按 2019 `MeanCost` 竞争，最终选定 `rank=0`、锚点 `64`。
- `rank=0` 只表示不再增加双线性患者×日级项；共同资源约束、影子价格与 KKT 分配产生的患者间交互仍保留。`64` 是验证集选择的数值锚点，不是临床量。
- 给定候选结构后，`gamma` 斜率、`phi`、`sigma` 与日公共冲击尺度只用 2013–2018 约束边际 MLE 估计。
- 主指标：`MeanCost`、`Coverage_0.9`、`SL_280`、`Pinball`、`P_vs_SAA`。
- 真实数据不报告不可识别的 `P_Oracle`。
- 推断：2,000 次同日配对移动块 Bootstrap，主块长 7 日，14 日稳健性。

## 安全与复现

原始表、processed 明细、合成样本、模型权重和运行结果均只保留在本机且不提交。预处理只读原始数据；实验产物写入 `outputs/new` 并记录文件散列。新三段协议不读取或复用旧 `final2020` 模型与结果作为选择依据。

```powershell
python -m pytest
python -m ruff check .
python scripts/check_git_privacy.py --all-tracked
```
