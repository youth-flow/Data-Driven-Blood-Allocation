# DAT numerical study — `new`

本分支只保留当前研究流程：

1. 解析 ground truth 的受控合成实验，用于估计误差、逼近误差、渐进一致性和置换不变性；
2. rank-2、经验尺度锚定约束边际 MLE 的 MECH-DGP，用于 DAT 合成预训练与 MDCEV-PTO；
3. 2013–2019 训练、2020 冻结测试的真实 P1/P2/P3。

唯一配置是 `configs/new_study.yaml`，唯一总入口是：

```powershell
python scripts/run_new_study.py --dry-run real --group comparison
python scripts/run_new_study.py theory
python scripts/run_new_study.py bridge --stage calibrate
python scripts/run_new_study.py bridge --stage fit-mdcev
python scripts/run_new_study.py bridge --stage generate
python scripts/run_new_study.py bridge --stage pretrain
python scripts/run_new_study.py real --group iid-mdcev-saa
python scripts/run_new_study.py real --group all
```

完整实验定义、命令和输出说明见 [NEW_STUDY.md](NEW_STUDY.md)。

## 固定研究契约

- 患者 token：17 维；日级运营特征：22 维；期初库存：1 维。
- 训练期：2013-01-18 至 2019-12-28；隔离期：2019-12-29 至 2019-12-31。
- 测试期：2020-01-01 至 2020-11-30；正式程序不以测试结果拟合、早停或计算经验锚点。
- `tau=0.9`；`G=280` 只属于血液中心补货决策与评价，医院 MDCEV 层没有目标库存。
- 医院层采用线性 outside good、`R>=0`、患者发血量无结构上限；期初库存只进入资源约束。
- `gamma` 基准尺度锚定为训练期正发血量经验 `Q0.9=4 U`；其斜率、`phi`、rank-2 交互、`sigma` 与 `tau` 由约束边际 MLE 估计。
- 主指标：`MeanCost`、`Coverage_0.9`、`SL_280`、`Pinball`、`P_vs_SAA`。
- 真实数据不报告不可识别的 `P_Oracle`。
- 推断：2,000 次同日配对移动块 Bootstrap，主块长 7 日，14 日稳健性。

## 安全与复现

原始表、processed 明细、合成样本、模型权重和运行结果均只保留在本机且不提交。预处理只读原始数据；实验产物写入 `outputs/new` 并记录文件散列。当前 2020 IID 结果是在模型规范迭代期间得到的探索性时间外评价；确认性结论需在重新冻结协议后使用新的未触碰时间留出集。

```powershell
python -m pytest
python -m ruff check .
python scripts/check_git_privacy.py --all-tracked
```
