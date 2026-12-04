# DAT numerical study — `new`

本分支只保留当前研究流程：

1. 解析 ground truth 的受控合成实验，用于估计误差、逼近误差、渐进一致性和置换不变性；
2. 仅用 2013–2018 校准的 EC-MoPE 合成数据用于模型预训练；
3. 2013–2018 训练、2019 唯一测试的真实 P1/P2/P3。

唯一配置是 `configs/new_study.yaml`，唯一总入口是：

```powershell
python scripts/run_new_study.py --dry-run real --group comparison
python scripts/run_new_study.py theory
python scripts/run_new_study.py bridge --stage calibrate
python scripts/run_new_study.py bridge --stage generate
python scripts/run_new_study.py bridge --stage pretrain
python scripts/run_new_study.py real --group all
```

完整实验定义、命令和输出说明见 [NEW_STUDY.md](NEW_STUDY.md)。

## 固定研究契约

- 患者 token：17 维；日级运营特征：22 维；期初库存：1 维。
- 训练期：2013-01-18 至 2018-12-28；2018-12-29 至 2018-12-31 为隔离期。
- 测试期：2019-01-01 至 2019-12-28；无独立验证期，测试标签不参与任何拟合、标准化、超参数或 checkpoint 选择。
- 需要梯度训练的真实神经模型预先固定为 800 个优化步并使用最终 checkpoint；五个种子全部报告，不择优。
- `tau=0.9`；`G=280` 只属于血液中心补货决策与评价，医院 MDCEV 层没有目标库存。
- MDCEV/MECH 代码仅保留为结构研究与合成实验模块，不进入正式真实 P1/P2/P3 比较。
- 主指标：`MeanCost`、`Coverage_0.9`、`SL_280`、`Pinball`、`P`；其中 `P` 以 SAA 和 Perfect Foresight 为两端基准。
- 真实数据不报告不可识别的 `P_Oracle`。
- 推断：2,000 次同日配对移动块 Bootstrap，主块长 7 日，14 日稳健性。

## 安全与复现

原始表、processed 明细、合成样本、模型权重和运行结果均只保留在本机且不提交。预处理只读原始数据；实验产物写入 `outputs/new` 并记录文件散列。正式真实实验不读取 2020，也不复用旧测试结果进行选择。

```powershell
python -m pytest
python -m ruff check .
python scripts/check_git_privacy.py --all-tracked
```
