# DAT

DAT 使用共享患者编码、单层患者 Self-Attention、日级编码、日级到患者的 Cross-Attention 和标量分位数头。

- 患者输入 17 维，日级运营输入 22 维，库存单独追加；
- `tau=0.9` 的标量 pinball 训练；
- P2：`no_self_attention`、`no_day_query`、`mean_pool`、`sum_pool`；
- P3：固定宽度的 L0–L3 输入掩码；
- 迁移：scratch、synthetic-only、full fine-tuning、LoRA。

所有实验由根目录 `scripts/run_new_study.py` 统一派发。
