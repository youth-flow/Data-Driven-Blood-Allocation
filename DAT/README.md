# DAT

DAT 是“MECH-DGP 合成预训练 + 真实数据 LoRA 微调”的主方法，使用共享患者编码、单层患者
Self-Attention、日级编码、日级到患者的 Cross-Attention 和标量分位数头。

- 患者输入 17 维，日级运营输入 22 维，库存单独追加；
- `tau=0.9` 的标量 pinball 训练；
- P2：`no_self_attention`、`no_day_query`、`mean_pool`、`sum_pool`；
- P3：固定宽度的 L0–L3 输入掩码；
- 迁移：scratch、synthetic-only、full fine-tuning、LoRA。

固定主规格为：宽度 64、4 头、患者编码器 `17-64-64`、日级编码器 `23-64-64`、融合 FFN
`64-128-64`、dropout 0、输出范围 `[0,70]`。主 LoRA 使用 rank 4、alpha 8，训练全部二维
线性映射，共 6,564 个 adapter 参数；真实训练固定 batch 64、800 步，不使用验证集。

所有实验由根目录 `scripts/run_new_study.py` 统一派发。
