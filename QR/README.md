# Quantile-regression baselines

- **LQR**：固定正则的线性分位数回归。
- **NN-QR**：固定 23 维输入的 MLP 直接分位数网络。
- **Set-QR**：患者共享 MLP、Mean Pool 与 23 维日级编码组成的集合分位数网络。
- **NN-PTO**：固定 23 维输入的负二项分布 MLP；对半单位日需求计数做极大似然估计，并输出条件分位数。

所有方法只用 2013–2018 训练；2019 是唯一测试期，不参与 checkpoint 或超参数选择。神经模型固定训练 800 步并使用最终 checkpoint。统一入口为 `scripts/run_new_study.py`。
