# Quantile-regression baselines

- **LQR**：固定正则的线性分位数回归。
- **GBQR**：固定参数的梯度提升分位数回归。
- **DeepQR**：患者编码、Mean Pool 与日级编码组成的直接分位数网络。

所有方法使用同一 2013–2019 训练期和冻结的 2020 测试期，不做测试集调参。统一入口为 `scripts/run_new_study.py`。
