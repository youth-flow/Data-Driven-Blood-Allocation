# E2E

端到端条件分位数方法族：

- `L`：线性分位数回归；
- `NN`：固定维度输入的 MLP；
- `Set`：日级状态编码与患者集合 mean pooling。

标准结构为 `configs / src / scripts / tests`；三个变体分别位于
`src/e2e/{linear.py,nn.py,set.py}`，公共 E2E 数值实现由
`src/e2e/core.py` 维护。
