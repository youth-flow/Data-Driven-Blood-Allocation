# PTO

Predict-then-optimize 条件分布方法族：

- `L`：线性位置模型；
- `NN`：固定维度输入的 MLP；
- `Set`：患者集合 mean pooling；
- `Flat`：患者独立 hurdle 与日级新增需求卷积。

标准结构为 `configs / src / scripts / tests`；四个架构分别位于
`src/pto/{linear.py,nn.py,set.py,flat.py}`。`Normal` 与 `Lognormal`
是 `src/pto/distributions.py` 中的正交 `family` 参数，不复制模型目录。
