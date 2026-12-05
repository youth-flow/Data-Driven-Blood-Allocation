# wSAA

条件加权经验分布方法族：

- `kNN`：k 近邻等权经验分布；
- `Kernel`：自适应 tricubic kernel 权重；
- `RF`：随机森林 exact same-leaf 权重。

标准结构为 `configs / src / scripts / tests`；三个变体分别位于
`src/wsaa/{knn.py,kernel.py,rf.py}`，最终都计算精确加权经验分位数。
