# SAA baselines

- **SAA**：训练期需求的固定经验 0.9 分位数。
- **wSAA**：固定随机森林叶权重得到条件经验分位数。

两者参数在测试前冻结，不使用 2020 数据调节。统一入口为 `scripts/run_new_study.py`。
