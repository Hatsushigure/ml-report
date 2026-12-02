# 机器学习课程实验：逻辑斯蒂回归

使用 scikit-learn 内置乳腺癌诊断数据集完成恶性/良性二分类，比较标准化逻辑斯蒂回归与多数类基线，并生成指标、预测、系数表和图表。

## 运行

```powershell
uv sync
uv run ml-report --output-dir outputs
```

项目使用 uv 管理 Python 依赖。输出包括 `metrics.json`、`predictions.csv`、`top_coefficients.csv`、`confusion_matrix.png` 和 `roc_curve.png`。
