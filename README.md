# 机器学习课程实验：逻辑斯蒂回归

使用 scikit-learn 内置乳腺癌诊断数据集完成恶性/良性二分类，比较标准化逻辑斯蒂回归与多数类基线，并生成指标、预测、系数表和图表。

## 运行

```powershell
uv sync
uv run ml-report --output-dir outputs
```

项目使用 uv 管理 Python 依赖。输出包括 `metrics.json`、`predictions.csv`、`top_coefficients.csv`、`confusion_matrix.png` 和 `roc_curve.png`。

## 作业文档

- [作业报告草稿](docs/作业报告草稿.md)
- [人工操作与提交指南](docs/人工操作指南.md)

课程格式要求填写真实人工/AI 时间、提交真实 AI 对话截图，并由学生完成质量校对与分析。指南提供逐项操作流程，相关内容需按实际经历填写。
