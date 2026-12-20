# 验证了什么

[English](validation.md) · [中文首页](../README.zh-CN.md) · [使用手册](guide.zh-CN.md)

以下对照使用已有预测或合成输入核验**评测代码**。报告保留汇总指标和输入文件摘要，数据集、第三方实现和模型权重由各自的项目提供。这些结果不能用于宣称新模型性能、研究创新性或未知场景的检出率。

## 1.0.1 测试环境

| Linux，CPU | NumPy | 通过的检查 |
| --- | --- | --- |
| Python 3.10.21 | 1.24.0 | 218 项测试 |
| Python 3.12.3 | 1.26.4 | 218 项测试 |
| Python 3.13.2 | 2.2.6 | PyTorch 2.8.0+cpu，238 项测试和 358 个子用例 |

前两个环境没有安装 PyTorch。每个环境中，`unittest` 启动了 232 项测试，218 项通过、14 项单独跳过。另有一个测试类 `OptimizerTests` 在初始化时整组跳过，其中 6 项没有启动。因此日志共列出 15 条跳过记录。第三个环境使用 pytest 和 CPU 版 PyTorch，238 项全部通过。

测试还会核对双语首页的输出和[试验次数示例](../examples/trial_budget.py)。本版重新跑通了下方的开发样例、梯度和统计报告。外部数据集对照保留之前验证的结果，输入以摘要标识。

## 对照结果

| 检查 | 输入 | 结果 |
| --- | --- | --- |
| [QVHighlights](validation/qvhighlights.json) | 474 个原始视频、1,550 条验证集查询 | 84 项时刻定位指标和 6 项高光指标均与官方样例报告在公布精度上一致 |
| [GSM8K](validation/gsm8k.json) | 1,319 个官方答案、4,096 条生成字符串 | 与参考答案提取器逐条一致 |
| [梯度](validation/gradients.json) | 6 类 CPU 双精度小型算子 | 72 次前向比较、24 次 PyTorch 梯度检查、132 份向量雅可比积通过 |
| [配对统计](validation/statistics.json) | 48 组符号翻转对照、8 种加权聚类规模 | 与 SciPy 及独立计算核对，绝对容差为 5.1 × 10⁻⁷ |
| [开发样例](validation/development.json) | 9 个正常样例、30 个故意出错的样例 | 9 个正常样例全部通过，30 个错误样例全部拦截 |

### 视频指标

用 [Moment-DETR 官方示例预测](https://github.com/jayleicn/moment_detr/tree/b7e553ac3b0c898ee6b85e03ee507c064eab89ca/standalone_eval) 复算，完整验证集 R1@0.5 为 53.94%，R1@0.7 为 34.84%，mAP 为 32.20%。Very Good 高光的 Hit@1 为 55.55%，mAP 为 35.65%。同一查询可覆盖多个时长区间，不能将各组条数相加作为总分母。

样例有 13 条高光序列少一段，另有 2 条查询的候选时间越界。本次复算保留了参考实现对这些情形的处理。[面板核对记录](validation/panels.json) 另行测试换序、缺失和篡改输入。

### 如何解读通过

[四题示例](../src/atlas_dl_lean/demo.py) 演示漏题为什么会阻止比较。[完整流程示例](validation/example.json) 中所有面板检查都通过，但仍缺校准证据。[回归用例](../src/atlas_dl_lean/tests/test_release_scopes.py) 还覆盖未开启的测试集、重复访问、过期复审、加权批次漂移、正负翻转抵消和关闭方法后的逐项不一致。

## 复跑

从源码仓库根目录运行。梯度和 GSM8K 参考检查需要适合当前机器的 PyTorch，CPU 版即可。普通示例无需 PyTorch 或第三方数据。

```bash
python -m pip install -e '.[test,validation,torch]'
python -m pytest -q
python examples/panel_check.py
python scripts/regression_cases.py --require-clean
python scripts/verify_gradients.py
python scripts/verify_statistics.py
```

外部对照还需准备指定版本的 [grade-school-math](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) 与 [Moment-DETR](https://github.com/jayleicn/moment_detr/tree/b7e553ac3b0c898ee6b85e03ee507c064eab89ca) 可信源码目录，分别赋给环境变量 `GSM` 和 `MR`。把 [QVHighlights](https://qvhighlights.com/) 验证集标注 `highlight_val_release.jsonl` 的文件路径赋给 `QV`。两个参考脚本会按摘要核对版本并运行所指定的第三方代码。

```bash
GOLD="$GSM/grade_school_math/data/test.jsonl"
EVAL="$MR/standalone_eval"
python scripts/verify_references.py "$GOLD" "$QV"
python scripts/verify_gsm8k.py "$GSM/grade_school_math/dataset.py" "$GOLD"
python scripts/verify_qvhighlights.py "$EVAL" "$QV" "$EVAL/sample_val_preds.jsonl"
```

对照时请核对上表链接中的文件摘要和依赖版本。安装包的隔离验证命令见[贡献指南](../CONTRIBUTING.md)。
