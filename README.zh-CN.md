<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

# ![DL-Lean。A 答对前两题，B 答对后两题，两次准确率都是 50%。](docs/assets/dl-lean.svg)

<p align="center"><strong>逐题核验，找出总分掩盖的变化。</strong></p>
<p align="center">
  <a href="docs/guide.zh-CN.md">使用手册</a> ·
  <a href="docs/validation.zh-CN.md">验证记录</a> ·
  <a href="https://github.com/HongnanLin/DL-Lean/releases">下载版本</a> ·
  <a href="https://github.com/HongnanLin/DL-Lean/issues/new/choose">提意见</a>
</p>

两次准确率都是 **50%**，模型表现就没变吗？上图中，B 修正了 A 的两道错题，同时答错了 A 原来答对的两道题。只看平均分，四次变化全都看不见。

DL-Lean 是一个用于核验深度学习实验的 Python 工具包。它按 ID 对齐预测，复算得分，检查数据划分与训练轨迹，还能把论文里的数字追溯到原始证据。核心功能在本地用 NumPy 运行，无需 GPU、平台账号或模型下载。

## 用四道题试一遍

在 Linux 或 WSL 下使用 Python 3.10 及以上版本。可以直接[下载安装包](https://github.com/HongnanLin/DL-Lean/releases/latest)，也可以用 Git 在独立环境中安装。

```bash
python -m venv .venv
source .venv/bin/activate
repo=https://github.com/HongnanLin
python -m pip install \
  "git+$repo/DL-Lean.git@v0.2.1"
atlas-dl-lean demo
```

```json
{
  "synthetic": true,
  "n": 4,
  "accuracy_a": 0.5,
  "accuracy_b": 0.5,
  "wins_b": 2,
  "losses_b": 2,
  "decision_flips": 4,
  "missing_row_blocked": true
}
```

示例还故意删掉一条预测。DL-Lean 会拒绝这次比较，避免漏掉的样本悄悄改变分母。

## 换成自己的预测

把示例导出到一个**尚不存在**的目录，再换成自己的答案和预测。三个 JSONL 文件使用同一组 ID，每行一条记录。

```bash
atlas-dl-lean demo --write-to demo-data
atlas-dl-lean paired-exact \
  --plan demo-data/gold.jsonl \
  --ours demo-data/b.jsonl \
  --rival demo-data/a.jsonl
```

| 文件 | 一条记录 | 含义 |
| --- | --- | --- |
| `gold.jsonl` | `{"id":1,"label":"yes"}` | 固定的参考答案 |
| `a.jsonl` | `{"id":1,"prediction":"yes"}` | 基线模型 |
| `b.jsonl` | `{"id":1,"prediction":"no"}` | 候选模型 |

未作答的题保留 `"prediction": null`。缺失或重复的 ID 都会使比较失败。要检查回答是否逐字一致，在两份预测中都提供 `raw`。缺少原文时，逐字一致率返回 `null`。

## 从研究问题选检查项

| 想查什么 | 推荐入口 |
| --- | --- |
| 公式写进代码后，前向值或梯度变了吗？ | [数值与梯度](docs/guide.zh-CN.md#数值与梯度) · `eq-check`、`grad-check` |
| 训练时，该更新的参数真的更新了吗？ | [训练轨迹](docs/guide.zh-CN.md#可训练方法) · `traincheck` |
| 训练集和测试集有没有共享来源？ | [划分检查](docs/guide.zh-CN.md#划分检查) · `split-audit` |
| 同一视频下多条查询放在一起算，提升还成立吗？ | [配对统计](docs/guide.zh-CN.md#面板与对照) · `stats-check` |
| 视频定位和高光检测的指标能否复现？ | [视频评测](docs/guide.zh-CN.md#视频评测) · `temporal-mr`、`temporal-hl` |
| 论文里的数字能追溯到原始预测吗？ | [证据核对](docs/guide.zh-CN.md#放量前与投稿前分别查什么) · `certify`、`claims`、`truth-check` |

用 `atlas-dl-lean registry` 查看全部 16 种复算检查。[完整示例](examples/panel_check.py) 展示了为什么分数已经复算通过，缺少校准证据仍会阻止放量。

## 验证过什么

- **QVHighlights** · 用官方示例预测复算 1,550 条验证集查询，90 个定位与高光汇总指标全部与官方公布精度一致。
- **GSM8K** · 对 1,319 个官方答案和 4,096 条生成字符串逐项核对，解析结果与参考实现一致。
- **开发测试** · 9 个有效样例全部通过，30 个故意出错的样例全部被拦截。它们只覆盖已知的错误类型。

[验证记录](docs/validation.zh-CN.md) 给出了数据版本、结果与复跑命令。上述数字衡量评测实现是否一致，不代表新模型成绩。

## 适用范围与反馈

DL-Lean 只检查实际给出的输入和证据，不能证明任意输入下程序都正确，也不能判断研究创新性。项目名来自对小型可复算检查的兴趣，代码使用 Python，不依赖 Lean 证明助手。正式复审结论另需接入可信的独立复审系统。

可以[咨询用法](https://github.com/HongnanLin/DL-Lean/issues/new?template=03-question.md)、[报告误判](https://github.com/HongnanLin/DL-Lean/issues/new?template=01-check.yml)，也可以[建议新的检查项](https://github.com/HongnanLin/DL-Lean/issues/new?template=02-idea.yml)。中英文都可以，请使用合成数据。

[参与贡献](CONTRIBUTING.md) · [版本记录](CHANGELOG.md) · [MIT 许可证](LICENSE)
