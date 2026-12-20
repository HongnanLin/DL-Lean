<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

# ![DL-Lean。两次准确率都是 50%，B 比 A 改对两题，也改错两题。](docs/assets/dl-lean.zh-CN.svg)

<p align="center">
  <a href="#快速上手">上手</a> ·
  <a href="docs/guide.zh-CN.md">使用指南</a> ·
  <a href="docs/validation.zh-CN.md">验证记录</a> ·
  <a href="https://github.com/HongnanLin/DL-Lean/releases/tag/v1.0.1">v1.0.1</a> ·
  <a href="LICENSE">MITNC-1.0</a>
</p>

**DL-Lean 帮你核对深度学习实验结论的依据。** 给它一份标准答案和两份预测，就能按样本 ID 对齐，重算分数，数清改对、改错了多少题。你也可以检查训练中哪些参数真的更新了，记录每次评测，再从论文表格追溯到原始结果。

核心功能在 Linux 或 WSL 上使用 Python 3.10+ 和 NumPy 即可运行。下面的例子只用 CPU 和合成数据。

## 快速上手

从发布页下载 [wheel 安装包](https://github.com/HongnanLin/DL-Lean/releases/download/v1.0.1/atlas_dl_lean-1.0.1-py3-none-any.whl)，或在有 Git 的环境里直接运行下面的命令。

```bash
python -m venv .venv
source .venv/bin/activate
repo=https://github.com/HongnanLin
python -m pip install \
  "git+$repo/DL-Lean.git@v1.0.1"
atlas-dl-lean demo
```

先看 **`decision_flips: 4`**。两次都答对了两题，但答对的是完全不同的两题。示例还故意删去一行预测，DL-Lean 会拒绝这份文件，防止分母悄悄变化。

<details>
<summary>展开查看完整输出</summary>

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

</details>

## 换成自己的预测

把示例写入一个**尚不存在的目录**，再从文件复算一次。

```bash
atlas-dl-lean demo --write-to demo-data
atlas-dl-lean paired-exact \
  --plan demo-data/gold.jsonl \
  --ours demo-data/b.jsonl \
  --rival demo-data/a.jsonl
```

把下面三份 JSON Lines 文件换成自己的数据。每个 ID 在每份文件里各出现一次。

| 文件 | 第一行 | 用途 |
| --- | --- | --- |
| `gold.jsonl` | `{"id":1,"label":"yes"}` | 标准答案 |
| `a.jsonl` | `{"id":1,"prediction":"yes"}` | 基线 |
| `b.jsonl` | `{"id":1,"prediction":"no"}` | 新方法 |

没作答也保留这一行，写成 `"prediction": null`。ID 缺失或重复都会报错。要核对逐字一致率，两边都要保留 `raw` 原文，否则该项显示为 `null`。

只有一份预测时可以用 [`single-exact`](docs/guide.zh-CN.md#单独复算一份预测)。做视频定位或高光检测，可以直接试[四条视频查询的例子](docs/guide.zh-CN.md#视频评测)。

## 多试几次，结论会变吗？

假设选中的方法在 8 个相互独立的样本组上全赢。对每组差值做正负翻转，一共有 256 种组合，只有全正和全负同样极端。双侧检验得到的原始 p 值为 **0.0078125**。

如果你在同一份数据上试了 20 个配置，只报告其中一个，预测文件本身并没有变化。把尝试次数计入多重比较校正，结论就变了。

![Holm 校正后的 p 值从一次尝试的 0.007812 升到二十次尝试的 0.15625，越过 0.05。](docs/assets/trials.zh-CN.svg)

按 0.05 的阈值，这次领先已不足以支持显著性结论。在源码目录运行 [`python examples/trial_budget.py`](examples/trial_budget.py) 就能复现两行结果。[查看尝试次数的计算方式](docs/guide.zh-CN.md#记录每次评测)

## 按问题选择检查

| 你想知道什么 | 从这里开始 |
| --- | --- |
| 开发集结果能放进主表吗？ | [面板规则](docs/guide.zh-CN.md#记录每次评测) · `greenhouse-guard` |
| 实现和公式一致吗？ | [数值与梯度](docs/guide.zh-CN.md#数值与梯度) · `eq-check`、`grad-check`、`property-check` |
| 哪些参数真的更新了？ | [训练记录](docs/guide.zh-CN.md#可训练方法) · `traincheck` |
| 重复样本或数据捷径能解释得分吗？ | [数据检查](docs/guide.zh-CN.md#划分检查) · `split-audit`、`shortcut-audit` |
| 同一视频里的多条查询如何统计？ | [按视频分组](docs/guide.zh-CN.md#视频评测) · `stats-check` |
| 论文中的数字能追溯到原始证据吗？ | [主张与复审](docs/guide.zh-CN.md#独立复核) · `claims`、`cold-audit-pack`、`truth-check` |

`atlas-dl-lean registry` 列出 18 种可复算的检查及输入顺序。[完整面板示例](examples/panel_check.py) 演示了为什么 8 项检查全过，仍需补齐官方基线校准。

## 已经验证了什么？

- [QVHighlights](docs/validation/qvhighlights.json) · 复算 1,550 条验证查询，84 个视频定位指标、6 个高光指标均在参考报告的显示精度下吻合。
- [GSM8K](docs/validation/gsm8k.json) · 1,319 份官方答案与 4,096 条生成文本的答案提取结果均与参考实现一致。
- [开发测试](docs/validation/development.json) · 接受 9 份正常输入，拒绝 30 份故意破坏的输入。

这些对照检验评分器和具体的已知错误。[验证记录](docs/validation.zh-CN.md) 给出了输入来源、复现命令和适用范围。

DL-Lean 只能核对已记录的证据。它无法观察未登记的试验，也无法证明任意输入下的正确性。文献重合只作提示，**创新性由研究者判断**。正式复核仍需独立审查者与可信回执。工具用 Python 编写，无需安装 Lean 定理证明器。

## 许可与反馈

从 v1.0.1 起，源码按 [MIT + NO CLAUDE 1.0](LICENSE)（`LicenseRef-MITNC-1.0`）提供。第 2 条排除 Anthropic 及条款列明的相关方。该条也规定了再分发和独立使用的条件。先前发布的版本保留原许可。

[报告复算差异](https://github.com/HongnanLin/DL-Lean/issues/new?template=01-check.yml) · [建议新检查](https://github.com/HongnanLin/DL-Lean/issues/new?template=02-idea.yml) · [使用提问](https://github.com/HongnanLin/DL-Lean/issues/new?template=03-question.md) · [参与贡献](CONTRIBUTING.md) · [版本记录](CHANGELOG.md)

欢迎中英文反馈。请用能复现问题的最小合成数据。
