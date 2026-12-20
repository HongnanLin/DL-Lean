[English](guide.md) · [中文首页](../README.zh-CN.md)

# 从实验方案到可核对的结果

请在独立目录中试用。默认安装可离线执行复算，不含托管复审服务。

本页使用 `atlas-dl-lean` 1.0.1。所有项目路径相对科研项目根目录。下列命令中的文件名是示例，正式运行要换成真实输入。命令生成的 JSON 草稿只能补充事实，不能充当观测。完整可运行的最小样例见 [panel_check.py](../examples/panel_check.py)。

## 从源码安装

在 Linux 或 WSL 上使用 Python 3.10 及以上版本。证据写入使用 POSIX 文件锁。下载源码压缩包后，进入解压目录，从第三行开始即可。

```bash
git clone https://github.com/HongnanLin/DL-Lean.git
cd DL-Lean
python -m venv .venv
source .venv/bin/activate
python -m pip install .
atlas-dl-lean --version
atlas-dl-lean demo
```

命令也可以写成 `python -m atlas_dl_lean`。从[版本页](https://github.com/HongnanLin/DL-Lean/releases)下载 wheel 后，用 `python -m pip install ./atlas_dl_lean-1.0.1-py3-none-any.whl` 安装。图像近重复检查可选装 `'.[images]'`，PyTorch 诊断可选装 `'.[torch]'`。

## 单独复算一份预测

先用 `atlas-dl-lean demo --write-to demo-data` 导出数据，再运行下面的命令。已有这个目录时直接使用其中的文件。

```bash
atlas-dl-lean single-exact --plan demo-data/gold.jsonl \
  --ours demo-data/a.jsonl
```

四题中两题正确，分数为 0.5。把最后一个路径换为 `demo-data/incomplete.jsonl` 验证漏行会以退出码 2 被拒绝。

## 记录每次评测

从源码根目录执行以下示例。每个示例都会创建临时项目，使用合成输入。

```bash
python examples/record_eval.py
python examples/trial_budget.py
python examples/cold_audit.py
```

1. [记录预测](../examples/record_eval.py)用 `record_eval` 冻结方案、登记访问和尝试次数，再交给评测程序写预测。四题中一题未作答，分数为 0.75。
2. [尝试次数与显著性](../examples/trial_budget.py)用 `track_eval` 包住已有的评测程序。一次评测只包一层，失败与中断照样计数。按面板摘要关联统计文件，校正使用申报数与实际尝试数的较大值。漏报的比较按 p = 1 占位。若只报告 20 次中的一次，原始值 2/256 经过 Holm 校正得到 0.15625。
3. [独立复核](../examples/cold_audit.py)只生成证据与回复模板。开发数据保留 `[DEV_ONLY]`，不能用于主表或正式投稿。

新方案逐面板指定 `arena_class`。开发用 `synthetic_or_dev`，第二轮提醒，第三轮阻断。正式数据用 `official_hard`，须绑定公开来源、协议原文、面板和评测器摘要。详见[接入说明](recipes.zh-CN.md)。

## 视频评测

在源码仓库根目录运行以下两条命令。

```bash
atlas-dl-lean temporal-mr --plan examples/video/gold.jsonl \
  --ours examples/video/predictions.jsonl
atlas-dl-lean stats-check --input examples/video/paired.json
```

[第 3 条查询](../examples/video/predictions.jsonl) 把错误区间排在第一，正确区间排在第二。R1 只看第一名，AP 也会给第二名记分。结合[四条标注](../examples/video/gold.jsonl)，可复算出 R1@0.5 为 0.50，mAP 为 0.625。

[配对示例](../examples/video/paired.json) 另外给出一组对照得分。第 1、2 条查询来自同一视频，重采样时应一起抽。4 条查询只有 3 个独立来源，观测差值为 +0.25，95% 区间仍包含零。示例用于演示格式，样本量不足以推断真实效果。

## 划分检查

```bash
atlas-dl-lean split-audit --split-a dev.jsonl --split-b test.jsonl --group-keys video_id
```

替换成自己的文件和来源字段。即使查询 ID 全部不同，同一视频的切片也可能同时出现在训练集与测试集。检查只覆盖已提供的来源信息和可比对内容。

## 数值与梯度

以下诊断会导入 Python 文件，仅对可信本地代码运行。用于登记的 `replay` 检查使用受限表达式求值，详见下文。

```bash
atlas-dl-lean eq-check --ref ref.py:reference --impl model.py:method --shapes '2,4'
atlas-dl-lean grad-check --fn model.py:method --shape '2,4'
```

## 放量前与投稿前分别查什么

```bash
atlas-dl-lean obligations --project . --scope scale
atlas-dl-lean truth-check --project . --scope scale --preflight --out-bundle -
atlas-dl-lean obligations --project . --scope submission
```

- 在第一次评测之前，先把真实评测集登记到封存清单。只有文件、哈希和锁一致，访问次数为零，且候选和本地对照的正式预测均未生成时，`scale` 才会按面板列出 `deferred`。这些检查尚未执行。不得为通过检查提前评测、生成占位预测或清空历史。
- 放量前仍须核验协议、校准、数据与代码锁、划分、评测器和适用的对照保真、解析器、计算、梯度、开发集上限与跨模板探针。`--preflight` 不产生许可。正式放行另须有与目标、范围、当前版本一致的独立复审。
- 已有一次正式访问的面板仍执行完整核验。重复访问或记录损坏会阻断。`submission` 要求一次已登记的访问，并复算正式得分、结果行以及适用的训练轨迹、干预、配对统计和文稿证据。不指定 `--scope` 的 `obligations` 默认检查投稿条件。
- 批大小漂移按冻结权重计算两组分数的加权均值之差，取绝对值再乘 100，单位为百分点。4,000 道等权题只翻转一道时，漂移为 0.025 个百分点。`batch_changes` 单列分数升降项数和最大逐项变化，净差为零仍可能发生翻转。关闭方法后的检查继续使用逐项最大差。升级旧版时，若批次逐项分数有变动，请重新生成 `controls` 并核验 `metamorphic`。

## 1. 旧项目先查缺口

```bash
atlas-dl-lean audit-history --workspace .. --repair-plan
atlas-dl-lean audit-history --project . --full --repair-plan
atlas-dl-lean benchmark --project . --upgrade-template
```

- `--workspace` 只看同时有 `AGENTS.md` 和 `EXPERIMENT_INDEX.json` 的本地一级子目录。可以重复使用 `--project` 精确指定项目。默认复核已登记证据，`--full` 再检查源文件、基线保真、磁盘结果和文稿。大项目完整扫描需要时间。
- `--repair-plan` 输出缺项、处理建议及 `board.rows_one_based`。行号从 1 起，按 `arms` 或 `entries` 原始顺序计数。对象按 JSON 保存顺序计数。核对 `board.sha256` 后再定位。这里的行号指记录序号，与文本编辑器的行号无关。
- `no_records` 表示没有可识别的核验记录，基础设施项目也可能如此。`incomplete` 表示存在阻断。`needs_review` 仍须正式验收。`unreadable` 须先解决读取问题。盘点不会填造实验、重置封存次数、签发审稿或批准算力。
- 已有历史方案才用 `--upgrade-template`。命令保留旧工作列表，填入新版待补字段，默认只打印。没有原始数据时标 `N/A` 并缩小结论或重新取得独立证据。不得拼接开发集和留出集充作新测试集。

## 2. 新项目冻结主表

```bash
atlas-dl-lean benchmark --project . --template
atlas-dl-lean obligations --project . --template --method trainable --scorer exact --parser native
atlas-dl-lean benchmark --project . --freeze plan.json
atlas-dl-lean benchmark --project .
```

先填写 `atlas.benchmark@2` 模板。修订和事后登记须加 `--reason "具体修改原因"`。变更保留前一版的引用，已出结果的项目要披露事后选择。冻结时验证主表原文及路径约束，后续检查再验证观测是否真的存在。

| 部分 | 填写要求 |
|---|---|
| `panels.primary` | 数据集、划分、精确底座权重 ID、训练数据和预算、提示及解码、评测器、独立统计单位、指标、方向、单位、面板 ID 与协议指纹 |
| `anchor` | 同一论文、表号、`checkpoint_id` 与 `backbone` 一致，独立原始材料中的文件、行号、逐字摘录 |
| `neighbors` | 主表至少覆盖不同工作的强基线和最简对照，逐项填写相同的可比协议。保留不利结果 |
| `reported` | 同一原表的论文数值，保存位置、引用、原始精度及摘录。不从文献均值推断配对显著性 |
| `controlled` | 每个面板至多两种本地复跑，说明理由、源码、预算、`fidelity_id`、是否跨架构，登记各自预测 |
| `verification` | 用第二条命令生成并填入面板，固定评测与开发数据、预测文件、评分器、解析器、独立单位键及对照文件 |

测量用 `evaluation`，免训练的新方法用 `inference`，涉及参数训练用 `trainable`。核对理论机制时设 `mechanism=true`。正式比较需要在 `.atlas-autopilot/EVAL_LOCK.json` 的非空 `files` 中锁定原始评测集、开发集、评测器、参考和方法实现，以及对应探针和检查规格。值为 SHA-256 字符串或含 `sha256` 的对象。使用普通本地文件，避免软硬链接、私密路径和项目外输入。文件发生变化后须重新核实，留痕修订。

对照保真记录写入 `.atlas-autopilot/BASELINE_FIDELITY.json`。跨架构迁移需在 `hook_norm_audit` 记录已锁定的 `modeling_*.py`、`hook`、`normalization`、`residual` 的行号与原文、`placement` 和 `rationale`。程序核对文件及顺序，真实执行路径和物理含义仍由审阅人核对。

## 3. 分清样本、原始回答和统计单位

- `exact` 的标准答案 JSONL 每行含 `id` 和 `label` 或非空 `aliases`。预测行为 `{"id":7,"prediction":null}` 等形式，未答留在分母内。`mean` 对逐样本 `value` 聚合，不能用预先算好的平均值替代原始定位或准确率评测。
- 样本 ID 必须唯一、逐项对应。权重由冻结参考集提供。来源相同的题、图片、受试者、文档和原始视频不得伪装成多组独立观测。
- `temporal_mr` 读取 `qid`、`vid`、`duration`、`relevant_windows` 和 `pred_relevant_windows`。`temporal_hl` 使用 `relevant_clip_ids`、`saliency_scores` 和 `pred_saliency_scores`。QVHighlights 中同一原视频的切片按原视频聚类，原指标仍按查询平均。
- `yesno`、`mc`、`alias_match` 需绑定解析函数、变异测试和逐条 `raw`。`gsm8k` 复算第一个 `#### ` 后的数值。`native` 接受原生结构化回答，不能据此推断文本逐字一致。

```bash
atlas-dl-lean reference-panel --name gsm8k-test --file test.jsonl
atlas-dl-lean gsm8k-prepare --kind panel --input test.jsonl --output gold.jsonl
atlas-dl-lean gsm8k-prepare --kind answers --input completions.jsonl --output answers.jsonl
atlas-dl-lean reference-panel --name qvhighlights-val-mr --file highlight_val_release.jsonl
atlas-dl-lean reference-panel --name qvhighlights-val-hl --file highlight_val_release.jsonl
```

GSM8K 的 `completions.jsonl` 使用 `id` 从 0 起的官方题序和 `raw` 字符串，输出文件必须尚不存在。官方面板按规范化内容核对，重排不改变集合，调换题目 ID、删题、改标注或改权重会阻断对应检查。未内置的基准只能核对提交的锁、协议、一致性与可复算性，仍需外部核对官方来源。

## 4. 探针和受控实验

```bash
atlas-dl-lean arena-spec --project . --name ceiling_probe
atlas-dl-lean arena-spec --project . --name template_shift
atlas-dl-lean replay --name ceiling_probe --input ceiling.json --input dev.jsonl --input native-dev.jsonl --input upper-dev.jsonl
```

使用 `inference` 或 `trainable` 时，先把输出规格补全并纳入评测锁。`fixed` 对应固定输入，提示型任务使用 `prompted` 或带触发机制的 `gated`。

1. 登记开发集原生预测及上限预测。上限机制接受 `oracle`、`always_on`、`strong_baseline`。记录时长须在 (0, 900] 秒内。按正确优化方向重算空间，少于 2 个百分点阻断。提示型任务报告原生预测的 `truncated` 与 `format_or_neither_error`。截断率超过 30% 且格式相关比例超过 50% 时阻断。
2. 开发集或单模板最多两轮，初胜后下一轮直接上官方数据与外部模板。记录已见模板、至少两种不同未见模板原文、来源及对应预测。`template_shift` 按规格顺序输入配置、开发集及各份预测。保留最差模板成绩。`gated` 逐条记录 `fired`，任何模板触发率低于 70% 则阻断。
3. 真实来源、耗时和过去是否见过模板，需要执行日志与复审确认。系统能检查声明、内容、完整性和阈值，不能观察未登记的尝试。

## 5. 采集与复算

`registry` 输出当前实现支持的 18 种证书。`replay` 在本机复算一次。`certify` 还会登记成功的结果，按顺序绑定输入及内容指纹。一个面板有多种方法或种子时用 `--id` 区分。以下按依赖顺序列出 `--input`，每个文件用一次该选项。

| `--name` | 有序输入 | 关键点 |
|---|---|---|
| `scoop_check` | 检索快照、候选卡、独立对照 | 可选的文献重合提示，供研究者判断 |
| `shortcut_audit` | 训练集、开发集、评测集 | 标签分布、单个特征和简单预测器的表现 |
| `eq_check` | 规格、参考实现、目标实现 | 按元素核对前向、方向导数与不同尺寸 |
| `grad_check` | 规格、目标实现 | 梯度连通、遮罩与指定约束，形状和等价检查一致 |
| `traincheck` | 步骤记录 | 至少前三步的训练状态和参数变化 |
| `eval_mutate` | 评测器等 Python 或 shell 源文件 | 只做静态检查，须覆盖申明的代码 |
| `parser_check` | 解析规格、解析器源码 | 同时检查合法和干扰输入 |
| `metamorphic` | `controls` 生成的报告 | 重读逐条预测，关闭方法、改变批大小、安慰剂对照 |
| `single_exact` / `single_mean` | 面板、本方预测 | 条数、ID、权重、无效回答及对应得分 |
| `paired_exact` / `paired_mean` | 面板、本方预测、对照预测 | 相同分母、逐项变化、输出一致性 |
| `temporal_mr` / `temporal_hl` | 标注、单个方法的预测 | 双方分别复算，禁止用预先算好的查询均值替代 |
| `split_audit` | 开发集、正式评测集 | 同源切片、归一化文本、模式及可选图像近重复 |
| `stats_check` | `pairs` 生成的检验集合 | 保留完整配对和聚类，对所有对照一起校正 |
| `ceiling_probe` | 探针规格、开发集、原生预测、上限预测 | 重算改进空间 |
| `template_shift` | 模板规格、开发集、两种或更多预测 | 每个模板独立计分 |

证书重放使用受限 Python 语法树解释小型纯函数，不导入实验模块。等价性规格例如 `{"function":"method","reference":"reference","shapes":[[2,4]]}`。梯度规格去掉 `reference`，按需添加 `masked_indices` 或 `nonnegative`。支持 1–4 个输入，原始尺寸和变换奇偶后的每组输入元素总数分别不超过 128。复杂模型应抽取可验证核心，并另外验证挂接、参数和执行日志。`eq-check`、`grad-check` 与 `eval-mutate --parser` 会导入用户代码，只能用于已信任的本地诊断。

### 可训练方法

用 `OptimizerTrace` 在第一次前向之前记录稠密参数。以下片段放进现有训练循环，`optimizer.step()` 每次只执行一遍。混合精度先完成梯度反缩放。最后的预测文件和冻结的评测面板必须已写好再保存记录。

```python
from pathlib import Path
from atlas_dl_lean.training import OptimizerTrace

trace = OptimizerTrace(model, project=Path("."), panel_key="primary")
for step, batch in enumerate(batches, 1):
    optimizer.zero_grad(set_to_none=True)
    loss = compute_loss(model, batch)
    loss.backward()
    if step <= 3:
        with trace.step(loss):
            optimizer.step()
    else:
        optimizer.step()
write_predictions(model)
trace.save()
```

该采集器会暂存参数的 CPU 副本。大型模型先设置 `max_snapshot_bytes`，延迟初始化、复数或分片权重需单独适配。断开的参数、优化器未更新和冻结权重漂移分别报告。遥测记录用来发现异常，仍需核对记录确实来自所声称的作业。

### 面板与对照

```bash
atlas-dl-lean sealed-test --project . --action register --name heldout --path gold.jsonl
atlas-dl-lean sealed-test --project . --action access --name heldout --reason "按冻结协议评估"
atlas-dl-lean certify --project . --name split_audit --input dev.jsonl --input gold.jsonl
atlas-dl-lean certify --project . --name single_exact --input gold.jsonl --input answers.jsonl --id measured
atlas-dl-lean controls --project . --native native.jsonl --off off.jsonl --batch batch.jsonl --placebo placebo.jsonl
atlas-dl-lean pairs --project . --panel-key primary
atlas-dl-lean board-ci --project . --panel-key primary
atlas-dl-lean obligations --project .
```

- 登记应在接触留出集之前进行，记录访问后才正式评测。该工具只能核对已登记访问，无法拦住绕过工具的直接读取。
- `controls` 适用于改进方法。`--placebo` 只在机理主张下提供。`pairs` 适用于有本地对照的面板。将对应输出另存为冻结方案所用的文件后，分别登记 `metamorphic` 和 `stats_check`。时序评测要登记每一个方法的完整复算。
- `board-ci` 只打印建议字段，不写入看板。按独立来源成组重采样 4,000 次，固定种子 2026，组内保留权重。对照取本方减对照，低指标更优时负数有利。对照较多时顶层区间对应最强对照，`paired_vs_<id>` 各自保留。没有本地配对预测时只能生成 `self` 区间，不能宣称优于论文基线且达到统计显著。
- `stats_check` 同时计算双侧符号翻转检验，非零簇数不超过 16 时精确枚举，否则进行 Monte Carlo 抽样，并对一组比较做 Holm 和 BH 校正。只算出检验不表示显著。
- 看板每条观测绑定 `arm_id`、`role`、`track`、`metric_name`、`direction`、`backbone_id`、`eval_panel_id`、`protocol_fingerprint`、`n_samples`、`score`、`metric_source`、`artifact_sha256` 与 `evidence_paths`。按原始精度保存 `score`，论文显示时再舍入。至少 30 个样本的候选需报告区间。历史清单的 `missing_candidate_ci` 与来源缺失可能落在同一行，不能相加。
- `metric_source` 接受 `metrics.json#results[0].accuracy`。遇到字段自身含小数点或斜杠，使用 [RFC 6901 JSON Pointer](https://www.rfc-editor.org/rfc/rfc6901.html) 片段，例如 `metrics.json#/arms/method_0.3~1dev/score`。也可调用 `atlas_dl_lean.documents.metric_pointer("arms","method_0.3/dev","score")` 生成井号后的部分。

## 6. 正式校准

```bash
atlas-dl-lean certify --project . --name single_exact --id calibration --input calibration.jsonl --input baseline.jsonl
atlas-dl-lean calibration-source --project . --check-id calibration --file official-table.txt --line 12 --quote "Native 50.0" --precision 1 --source-unit points
```

请替换示例中的论文摘录和行号。校准面板须纳入评测锁。原始来源须与本地观测和自己的文稿分开。本方方法不能拿自身预测作为独立底座校准。`HARNESS_LOCK.json` 中的 `model_id`、`anchor_model_id` 必须与锚定的权重一致，`official_score`、`measured_score`、`score_unit`、`metric_source`、`artifact_sha256`、`official_citation`、`n_samples` 均须有依据。`score_unit` 和原表的 `source_unit` 各自按 `points` 或 `fraction` 声明。

当前允许偏差最多 1.5 个百分点，配置只能收紧。需要 `status="passed"`、`full_official=true`、`smoke_only=false`、`n_samples>=50` 和正式评测全量分母。仅达到 50 题无法证明使用了完整评测。内置官方基准还要核对内容与题目身份。

多个面板时，主记录默认对应 `primary`，也可在锁中指定 `panel_key`。各面板的校准记录都要有各自的 `eval_panel_id` 和 `protocol_fingerprint`。其余面板逐一放在 `additional_calibrations` 下，用面板键索引。每项包含 `harness`（同样的校准字段）、`excerpt`、`check_id`、`precision` 和 `source_unit`。不能跨底座或跨协议共用一份预测。命令一次绑定整份锁。多面板实际样例见 [test_arena.py](../src/atlas_dl_lean/tests/test_arena.py)。

## 7. 论文、独立复审与放行

```bash
atlas-dl-lean claims --project . --template
atlas-dl-lean claims --project . --bind claim-source.json
atlas-dl-lean truth-check --project . --scope submission --preflight --out-bundle -
atlas-dl-lean review-id --project . --input paper/main.tex --input paper/CLAIMS.json
atlas-dl-lean truth-check --project . --scope submission --target-id EXPERIMENT_ID --out-bundle -
```

- 主张逐项绑定本方及对方单元格、引用、证书、原文、反证、适用范围和可推翻条件。保留输、赢和显示精度下的并列。文稿、表格、引用、预测或评测源码变化后须重新检查。
- 配对推断须引用同面板对照和证书。只有原文数值的工作只能做描述性比较。未运行结果标 `N/A`。声称零退化需同时报告翻转与逐字一致率。
- `--out-bundle -` 只打印 JSON。需要留存报告时使用新文件名。`probe_only`、`--preflight`、`--skip-static-scan` 都不能签发正式放行。`scale` 与 `submission` 是不同的复审范围。写作预检没有文稿时允许检查写作准入，最终交付仍须核对论文。
- `review-id` 的 `--input` 可重复。复审需覆盖实际待核对内容。独立包不会读取本机对话记录。正式核验需使用可信的独立评审入口，核对目标、范围、证据版本、审核方和事件先后。旧版通过记录无法盖过同版后续反对意见，重叠或未完成的审阅不能擅自替代正式结论。
- 通过独立安装运行正式复审时，由可信运行环境指定绝对路径 `ATLAS_PLATFORM_ROOT`，或同时指定 `ATLAS_AGENTS_DIR` 和 `CODEX_BRIDGE_DIR`。平台内置分发版按平台路径定位。不要指向待审项目自建的收件箱。文件哈希核对内容一致性，审批来源的可信度依赖平台存储和进程权限。
- 检验直接读取非私密的普通项目文件，跳过项、读取失败和大文件限制在报告中可见。若输入在检查期间改变，须先等写入完成再核对。大型源码树建议显式运行完整检查。不要用目录扫描代替明确的输入和产物登记。

## 独立复核

新版正式复核只判断证据能否支持结论。可以省略 `novelty`。若主动纳入文献对照，重合风险供研究者判断，冻结的文件仍要完整可复算。已记录的明确否决继续有效。

```bash
atlas-dl-lean cold-audit-pack --project . --scope submission
atlas-dl-lean bounty-brief --project . --scope submission \
  --target-id paper --input .atlas-autopilot/COLD_AUDIT_BUNDLE.json
```

这两条命令只准备材料。通过可信平台把原始指令与冻结文件交给独立审查者。复核人先用证据逐一检验三项质疑，再给出判断。存在成立的质疑时判 `FAIL`，还有未决问题时判 `UNVERIFIED`，三项均被排除后才能判 `PASS`。材料、目标或范围变化时要重新核对。详见[完整操作与边界](recipes.zh-CN.md)。
