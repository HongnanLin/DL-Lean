# DL-Lean 1.0.1 使用说明

在仓库内设置 `PYTHONPATH=src`，下文用安装后命令 `atlas-dl-lean`。等价的源码入口为 `python -B -m atlas_dl_lean.cli`。独立命令只给出诊断。放量和投稿仍要通过 `truth-check`、项目流程和独立审查。所有示例均可只用 CPU。

## 1 · 接入已有评测

[五行示例](../examples/record_eval.py) 使用新项目目录和一个显式方案。对照来源必须在项目内，表头和两行数值独立存在。每行形如 `method_id 0.75`，每个来源与分母都可复查。未作答也要输出该 id 和 `prediction: null`。SDK 先冻结方案、评测器和数据，登记访问，再把可写预测路径交给调用者。可用 `baseline_path` 指向另一个已冻结的预测文件。退出上下文时自动生成 `run_receipt.json`、看板和完成标记。

- 未完成、异常或删行均不能通过复核。失败尝试不回收访问权。不要覆盖既有冻结评测或把不同实验混在同一份看板中。
- `obligations --project .` 独立核对证据是否完整。它无法代替正式放行。
- 旧版模块名、@1 考场和历史评测仍按各自冻结的定义重放。新建考场默认 @2，保留解析崩坏、分母和样本对齐硬检查。项目主动设置 `policy.min_headroom_pp`、`policy.min_fire_rate` 后才会使用这些数值指标，`action` 可选 `warn` 或 `block`。

## 2 · 可选的文献对照

DL-Lean 负责验证已登记的证据。是否新颖、是否值得投稿由研究者判断。只需评测核验时跳过本节，方案中省略 `novelty` 及相关文件。

在 `claim.json` 中只填五个字段，使用常见数学名称和真实作用位置。公开检索词通过独立参数传入，默认离线，不会自动上传主张。

```json
{
  "problem": "classify a sequence",
  "mechanism": "orthogonally project onto a learned subspace",
  "intervention": "last hidden representation",
  "objective": "minimize cross entropy",
  "protocol": "unseen groups under a fixed decoding budget"
}
```

```sh
atlas-dl-lean scoop-check --claim claim.json --query "orthogonal projection classification" \
  --cache search.json --card cold.json --online
atlas-dl-lean scoop-check --claim claim.json --query "orthogonal projection classification" \
  --cache search.json --card cold.json --review review.json
```

首次联网只用上述公开关键词，四个适配器并行处理。它们使用 [Semantic Scholar Graph](https://www.semanticscholar.org/product/api/tutorial)、[OpenAlex](https://help.openalex.org/api/)、[arXiv Atom](https://info.arxiv.org/help/api/user-manual.html) 和可选的本机 `local-tools call --read-only --deny-external-effects paper_query`。不接入密钥。冻结缓存记录缺失、错误、恢复快照、命中数、论文标识与来源。已有缓存始终重放，如需刷新请用新文件名。标题去重后按各源的倒数排名之和排序。内容摘要校验与重新排序一并执行。

把 `cold.json` 单独交给未参与方案设计的审阅人。论文内容均按不受信任的引文处理。独立复审的 `review.json` 应包含以下数据。

- `card_sha256` 取首次命令返回的规范化内容摘要。不要用文件排版后的字节摘要替代。
- `candidates` 逐项同顺序覆盖 Top-K。每项含 `id`、`problem`、`mechanism`、`intervention`、`protocol`。四项原语各自须在 `quotes` 对应轴的原文片段中可定位，原文须能在对应论文的标题或检索片段中复查。另给出四个布尔值的 `equivalent` 字典，允许识别用词不同的同构机制。证据不够应要求补充或重新检索。
- `differences` 是按命中论文标识索引的说明字典。每条提供 `axis`、`ours`、`prior`、`falsifier`，绑定双方实际描述与可证伪后果。相同原语的换名不能作为差异。通过结构检查仍需人判断语义是否成立。
- 重合风险、审查意见不全和缺少来源会提示人工核对。程序不会把高重合直接当成研究结论错误。已登记的材料必须完整且可复算，篡改证据或缺失已冻结文件仍会阻断。检索成功无法证明全球不存在先例。`review_evidence` 只处理另行提供的同题评审意见，质疑与肯定并存时提示复核。

可选择将 `novelty` 放入方案，字段为 `snapshot`、`card`、`review` 三个项目相对路径及 `claim_sha256`。建议逐项审阅排名前三的可用候选。所有来源在冻结时绑定。

## 3 · 正式面板与开发面板

`benchmark --project . --template` 生成带 `integrity_profile` 的方案。每个面板都要声明 `arena_class`，命令 `greenhouse-guard --project . --use scale` 从实际访问推算下一轮，不接受自填轮数。旧项目可用 `--upgrade-template` 制作草稿，保留所有已有证据后再审阅冻结。历史未分级方案不具有新版五层保证。

- `synthetic_or_dev` 的凭据和看板必须保留 `[DEV_ONLY]`。主表引用会被拒绝，连续两轮提醒切换，第 3 轮阻断。失败访问仍计数。把文件改名或删水印不能提升证据等级。
- `official_hard` 要在面板的 `official` 中注明 `dataset_source` 的公开 HTTPS 地址，`protocol_excerpt` 的 `file,line,quote`，以及独立核验的 `panel_sha256,evaluator_sha256`。来源和评测器字节在冻结时核对。仅登记上述真实官方面板才重置轮次。文件来源的真实性仍需要独立确认。
- 原始数据只能在正式获准的评测阶段访问。工具能核对经它登记的访问，无法观察用户进程的全部文件读取。

## 4 · 数据捷径诊断

只对已授权用于统计的划分运行。不要用本命令查看任何封存考题。受管流程在官方评测前只绑定文件指纹，正式评测后才复算标签与特征。

```sh
atlas-dl-lean shortcut-audit --train train.jsonl --dev dev.jsonl --test test.jsonl \
  --group-key subject_id --output shortcut_report.json
```

每行须含唯一 `id`、分类 `label`，可选 `text/question/prompt`、`duration`、`option_position`、`answer` 和分组键。三组源对象不能交叉。回答只用于统计首词，不能用于拟合。只在训练集做分组五折，逐折拟合词表和标准化，开发与测试集始终用训练所得的固定分类器打分。报告含类别先验、首词熵、单特征含反向的 AUROC、相关系数、线性探针相对多数类提升、标签总变差和特征分布差异。分组不足时不伪造五折结果。

类别与单特征基准阈值默认 0.65。词面探针要求准确率至少 0.65 且领先多数类至少 0.10，分布差异阈值为 0.20。可通过 `--policy` 指向显式 JSON 文件覆写 `majority,auc,surface,lift,shift`。线性探针对每个划分稳定选取至多 3,000 例，最多 256 个词项和 32 个类别，报告明确标注截取。先验和分布统计用全量。警示用于揭示替代解释，无权宣判研究不成立。把 `shortcut` 放入面板，提供 `train` 和可选的 `policy,group_key`，开发与评测路径沿用冻结方案。

## 5 · 训练轨迹

在第一次前向之前创建监测器。每次完成反向传播、梯度累积和反缩放后，把真正的优化器更新包在上下文中。按实际更新计数。传入 `project` 时可以在预测写完后调用 `save()` 绑定当前方案、实现和预测文件。单独的 `report()` 只返回观测。

```python
from atlas_dl_lean.training import LightweightTrainTrace

trace = LightweightTrainTrace(model, optimizer=optimizer, total_steps=60,
                              expected_lr=lambda step: 0.01, project=project)
for batch in batches:
    optimizer.zero_grad(set_to_none=True)
    loss = objective(model, batch)
    loss.backward()
    with trace.step(loss):
        optimizer.step()
report = trace.report()
```

- 默认观测 1、2、3、10、50、中间和最后一步，去重且不超出总步数。用 `extra_steps` 增加高风险时点。可声明 `min_grad_norm`、`max_grad_norm`，以及标量、按组列表或逐步返回它们的 `expected_lr`。声明后在每次更新前核对标量学习率，保留采样点外首个偏离的步号、参数组、实测和预期值。预告学习率为零的参数组允许暂停，整个训练期仍须有实际更新。没有声明预期学习率时明确提示。可选 `ema_model`、`ema_decay`，EMA 更新与优化器放在同一个上下文内。
- 监测器按组保留局部参数及梯度范数、三段连续采样块的变化范数、非有限值、活跃和变化索引、缺失数、死梯度占比及指纹。每步的采样变化范数是观测值，不能当作全参数差分范数。CPU 冻结参数另做全存储指纹。大部分连续参数可直接读取原内存，非连续时分块处理。CPU 之外只承诺局部观测方案，本轮没有 GPU 实测。
- 未合并的稀疏梯度只统计已存条目。分片用 `shard_id` 赋予独立标识。对不重叠的本地分片可调用 `merge_shards(records, expected_shards=...)`。相同数据的 DDP 副本不能当作互斥分片相加。重复或缺失的分片会被拒绝。
- 两次观测之间发生并完全恢复的梯度、权重或 EMA 故障、未抽到的训练参数等范数变化和绕开包装器的更新可能漏检。工具无法证明训练过程完全无误。旧 `OptimizerTrace` 仍按传入的全部步骤逐一记录，使用同一小块采样器。
- `traincheck --input 轨迹文件` 复算，不执行模型代码。异常事件重放 `replay_witness` 只检查上游已分好的证据片段，不推断缺失返回值和分布式前置条件。语义参考 [TrainCheck 的通用不变量实现](https://github.com/OrderLab/TrainCheck/tree/270dff12741262ac95c0abfa527c2f9a22b214d9/traincheck/invariant)。

## 6 · 可信代码的变尺寸属性验证

```sh
atlas-dl-lean property-check --trusted-file equivalence.py --require-mask --output properties.json
```

**该命令会直接执行指定的本地文件。** 文件必须由操作者信任，不能从论文、日志或自动生成的凭据里指定。受限语法树重放继续执行原来的上限和白名单。

文件提供 `reference`、`candidate`、`disabled`、`native` 四个可调用对象。默认使用 `(2, length)`，通过 `property_options = dict(prefix=(2,), suffix=(16,))` 可改成 `(2, length, 16)`。长度固定覆盖 17、32、64、129、257。可声明 `mask` 关键字，True 表示有效，沿 suffix 广播。未声明遮罩的单输入函数只会显示该项未测。前向与反向都比，反向默认使用两个独立随机余向量，还会核对同名可训练参数的梯度。对直接传入的 PyTorch 模块，前向使用独立的注册缓冲区，避免更新调用者的 BatchNorm 运行统计。参数及普通函数所闭包引用的外部对象仍须由调用者保证不会被就地改写。关闭时与原生输出逐元素绝对误差不超过 1e-6。

## 7 · 自动记录评测和多重比较

SDK 已经记录评测。外部程序可选下面的命令，或使用公开 Python 接口 `track_eval`，同一尝试只包一层。

```sh
atlas-dl-lean track-eval --project . --panel panel.jsonl --config config.json \
  --metric scores.json#/accuracy -- python evaluate.py
atlas-dl-lean stats-check --input family.json
```

命令在项目目录执行操作者明确给出的本地程序。指标要求新文件，成功退出且指标有限才记为完成。开始记录先于程序启动，失败和中断均计入 K。只保留配置和命令的摘要、面板摘要、可得的 Git 提交、执行状态、指标及链式摘要。无提交的独立目录记录空值，不能据此宣称代码版本已证实。

`TRIAL_LEDGER.jsonl` 由本地文件锁串行追加，每次 fsync 后原子更新 `TRIAL_LEDGER.head.json`。单独删尾、半行、内容变更、记录重排和不匹配的完成会阻断校验。写入中断时保留现场核查，禁止通过清空账本消除告警。重写整个目录及全部独立锚点的高权限对手不在本工具的防护范围内。

方案的 `pairs` 命令在配对中绑定真实面板摘要和现有尝试数。独立使用时在 `family.json` 传入 `panel_sha256`、可选的 `k_claimed` 和完整 `comparisons`。申报数至少是当前列出的比较数。校正族大小取申报数与实际尝试数中的较大者。未披露的尝试按 p=1 占位，不虚构缺失得分。输出保留 `k_ledger`、`k_effective`、`undisclosed_trials`、Holm 和 BH。旧统计凭据在同面板新增尝试后失效，未补充披露的显著性主张不能通过正式核验。计入尝试数不能消除依赖数据反复改模型引起的全部选择偏差。

## 8 · 导出审计事实并绑定独立复核

从仓库根运行 `PYTHONPATH=src python -B examples/cold_audit.py`，可核对从评测到审计模板的全过程。示例目录是临时的，自动清理，使用开发数据，只做诊断。

已登记真实项目时，在项目目录执行下列命令。先确认封存记录、试错账本和论文证据已经就绪。放量前将下列命令的 `submission` 统一换为 `scale`，并使用同一个目标标识。

```sh
atlas-dl-lean cold-audit-pack --project . --scope submission
atlas-dl-lean bounty-brief --project . --scope submission --target-id paper \
  --input .atlas-autopilot/COLD_AUDIT_BUNDLE.json
atlas-dl-lean truth-check --project . --scope submission --preflight --out-bundle -
```

1. `cold-audit-pack` 从冻结的材料重新计算数据，写入 `.atlas-autopilot/COLD_AUDIT_BUNDLE.json`。同一版重复生成保持一致，更新时先把旧版存入同目录的 `cold-history/`。旧文件摘要异常时停止。
2. 可提供 `--prompt-file` 和 `--summary-file` 检查中英文诱导、压制反证和预设结论。命令拒绝发送带倾向的请求。即使文案通过检查，也不会复制进事实包。自动识别不能穷尽改写，真正隔离来自按字段白名单重新生成数据和固定提示。
3. `bounty-brief` 产生绑定范围和版本的固定指令。通过受信任的独立复审入口只给审查者固定指令和该文件。不要附加主会话、介绍、预期分数或先前讨论。该命令只生成材料，不会联系审阅人。
4. 复核方按 `review_template` 原始顺序给出 `schema`、`bundle_sha256`、`top_3_kill_reasons`，最后给出 `verdict`。不能让序列化器按键名排序。每项包含 `fact_pointer`、具体的 `reason`、可行的 `test`、`disposition`。指针可形如 `/L2/panels/0/measurement/n`，要根据实际文件选择。缺失值及整段对象不能作为排除质疑的证据。
5. 三个相互区别的疑点都被证据排除时填 `refuted` 并判 `PASS`。任一项成立时填 `supported` 并判 `FAIL`。无已成立项但仍有 `open` 时判 `UNVERIFIED`。仅检查文件格式可执行 `atlas-dl-lean cold-audit-pack --project . --scope submission --review reply.json`，其输出始终 `verified=false`。
6. 新版登记允许省略 `prior_art_clean`，其他证据项必须明确通过，已经给出的否决不能忽略。旧协议完整保留原有签字要求。审查回执登记后执行 `atlas-dl-lean truth-check --project . --scope submission --target-id paper --out-bundle -`。平台还须确认目标、范围、审查者和父会话身份、异构模型、空历史、当前证据版本、投票与审核先后。事实包内容变动、账本新增失败试验或重新计算与看板不符均须重新处理。独立程序不能证明审查者实际如何推理，也不能自行批准执行。

| 事实域 | 保留内容 |
|---|---|
| L0 | 来源索引、可验证公开编号或摘要、重合风险前三项与四轴判定、面板类别和开发轮次 |
| L1 | 已测步号、学习率覆盖、观测到的梯度和冻结异常。未测项目保留空值 |
| L2 | 实际样本与未答、指标、配对胜负和翻转、捷径分数、未见模板最差值。`SHORTCUT_ALERT` 在告警中置顶 |
| L3 | 该面板的全部已登记尝试、失败、未完成和未披露次数，适用时给出聚类区间与多重校正 |
| L4 | 逐格数字、方向与胜负、来源类型及可选执行约束。去掉作者对结果的解读 |

### 可选执行约束

在冻结面板内写入 `execution_contract`。例如 `{"file":"execution.json","scope":"associational","required":["control","proposal"]}`。结果文件应独立写出 `observed`、`origin`、`completion`、`claim`、`exit_code`、`converged`、`feasible`。声明 `claimed` 时必须有完整观测、成功退出、收敛和可行性，不能把相关性提升为因果解释。诚实的无结论结果可用 `completion="inconclusive"` 和 `claim="none"`。不会把这样的记录当作成功。

如已冻结 `external_material_allowed`，还要记录是否检索、是否使用与所报指标，即 `externally_retrieved`、`incorporated`、`reported`。不允许使用时，仅曾检索会提示核查，实际使用才阻断。执行记录不能覆盖冻结字段。使用 `audit-facts --input combined.json` 可独立检查已合并的完整记录。实际观测由上游采集，工具没有监视未接入进程的能力。
