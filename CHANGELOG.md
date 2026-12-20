# Release notes · 版本记录

## 0.2.2 · 2026-12-20

- Python 3.10 now accepts the same UTC timestamps as newer versions in field evaluations. Whole seconds and one to six fractional digits are supported. The clock still requires an explicit `Z`.
- Added regression cases for fractional precision, leap days and invalid timestamps. Probe evidence files use the existing streaming fallback on Python 3.10, with the same SHA-256 result.
- Added a bilingual usage question template and shortened the mobile introduction.

中文说明

- 修复 Python 3.10 时间线核验，支持整秒及一到六位小数的 UTC 时间，仍严格要求以 `Z` 结尾。
- 增加小数精度、闰日与非法时间戳回归测试，Python 3.10 对探针证据使用分块读取，文件摘要与新版保持一致。
- 增加双语使用提问模板，缩短移动端首页标语。

## 0.2.1 · 2026-12-20

First public release. 首次公开发布。

- **Replay a score.** Run `atlas-dl-lean demo` or export an editable four-item comparison with `--write-to`. Includes synthetic video retrieval and clustered statistics examples.
- **Check before a run.** An unopened, registered evaluation set can be checked without final predictions. Used panels still require full replay. The default scope is submission.
- **Measure batch effects.** Batch drift now uses the weighted aggregate difference in percentage points. Separate per-item counts expose cancellations. Method-off checks retain the largest individual difference.
- **Review evidence.** The standalone distribution expects explicit independent review attestations. It never infers a reviewer’s identity from local chat transcripts.

中文说明

- 新增可离线运行的四题示例、视频定位与聚类统计示例。
- 放量前允许核验已登记、尚未开启的评测集。已使用的面板仍须完整复算，默认按投稿范围核验。
- 批大小漂移按加权总分差计算，另列逐项升降，关闭方法时仍检查逐项最大差。
- 独立包依赖明确的复审记录，不通过本机聊天记录推断复审人身份。

For older projects, rerun `controls` and recheck `metamorphic` if individual batch scores changed. Never reset the held-out access history. See the [guide](docs/guide.md) / [旧项目迁移说明](docs/guide.zh-CN.md).
