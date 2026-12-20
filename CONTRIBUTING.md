# Contributing · 参与贡献

[Report a problem](https://github.com/HongnanLin/DL-Lean/issues/new?template=01-check.yml) · [Suggest a check](https://github.com/HongnanLin/DL-Lean/issues/new?template=02-idea.yml) · [Ask a question](https://github.com/HongnanLin/DL-Lean/issues/new?template=03-question.md)

We welcome English and Chinese. A two-row counterexample can be more useful than a long experiment log.

## Report a discrepancy

1. Show the command, version, Python version and operating system.
2. Replace your experiment with the smallest synthetic input that reproduces the problem. Give the expected and observed result. If a score is wrong, include the arithmetic or a public reference.
3. Scrub credentials, personal data, private paths, unpublished results and copyrighted datasets. Do not post sensitive details in issues or pull requests.

## License

Please read the [project license](LICENSE) before contributing. From v1.0.1 it uses MIT + NO CLAUDE, including the exclusions and redistribution conditions in Section 2.

## Test a change

Fork the repository, branch from `main`, and work in a fresh virtual environment.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
atlas-dl-lean demo
python examples/panel_check.py
python scripts/regression_cases.py --require-clean
```

PyTorch tests skip when the optional dependency is absent. Install a compatible CPU build of PyTorch to exercise them. The external [validation scripts](docs/validation.md) have additional dependencies. For the offline wheel test, first install `pip`, `setuptools>=77`, `wheel` and NumPy in the active environment, then run `python scripts/check_wheel.py`.

Include a regression case and a nearby valid case so a stricter check does not silently reject good results. Explain any change to input formats, units, denominators, access rules or scope. Update both READMEs when the quick start changes. Do not include raw runs or model files.

## 中文

从 v1.0.1 起适用 [MIT + NO CLAUDE](LICENSE)。贡献前请阅读第 2 条的使用和再分发条件。

欢迎用中文提出问题、贡献测试或建议新检查。最有帮助的反馈通常是一个两三行就能复现的反例。

- 提供命令、版本、操作系统、最小合成输入、预期结果和实际结果。指标不一致时，附上手算过程或公开参考。
- 请勿在 Issue 或 PR 上传凭据、私人路径、受限数据、个人信息或未发表结果。
- 从 `main` 新建分支，在独立环境执行上面的命令。未安装 PyTorch 时会跳过相关用例。完整复验可使用兼容的 CPU 版，参考[验证记录](docs/validation.zh-CN.md)。
- 请同时提交应当拦截和应当放行的样例。若改变指标单位、分母、字段、访问规则或核验范围，请说明兼容性。快速开始发生变化时请同步更新两份 README。
