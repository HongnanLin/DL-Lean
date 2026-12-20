"""Concise Atlas explanations for strict verification. Never change the decision."""

from __future__ import annotations

import re

_REMEDIES = {
    "protocol": "补齐评测协议。旧项目用 benchmark --upgrade-template 保留原对照，再核实每个面板的评测方式。",
    "eval_lock": "检查评测锁中的开发集、评测集、评测器及实现文件。文件有变动时须按新版本复核。",
    "reference_panel": "核对公开评测集的题目、标注和样本数。等量替换或重复样本也会改变结果。",
    "sealed_test": "核对封存面板和唯一一次正式评测的访问记录。历史访问无法确认时须保留限制。",
    "unit": "核对独立样本编号。同一原视频的多个片段必须归到同一组。",
    "eval_mutate": "静态检查须覆盖本次评测器与实现文件。",
    "split_audit": "按开发集、评测集的顺序重查划分，核对原视频或其他同源数据是否跨集。",
    "parser_check": "检查解析器及其配置。用每条原始回答重算标签，排查缺失或不一致的记录。",
    "eq_check": "用冻结的公式与实现核对奇偶尺寸下的前向和梯度。",
    "grad_check": "用相同实现和输入形状检查梯度，核对掩码位置。",
    "traincheck": "按冻结采样计划记录优化步骤，核对参数组、学习率、梯度、更新和冻结权重。",
    "metamorphic": "复查原始、关闭方法和改变批大小后的逐样本预测。涉及机制主张时还要核对安慰剂对照。",
    "score": "按冻结的评测集和原始预测重新计算主指标。",
    "results": "检查结果板中的样本数、分数、面板编号和预测文件是否与重算证书一致。",
    "control_fidelity": "核对本地对照的实现卡、评测锁和跨架构归一化位置。",
    "ceiling_probe": "用锁定的开发样本复算原生预测与上限预测，按冻结协议核对空间与解析错误。",
    "template_shift": "用至少两种未见官方模板重跑，并核对各模板逐样本预测和门控触发率。",
    "stats_check": "用 pairs 对齐所有本地对照的样本和分组，再统一复算区间和多重比较。",
}


def blockers(report):
    result = []
    for message in report["hard_failures"]:
        name, _, text = message.partition(": ")
        if name == "obligations":
            rows = report["checks"][name].get("obligations", ())
            found = False
            for row in rows:
                key = row["check"]
                if row["status"] == "fail" and key in _REMEDIES:
                    panel = row["panel"]
                    title = f"面板 {panel}" if panel != "*" else "全项目"
                    result.append(f"{title} · {key} · {_REMEDIES[key]}")
                    found = True
            if found:
                continue
        if name == "harness_lock":
            count = re.search(r"official test requires (\d+) items, observed (\d+)", text)
            gap = re.search(r"recomputed gap ([\d.]+)pp", text)
            if count:
                result.append(
                    f"GSM8K 官方测试集有 {count[1]} 题，当前记录为 {count[2]} 题，不能作为全量校准。"
                )
                continue
            if gap:
                result.append(f"底座校准相差 {gap[1]} 个百分点。请核对官方划分、评分单位、提示和解码条件。")
                continue
            if "CALIBRATION_SOURCE" in text:
                result.append("缺少底座原报值凭据。用 calibration-source 关联原文和独立复算的底座预测。")
                continue
        if name == "cold_audit":
            result.append("独立复核材料缺失、过期或存在未解决问题。核实原始证据后用 cold-audit-pack 按当前范围重新生成并复审。")
        result.append(message)
    return list(dict.fromkeys(result))


def warnings(report):
    result = []
    if report.get("writing_ready"):
        result.append("本次只核对写作准入。交稿时须另验本版论文主张、表格与独立审查。")
    elif report.get("schema") == "atlas.writing-readiness@1":
        result.append("进度条只统计已勾选的清单项。原始证据核验通过后才能进入写作。")
    for message in report.get("warnings", []):
        if message.startswith("sealed_test:"):
            result.append("封存记录只能核对已登记的访问，无法观测直接读取文件的行为。")
            if report.get("checks",{}).get("sealed_test",{}).get("legacy_profile"):
                result.append("旧协议未核验新版面板分类和试错记录。请用升级模板核实缺项。")
        elif message.startswith("benchmark_provenance:") and "retrospective" in message:
            result.append("对照方案在结果产生后登记或修订，须披露时间和选择依据。")
        else:
            result.append(message)
    return result


def phase_hint(phase):
    """Suggest the next evidence to collect. No automatic runs or resource decisions."""
    if phase in ("p1_select", "p2_baseline", "p2_probe"):
        return (
            "锁定单篇原表、权重 ID 与同一协议。底座偏差上限 1.5 个百分点。新方法先用 arena-spec 和 "
            "ceiling_probe 核对 15 分钟探针。报告可提升空间，数值门槛按冻结策略执行。"
            "新版面板标明 arena_class，开发结果保留 [DEV_ONLY]。查新可选，创新性由研究者判断。"
        )
    if phase in ("p2_iterate", "p2_ablation", "p2_holdout", "p2_benchmark"):
        return (
            "开发集或单一模板最多两轮。初胜后下一轮即核对官方数据和外部模板。提示型任务用 "
            "template_shift 复算至少两种未见模板。跨架构复查 F6。"
            "record_eval 或 track-eval 二选一登记每次评测，保留失败与中断。"
        )
    if phase in ("p2_review", "p3_outline", "p3_draft"):
        return (
            "按 atlas-dl-lean obligations --project . 逐面板核证。未执行记 N/A。声称无退化时"
            "同时报告正确性翻转数和逐字一致率。新版正式复核先用 cold-audit-pack 按范围生成事实包，"
            "再用 bounty-brief 生成原样派发的指令。独立复审用三项质疑及 JSON 裁决，预检不授权。"
        )
    if phase in ("p3_package", "p3_review_revise"):
        return "确认审稿意见不免除当前稿件和原始数据复核。新版投稿用 cold-audit-pack --scope submission。修改后再次核验主张及独立审查版本。"
    return ""
