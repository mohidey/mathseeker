"""Build a paired comparison and compact Chinese experiment log from completed runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from exactmath import scalar
from math_cot import last_box
from run_experiment import dump, pairing, read_jsonl


def outcomes(path, group):
    rows = [row for row in read_jsonl(path) if row["group"] == group]
    trial = {row["id"]: row["correct"] for row in rows}
    if len(rows) != len(trial):
        raise ValueError(f"Duplicate question for {path} / {group}")
    if any(row["response"].get("request_error") for row in rows):
        raise ValueError(f"Model request failure in {path} / {group}")
    return trial, sum(bool(row["error"]) for row in rows)


def experiment(root):
    rows = read_jsonl(root / "holdout/retrieval.jsonl")
    metrics = json.loads((root / "holdout/metrics.json").read_text(encoding="utf-8"))
    exp = json.loads((root / "expanded_405k/holdout/exploratory_metrics.json").read_text(encoding="utf-8"))
    evidence_cases = [row for row in rows if row["audit_selected"]]
    expanded_hits = {group: {row["id"]: row["id"] in stats["question_ids"] for row in evidence_cases}
                     for group, stats in exp["scores"].items()}
    expanded_pair = pairing(evidence_cases, expanded_hits["old_raw"], expanded_hits["evidence_condition"])
    specifications = {
        "general_direct": ("holdout", "direct:none"),
        "general_calculator": ("holdout", "calc:none"),
        "general_calculator_rag": ("holdout", "calc:evidence_condition"),
        "general_cot": ("holdout_general_cot", "math:none"),
        "general_cot_rag": ("holdout_general_cot", "math:evidence_condition"),
        "math_closed": ("holdout_math", "math:none"),
        "math_baseline_rag": ("holdout_math", "math:old_raw"),
        "math_condition_rag": ("holdout_math", "math:evidence_condition"),
        "math_vetted_forced": ("holdout_math_vetted", "math:vetted_condition"),
        "math_vetted_selective": ("holdout_math_vetted", "math:vetted_selective"),
        "math_expanded_forced": ("expanded_405k/math", "math:evidence_condition"),
        "math_expanded_selective": ("expanded_405k/math", "math:vetted_selective"),
    }
    stored = {key: outcomes(root / folder / "answers.jsonl", name) for key, (folder, name) in specifications.items()}
    question_ids = {row["id"] for row in rows}
    if any(set(trials) != question_ids for trials, _ in stored.values()):
        raise ValueError("Incomplete held-out answer groups")
    comparisons = [
        ("general_direct", "general_calculator"), ("general_calculator", "general_calculator_rag"),
        ("general_cot", "math_closed"), ("math_closed", "math_condition_rag"),
        ("math_vetted_forced", "math_vetted_selective"), ("math_closed", "math_vetted_selective"),
        ("math_closed", "math_expanded_selective"), ("math_expanded_forced", "math_expanded_selective"),
    ]
    paired = {f"{a}__{b}": pairing(rows, stored[a][0], stored[b][0]) for a, b in comparisons}
    pair_ids = defaultdict(list)
    for row in rows:
        if row.get("pair_id"):
            pair_ids[row["pair_id"]].append(row["id"])
    math_table = {key: {"correct": sum(trials.values()), "n": len(trials), "unparsed": failures,
                        "condition_pair_both_correct": sum(all(trials[i] for i in ids) for ids in pair_ids.values()),
                        "condition_pairs": len(pair_ids)} for key, (trials, failures) in stored.items()}

    geo_rows = read_jsonl(root / "grounded/grounded_questions.jsonl")
    geo_retrieval = json.loads((root / "grounded/grounded_retrieval_metrics.json").read_text(encoding="utf-8"))
    geo_answers = {key: outcomes(root / "grounded/math/answers.jsonl", "math:" + key)
                   for key in ("none", "text_raw", "source_aware")}
    for key in ("card_inline", "card_only"):
        geo_answers[key] = outcomes(root / "grounded/cards_math/answers.jsonl", "math:" + key)
    if any(set(trials) != {row["id"] for row in geo_rows} for trials, _ in geo_answers.values()):
        raise ValueError("Incomplete source-dependent answer groups")
    geo_comparison = {key: pairing(geo_rows, geo_answers["none"][0], geo_answers[key][0])
                      for key in geo_answers if key != "none"}
    geo_comparison["card_only_vs_text_raw"] = pairing(geo_rows, geo_answers["text_raw"][0], geo_answers["card_only"][0])
    geo_table = {key: {"correct": sum(trials.values()), "n": len(trials), "unparsed": failures}
                 for key, (trials, failures) in geo_answers.items()}
    program_path = root / "grounded/program_math/answers.jsonl"
    program = {key: outcomes(program_path, "program:" + key) for key in ("none", "text_raw", "card_inline", "card_only")}
    if any(set(trials) != {row["id"] for row in geo_rows} for trials, _ in program.values()):
        raise ValueError("Incomplete exact-expression source-dependent groups")
    expression_usage = defaultdict(int)
    for record in read_jsonl(program_path):
        text = record["response"].get("content") or ""
        boxed = last_box(text)
        if boxed and scalar(boxed) is None and record["prediction"] is not None:
            expression_usage[record["group"]] += 1
    program_table = {key: {"correct": sum(trials.values()), "n": len(trials), "unparsed": failures,
                           "executed_boxed_expressions": expression_usage["program:" + key]}
                     for key, (trials, failures) in program.items()}
    program_comparison = {key: pairing(geo_rows, program["none"][0], program[key][0]) for key in program if key != "none"}
    program_comparison["card_only_vs_answer_prompt"] = pairing(geo_rows, geo_answers["card_only"][0], program["card_only"][0])
    return {"heldout_retrieval": metrics["retrieval"], "heldout_retrieval_paired": metrics["retrieval_paired_vs_old_raw"],
            "heldout_answers": math_table, "heldout_answer_paired": paired, "answer_matrix_original": metrics["answers"],
            "expanded_retrieval": exp, "expanded_retrieval_paired": expanded_pair,
            "source_dependent_retrieval": geo_retrieval, "source_dependent_answers": geo_table,
            "source_dependent_paired": geo_comparison, "source_dependent_program_answers": program_table,
            "source_dependent_program_paired": program_comparison}


def pct(n, denominator):
    return f"{n}/{denominator}（{n/denominator:.1%}）"


def format_delta(x):
    lo, hi = x["cluster_bootstrap_95pp"]
    return f"{x['change_percentage_points']:+.1f} 个百分点，{x['improved']} 题由错变对、{x['worsened']} 题由对变错，配对聚类 bootstrap 95% 区间 [{lo:+.1f}, {hi:+.1f}] 个百分点"


def report(data):
    r, a = data["heldout_retrieval"], data["heldout_answers"]
    strings = ["MathSeeker V2 实验记录", "",
       "推荐课题：从通用 FineWeb 挖掘数学证据，利用适用条件做重排和选择性检索。",
       "先用旧题的盲审开发样本挑选条件重排，随后锁定方法并在 48 道独立自编新题上评估。",
       "",
       "一、预先锁定的同源检索对照",
       "三套库来自同一份 22.5 万篇 FineWeb 数据，各 1,000 条，词与字符 TF-IDF 均在共享文本上拟合。",
       "从 12 个概念各固定抽 2 道，合计 24 道。150 个题目—可见片段对由 Gemini 按适用性盲审。",
    ]
    names = {"old_raw":"旧库＋原题相似度", "old_condition":"旧库＋条件重排", "evidence_raw":"证据优先库＋原题相似度",
             "evidence_condition":"证据优先库＋条件重排", "evidence_coverage":"证据优先库＋多步骤覆盖",
             "vetted_condition":"复核库＋条件重排", "vetted_selective":"复核库＋选择性传入"}
    for key, label in names.items():
        strings.append(f"{label}  {pct(r[key]['hits'], r[key]['n'])}")
    strings += ["", "主方案相对原题检索：" + format_delta(data["heldout_retrieval_paired"]["evidence_condition"]) + "。",
                "旧库也复现了条件重排的提升。换库和多步覆盖在这批题上没有额外增加命中。",
                "", "二、48 道新题的解题对照", "精确有理数判分，未把标准答案、解法或金标方法输入模型。"]
    answer_names = {
        "general_direct":"通用模型，结构化直接回答", "general_calculator":"通用模型，算式＋精确计算器",
        "general_calculator_rag":"通用模型，精确计算器＋条件检索", "general_cot":"通用模型，推导提示，不检索",
        "general_cot_rag":"通用模型，严格同提示的条件检索", "math_closed":"数学模型，不检索",
        "math_baseline_rag":"数学模型，原库原题检索", "math_condition_rag":"数学模型，证据库条件重排",
        "math_vetted_forced":"数学模型，复核库每题提供检索", "math_vetted_selective":"数学模型，复核库选择性提供检索",
        "math_expanded_forced":"数学模型，40.5 万篇扩样后每题提供检索", "math_expanded_selective":"数学模型，40.5 万篇扩样后选择性检索",
    }
    for key, label in answer_names.items():
        strings.append(f"{label}  {pct(a[key]['correct'], a[key]['n'])}，无法解析 {a[key]['unparsed']} 题")
    deltas = data["heldout_answer_paired"]
    strings += ["", "同一数学模型、同一复核库，选择性传入相对每题提供：" + format_delta(deltas["math_vetted_forced__math_vetted_selective"]) + "。",
                "同一数学模型，选择性传入相对无检索：" + format_delta(deltas["math_closed__math_vetted_selective"]) + "。",
                "口径：复核库的原文仍来自 FineWeb。选择性传入仅向模型提供经复核且方法标签与题面预测方法一致的片段，允许一题零段。",
                "", "三、扩样与依赖网页资料的探索性实验"]
    ex = data["expanded_retrieval"]["scores"]
    strings += [f"新增真实 FineWeb 10 万篇，扩样版本总共扫描 40.5 万篇。对原 24 道题复评，条件重排命中 {pct(ex['evidence_condition']['hits'], ex['evidence_condition']['n'])}。",
                "新增 NumPy 资料可明确区分总体和无偏样本方差，GradeCalculator 的示例给出了按总权重归一化的过程。",
                "扩样发生在主对照之后，沿用同一组题用于诊断。",
                "", "从 8 个已在 FineWeb 找到的来源构造 18 道资料依赖型算题。题面引用教程，具体参数或计算约定取自来源，重新计算的答案不出现在原文。"]
    dep = data["source_dependent_answers"]
    hits = data["source_dependent_retrieval"]["source_hit_at_3"]
    for key, label in {"none":"无检索", "text_raw":"文本检索", "source_aware":"文本＋来源 URL 词汇",
                       "card_inline":"原文排序并把已核对片段换成事实卡", "card_only":"只注入已核对的原文事实卡"}.items():
        item = dep[key]
        extra = f"，来源 Hit@3 {hits[key]}/{item['n']}" if key in hits else ""
        strings.append(f"资料依赖型算题 · {label}  {pct(item['correct'], item['n'])}{extra}")
    strings += ["", "资料依赖题上的文本检索变化：" + format_delta(data["source_dependent_paired"]["text_raw"]) + "。",
                "只给事实卡相对普通文本检索：" + format_delta(data["source_dependent_paired"]["card_only_vs_text_raw"]) + "。",
                "事实卡由 AI 助手从八篇原文逐篇提炼并核对原文锚点。这一步在看过原文组输出后探索，需在新来源上确认。",
                "来源命中与整道题的数学正确性分别记录。18 道探索题只包含 8 个来源簇，应在进一步独立的新来源上复测。", ""]
    for key, label in {"none": "无检索", "text_raw": "原文", "card_inline": "原文排序＋事实卡", "card_only": "只给事实卡"}.items():
        item = data["source_dependent_program_answers"][key]
        strings.append(f"同一精确算式提示 · {label}  {pct(item['correct'], item['n'])}，执行非单值算式 {item['executed_boxed_expressions']} 题")
    strings += ["", "精确算式提示中，事实卡组相对无检索：" + format_delta(data["source_dependent_program_paired"]["card_only"]) + "。",
                "这组比较固定同一个提示，只改变输入的网页证据。模型实际没有提交可执行的非单值算式，提升归于输入证据的变化。",
                "", "复核说明", "全部逐题记录、原始模型输出及标注理由见项目包。通用题的证据命中盲审来自 AI 协作者，范围是 24 题。",
                "所有入库文本保留来源 URL、FineWeb 文档 ID、抓取批次和原文字符偏移。"]
    return "\n".join(strings) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = experiment(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "MathSeeker_V2_实验结果.txt").write_text(report(result), encoding="utf-8")
    dump(args.out / "v2_metrics.json", result)
