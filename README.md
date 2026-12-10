# MathSeeker

**Retrieval-Augmented Mathematical Problem Solving via FineWeb Mining & Condition-Aware Reranking**

MathSeeker 从 FineWeb 通用网页中挖掘可追溯的数学证据，在共享的高维 TF-IDF 空间检索候选片段，再依据题目的方法和适用条件重新排序。项目在留出题上分别测量证据命中率和精确答案正确率，并比较无检索、每题传入检索结果和选择性传入三种策略。

[下载英文 A1 海报 PDF](poster/MathSeeker_English_Poster_A1.pdf)

![MathSeeker Poster](poster/MathSeeker_English_Poster_A1.png)

## 系统架构

1. **网页证据挖掘**：从 FineWeb 原文截取含数学规则或步骤的连续片段，去重并保留来源 URL、文档 ID、抓取批次和字符偏移。主对照使用同一批 22.5 万篇网页构建三套各含 1,000 条片段的证据库。
2. **检索与条件重排**：在共享空间计算词级与字符级 TF-IDF 相似度，再结合题面的条件线索和候选片段中的方法词重排。例如，不放回抽样的线索可帮助匹配适用的概率公式。
3. **选择性传入与评分**：只向模型传入经复核且方法匹配的片段，允许零片段。使用本地 Qwen 模型生成答案，以精确数值匹配评分，无法解析的答案计为错误。另设算式执行和来源事实卡对照。

## 实验结果

主留出集包含 48 道独立编写的新题，覆盖 12 个概念和 10 对条件对照题。检索评估按概念固定抽取其中 24 道题，150 个题目与片段配对由 Gemini 在隐藏检索方法和排名的情况下评审。Hit@3 要求前三条中至少一条能在正确的适用条件下支持关键步骤。

| 对照 | 基准 | 干预 |
| --- | ---: | ---: |
| 证据优先库 Hit@3 | 原题相似度 2/24（8.3%） | 条件重排 5/24（20.8%） |
| 数学模型精确答案正确率 | 同一复核库，每题传入 33/48（68.8%） | 选择性传入 41/48（85.4%） |
| 资料依赖题正确率（探索性，固定精确算式提示） | 无检索 2/18（11.1%） | 原文 5/18（27.8%），仅事实卡 8/18（44.4%） |

- 条件重排使证据优先库的 Hit@3 提升 12.5 个百分点（配对聚类 bootstrap 95% 区间为 0.0 至 26.9 个百分点）。
- 同一数学模型和复核库下，选择性传入比每题传入提升 16.7 个百分点（95% 区间为 0.0 至 34.7），12 题由错变对、4 题由对变错。无检索基线为 42/48（87.5%）。
- 扩样至 40.5 万篇后，在同一批 24 道检索评估题上，证据优先库重排命中 7/24（29.2%）。资料依赖型题目来自 8 个来源，事实卡结果属于探索性评估。

完整分组、配对统计和评估口径见 [结构化指标](v2_metrics.json) 与 [实验记录](MathSeeker_V2_实验结果.txt)。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/` | FineWeb 抽样、证据挖掘和复核、检索重排、模型推理、精确评分和汇总脚本 |
| `data/` | 题集、证据语料和数据来源清单 |
| `experiments/` | 冻结的评估协议、逐题检索结果、评审标签和模型输出 |
| `poster/` | 英文 A1 海报的 PDF 和 PNG |

## 复现

从仓库根目录运行。实验使用 Python 3.13。安装依赖后，可离线重建检索结果、对保存的模型输出评分并生成汇总。

```powershell
python -m pip install -r requirements.txt
python src/run_experiment.py prepare --benchmark data/benchmark_holdout.jsonl --old data/old_mathseeker.jsonl --evidence data/evidence_same_input.jsonl --vetted data/vetted_same_input.jsonl --out reproduced --audit-per-concept 2
python src/run_experiment.py score --prepared reproduced/retrieval.jsonl --answers experiments/holdout/answers.jsonl --labels experiments/holdout/judgments_a.jsonl experiments/holdout/judgments_b.jsonl experiments/holdout/judgments_c.jsonl --out reproduced/metrics.json
python src/summarize_v2.py --root experiments --out reproduced
```

重建资料依赖型题目的检索结果和事实卡输入。

```powershell
python src/grounded_cases.py --corpus data/vetted_expanded_405k.jsonl --out grounded_reproduced
python src/evidence_cards.py --corpus data/vetted_expanded_405k.jsonl --run-dir grounded_reproduced
```

重新生成数学模型答案时，启动 [llama.cpp b12774](https://github.com/ggml-org/llama.cpp/releases/tag/b12774) 服务，加载 [Qwen2.5-Math-1.5B-Instruct 的 Q4_K_M 权重](https://huggingface.co/lmstudio-community/Qwen2.5-Math-1.5B-Instruct-GGUF)。在另一个终端运行推理脚本。原实验的生成配置保存在 `experiments/` 各实验的 `generation.json` 中。

```powershell
llama-server -m Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf --host 127.0.0.1 --port 18376 -c 16384 -np 4 -t 6 -s 42 --alias qwen2.5-math-1.5b-instruct-q4_k_m --no-webui
python src/math_cot.py --prepared reproduced/retrieval.jsonl --out reproduced/math --groups none old_raw evidence_condition vetted_condition vetted_selective
python src/math_cot.py --prepared grounded_reproduced/with_cards.jsonl --out reproduced/grounded_program --groups none text_raw card_inline card_only --calculator-output
```

网页原文来自 [FineWeb 固定版本](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc/sample/10BT)。完整挖掘需依照 `data/manifests/` 记录的采样范围，依次运行 `src/fetch_fineweb.py`、`src/mine_evidence.py` 和 `src/vet_evidence.py`。
