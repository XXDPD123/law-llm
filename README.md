# Law-LLM：法律司法考试助手（LoRA 微调 × 评测 × 消融 × DPO × RAG）

> 基于 Qwen3-1.7B + LLaMA-Factory 的完整微调实验项目：数据清洗 → LoRA SFT → 双口径评测 → 数据质量实验 → 超参消融 → DPO → RAG → 手写复刻 → vLLM 部署。
> 选项准确率 **10.00% → 38.00%**（3.8 倍），格式不合规率 **26.0% → 0.0%**。

## 📊 结果一览

| 配置 | 选项准确率(严口径) | 格式不合规率 |
|---|---|---|
| Qwen3-1.7B 零样本 | 10.00% (40/400) | 26.0% |
| 零样本 + 3-shot | 27.64% (110/398) | 9.8% |
| LoRA v1（原始数据 7640 条） | 34.00% (136/400) | 0.0% |
| LoRA v2（清洗后 3535 条） | 36.00% (144/400) | 0.0% |
| **v2 + rank32（消融最佳）** | **38.00% (152/400)** | **0.0%** |
| rank32 + DPO（500 偏好对） | 36.75% (147/400) | 0.0% |
| rank32 + RAG（top-3 检索） | 38.00% (152/400) | 0.0% |

评测集 400 题与训练集严格隔离（shuffle 后切分、精确去重保证无泄漏）。完整数据见 [docs/results.md](docs/results.md)。

## 🔍 三个核心发现

1. **格式病是"是否微调"的函数**：不合规率 26%→0%，且 6 组消融实验全部 0%——格式能力与超参无关，微调行为本身根治
2. **数据清洗的杠杆**：LLM 裁判全量审计发现 53.7% 训练样本含实质性错误（伪造法条引用、自相矛盾）；过滤后准确率 +2pp 且数据量减半——**每千条样本的正确题数 17.8→40.7（2.3 倍数据效率）**
3. **rank 曲线反直觉单调上升**：4→8→16→32 对应 33.25%→35.50%→36.75%→38.00%，未见饱和——知识密集任务对 LoRA 容量的需求高于社区惯例（rank 8~16）
4. **DPO 的负结果：判别 ≠ 生成**：偏好训练把"二选一挑对"练到 100%（rewards/accuracies 0.5→1.0），但开放生成成绩持平微降（38%→36.75%）——DPO 的能力兑现在比较场景不在从零写作；硬知识维度 SFT 更直接，DPO 的战场在风格/安全/拒答

## 🗂️ 项目结构

```
law-llm/
├── data/processed/        # 清洗后的训练/评测数据(v1/v2)
├── configs/               # LLaMA-Factory 训练配置(含6份消融配置)
├── scripts/               # 全部实验脚本(见下)
│   ├── clean.py           #   数据清洗管线
│   ├── audit_all.py       #   LLM全量质量审计(并发)
│   ├── build_v2.py        #   v2过滤式清洗
│   ├── gen_eval.py        #   评测集生成(挂适配器逐题作答)
│   ├── score.py           #   答案提取器(正则,含自测)
│   ├── score_answers.py   #   严口径评分
│   ├── judge.py           #   LLM-as-judge宽口径评分
│   ├── crosstab.py        #   双口径交叉对账
│   ├── train_handwritten.py # 手写复刻SFT(transformers+peft+Trainer)
│   ├── kv_generate.py     #   手写KV-Cache生成循环(不调model.generate)
│   ├── build_dpo.py       #   DPO偏好数据构造(好答案vs换错字母)
│   ├── embed_kb.py        #   RAG:3535真题向量化(bge)
│   ├── gen_rag.py         #   RAG:检索top-3真题+开卷作答
│   ├── build_chroma.py    #   Chroma向量库构建(与numpy自建对账)
│   ├── search_chroma.py   #   Chroma检索验证
│   ├── rag_server.py      #  FastAPI /ask:检索+拼prompt→vLLM生成
│   └── rag_app.py         #   Gradio聊天界面(7860)
├── eval/results/          # 全部实验产出(jsonl)
├── saves/                 # 适配器与loss曲线
├── docs/results.md        # 实验日志(全表格与结论)
└── run_ablation.sh        # 云端消融流水线
```

## 🧪 方法

**数据管线**：DISC-Law 法律选择题 → 题型过滤 → 精确去重 → 长度过滤（输入 50~900 / 输出 2~600 字）→ 首行拆分转 alpaca 格式 → shuffle(seed 42) → 400 题评测集 + 训练集。质量审计用 DeepSeek 并发判分（0/1/2 三档），v2 = 剔除 0 分样本。

**微调**：LLaMA-Factory，Qwen3-1.7B，LoRA（target=all，alpha=2×rank），qwen3 模板，cutoff 1024，bf16，等效 batch 16（1×16 本地 / 4×4 云端），cosine 调度 + warmup 50，3 epochs，lr 1e-4（基准）。

**评测体系**：
- 严口径（主指标）：正则提取器提取选项字母与金标准完全比对（多选须全对）——v2 提取器含 markdown 加粗归一化、结论性话术识别、多选完整提取，金标准自测 400/400
- 宽口径（辅助）：DeepSeek 当裁判（temperature=0），判结论一致性 + 解析质量分（0/1/2）
- 交叉对账：四格表定位两口径分歧并人工归因；**分母对齐原则**——任何两个率比较前先核对分母（踩过 50 题抽样 vs 400 题全量的"口径反转"坑）
- 工程细节：jsonl 防御性读取（坏行记账跳过）、逐题 flush 断点可续

**消融**：OFAT 单变量设计，6 组（rank 4/8/16/32 × lr 5e-5/1e-4/2e-4），对照组在云端重训以排除环境偏差（复现噪声带 ±0.5pp），AutoDL vGPU-48GB 流水线一键执行。

**DPO**：从合并冠军起步（lr 5e-6 = SFT 的 1/20，pref_beta 0.1），偏好数据 = 500 道单选题构造 chosen(原答案)/rejected(换错字母)。手推 loss 并对照 TRL `DPOTrainer` 源码（`-F.logsigmoid(β·logits)` 一字不差）。

**手写复刻**：`train_handwritten.py` 用 transformers+peft+Trainer 手写 SFT 管线（LoRA 参数 8,716,288 与 LLaMA-Factory 一字不差对齐；-100 标签 mask 只学答案不学题目）；`kv_generate.py` 手写逐 token 生成循环，实测 KV-Cache 加速。

**RAG**：bge-small-zh-v1.5 把 3535 道真题向量化（CLS pooling + L2 归一化），检索 = 一次矩阵乘法（`vecs @ qv`，3535 相似度同时算），top-3 真题连标准答案拼入 prompt 开卷作答。

**部署**：冠军模型经 LLaMA-Factory 合并导出，vLLM 起 OpenAI 兼容服务。6GB 显存配平：`--gpu-memory-utilization 0.80`（启动检查要求预算 ≤ 实际空闲 4.95GiB）+ `--kv-cache-memory 0.67GiB` 钉值（可扩展 KV-Cache 规划器在 6GB 卡不钉值分到 0 块）+ `--max-num-seqs 32`（砍 CUDA 图内存）。冒烟实测单流 ~74 tok/s。三层架构：Gradio 7860 → FastAPI 8000（检索+拼 prompt）→ vLLM 8001（生成引擎），安装绕开 pip 下载栈故障（自建解析器 + 离线装配 199 依赖）。

## 🔁 复现

```bash
# 环境: RTX 3060 6GB 即可复现 v1/v2; 消融建议 48GB 云卡
conda activate lf
python scripts/clean.py                          # v1 数据
python scripts/audit_all.py && python scripts/build_v2.py   # v2 数据
llamafactory-cli train configs/law_sft_v2.yaml   # 微调
python scripts/gen_eval.py saves/law_sft_v2 eval/results/finetuned_v2.jsonl
python scripts/score_answers.py eval/results/finetuned_v2.jsonl

# vLLM 服务层(另开终端; 6GB 显存配平参数)
/home/xingxing/miniconda3/envs/vllm/bin/vllm serve saves/qwen3-1.7B-law-rank32 \
  --served-model-name qwen3-1.7B-law-rank32 \
  --gpu-memory-utilization 0.80 --kv-cache-memory 724253696 \
  --max-model-len 4096 --max-num-seqs 32 --port 8001
# RAG 前端(再开两个终端)
uvicorn scripts.rag_server:app --port 8000
python scripts/rag_app.py   # 浏览器 http://127.0.0.1:7860
```

## ⚠️ 已知局限（主动坦白）

1. 提取器对"先抄题再作答"的回答可能误抓选项字母（few-shot 基线或被低估）
2. LLM 裁判看得见金标准，存在顺着金标准合理化的宽判倾向
3. 宽口径与交叉对账基于 50 题抽样；消融幅度（±2pp 级）贴近 n=400 的统计噪声带（1σ≈2.4pp），趋势可信、幅度存疑
4. 评测集金标准依赖原数据集答案，未经人工全面复核

## 🗺️ Roadmap

- [x] 数据管线 v1（清洗）→ v2（LLM 审计过滤）
- [x] LoRA 微调 + 双口径评测 + 交叉对账
- [x] 超参消融（rank × lr，6 组）
- [x] LoRA 合并导出（llamafactory-cli export，3.3G 部署形态）
- [x] DPO（偏好对构造 + 训练 + 评测对账 + TRL 源码对照 + loss 手推）
- [x] 手写复刻：SFT 管线（871 万参数对齐）+ KV-Cache 生成循环
- [x] RAG：向量知识库 + top-3 检索 + 开卷作答（对账进行中）
- [x] vLLM 部署：OpenAI 兼容接口 + 6GB 显存调参 + 三层服务架构（Gradio → FastAPI → vLLM）

## 🙏 数据与工具

- 数据：DISC-Law 数据集（法律司法考试选择题）
- 框架：[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
- 基座模型：Qwen/Qwen3-1.7B；裁判模型：DeepSeek-chat
- 硬件：RTX 3060 Laptop 6GB（本地 v1/v2）+ AutoDL vGPU-48GB（消融）

*时间线：2026-11-28 ~ 12-18*
