"""清洗脚本 v1：从 DISC-Law-SFT 筛出司法考试题 → 去重 → 过滤 → 转alpaca → 切分"""
import json
import random
from collections import Counter

RAW = "/home/xingxing/law-llm/data/raw/DISC-Law-SFT-Pair.jsonl"
TRAIN_OUT = "/home/xingxing/law-llm/data/processed/law_exam_v1_train.json"
EVAL_OUT = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"
random.seed(42)                      # 固定种子：抽样结果可复现

stats = Counter()                    # 每条数据的"死因"都要记账
records, seen = [], set()

with open(RAW, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if not d["id"].startswith("exam-"):
            stats["跳过_非考试类"] += 1
            continue
        if d["input"] in seen:                     # 精确去重
            stats["剔除_重复"] += 1
            continue
        seen.add(d["input"])

        inp, out = d["input"].strip(), d["output"].strip()
        if not (50 <= len(inp) <= 900):            # 太短可能是残缺,太长装不进cutoff
            stats["剔除_input长度"] += 1
            continue
        if not (2 <= len(out) <= 600):
            stats["剔除_output长度"] += 1
            continue

        # alpaca转换:第一行是指令,剩下的是材料
        parts = inp.split("\n", 1)
        instruction = parts[0].strip()
        material = parts[1].strip() if len(parts) > 1 else ""
        records.append({"instruction": instruction, "input": material, "output": out})

random.shuffle(records)                          # 打乱后再切,避免原文件有排序规律
eval_set = records[:400]                         # 评测集先舀出来,永不参与训练
train_set = records[400:8040]

json.dump(train_set, open(TRAIN_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(eval_set, open(EVAL_OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("=== 清洗报告(这些数字直接进你的README) ===")
for reason, cnt in stats.most_common():
    print(f"{reason:15s} {cnt:7d}")
print(f"{'存活进入抽样池':13s} {len(records):7d}")
print(f"训练集: {len(train_set)} 条 → {TRAIN_OUT}")
print(f"评测集: {len(eval_set)} 条 → {EVAL_OUT}")