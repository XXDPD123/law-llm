"""给模型答卷打分：提取字母 → 与金标准比对 → 出准确率"""
import json
import sys
from score import extract_answer     # 复用验收过的提取器(100%成功率那个)

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "/home/xingxing/law-llm/eval/results/base_zeroshot.jsonl"

total = correct = extract_fail = bad_lines = 0
wrong_samples = []

with open(RESULTS, encoding="utf-8", errors="replace") as f:   # 坏字节不炸,替换掉
    for raw in f:
        line = raw.strip()
        if not line:                      # 空行:直接跳过
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:      # 坏行:记账后跳过,不污染统计
            bad_lines += 1
            continue
        gold = extract_answer(d["gold"])
        pred = extract_answer(d["pred"])
        total += 1
        if pred is None:                       # 模型没给出可识别的选项字母
            extract_fail += 1
            continue
        if gold == pred:                       # 多选要求完全一致("ABD"≠"A")
            correct += 1
        elif len(wrong_samples) < 3:
            wrong_samples.append((gold, pred, d["pred"][:80]))

print(f"总题数: {total}")
print(f"格式不合规(提取不出字母): {extract_fail} ({extract_fail/total*100:.1f}%)")
name = RESULTS.split("/")[-1].replace(".jsonl", "")
print(f"★★★ {name} 选项准确率: {correct/total*100:.2f}% ({correct}/{total})")
print("\n=== 抽查3个答错的(错误分析初体验) ===")
for gold, pred, text in wrong_samples:
    print(f"标准:{gold} | 模型:{pred} | 回答开头:{text.replace(chr(10),' ')}")