"""交叉对账：裁判判决 vs 字母提取的四格表
用法: python scripts/crosstab.py <答卷文件> [裁判文件]"""
import json
import sys
sys.path.insert(0, "/home/xingxing/law-llm/scripts")
from score import extract_answer

def read_jsonl(path, n=None):
    """防御性读取：跳过空行和坏行"""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if n and len(rows) >= n:
                break
    return rows

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "/home/xingxing/law-llm/eval/results/base_fewshot.jsonl"
JUDGED = sys.argv[2] if len(sys.argv) > 2 else RESULTS.replace(".jsonl", "_judged.jsonl")

rows = read_jsonl(RESULTS, 50)
judged = read_jsonl(JUDGED)

a = b = c = d = 0
b_samples, c_samples = [], []
for row, j in zip(rows, judged):
    gold = extract_answer(row["gold"])
    pred = extract_answer(row["pred"])
    letter_ok = (pred is not None and gold == pred)
    judge_ok = j.get("correct")
    if judge_ok and letter_ok:
        a += 1
    elif judge_ok and not letter_ok:
        b += 1
        if len(b_samples) < 3:
            b_samples.append((gold, pred, j.get("reason", "")[:70]))
    elif letter_ok and not judge_ok:
        c += 1
        if len(c_samples) < 3:
            c_samples.append((gold, pred, j.get("reason", "")[:70]))
    else:
        d += 1

print("两边都判对:", a)
print("★裁判说对但字母错:", b)
print("☆字母对但裁判说错(本轮重点嫌疑):", c)
print("两边都判错:", d)
print("\n--- ☆格样本(字母明明对了,裁判为何说错) ---")
for g, p, r in c_samples:
    print(f"金标准{g} | 模型选{p} | 裁判理由: {r}")
print("\n--- ★格样本 ---")
for g, p, r in b_samples:
    print(f"金标准{g} | 模型选{p} | 裁判理由: {r}")