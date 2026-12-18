"""构造DPO偏好数据:chosen=原答案, rejected=换错字母的劣化版"""
import json
import random
import re
import sys

sys.path.insert(0, "/home/xingxing/law-llm/scripts")
from score import extract_answer

SRC = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"
DST = "/home/xingxing/law-llm/data/processed/law_exam_dpo.json"
N = 500   # 500对×2轮,3060上约1.5小时

data = json.load(open(SRC, encoding="utf-8"))
random.seed(42)
random.shuffle(data)

out = []
skipped = 0
for d in data:
    if len(out) >= N:
        break
    gold = extract_answer(d["output"])
    if not gold or len(gold) != 1:      # 只要单选题
        skipped += 1
        continue
    wrong = random.choice([c for c in "ABCD" if c not in gold])
    rejected = re.sub(r"^[A-D]", wrong, d["output"].strip(), count=1)
    if rejected == d["output"]:
        skipped += 1
        continue
    out.append({
        "instruction": d["instruction"],
        "input": d["input"],
        "chosen": d["output"],
        "rejected": rejected,
    })

json.dump(out, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"DPO数据构造完成: {len(out)}对 (跳过{skipped}条多选/无字母)")
print("抽查第1对:")
print("  chosen  :", out[0]["chosen"][:50])
print("  rejected:", out[0]["rejected"][:50])