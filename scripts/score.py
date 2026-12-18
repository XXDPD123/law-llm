"""评测脚本：答案提取器 + 用金标准自测"""
import json
import re

EVAL_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_eval.json"

def extract_answer(text: str):#`text:str` 是**类型注解**，意思是传入的 text 应该是字符串
    """从回答文本中提取选项字母。单选返回'B'，多选返回'AC'，失败返回None"""
    text = text.strip().replace("**", "").replace("*", "")   # 归一化:剥掉markdown加粗(**D**会骗过正则)
    # 规则1：显式结论标记，如"答案：B"、"应选AC"、"正确选项是D"
    m = re.search(r"(?:答案|应选|正确选项[是为]?|本题选)[是:：]?\s*([A-D][A-D、\s]*)", text)
    if m:
        return "".join(sorted(set(re.findall(r"[A-D]", m.group(1)))))
    # 规则3：多选列出多个选项全文的情况——在"解析"之前收集所有 "A." 式标记
    head = text.split("解析")[0]
    letters = re.findall(r"([A-D])[\.、．]", head)
    if letters:
        return "".join(sorted(set(letters)))
    # 规则2：开头就是裸字母串，如"AC" / "B. xxx" / "A、C"(最后兜底)
    m = re.match(r"\s*([A-D][A-D、\s]*?)(?=[\.、．:：\n]|$)", text)
    if m:
        letters = re.findall(r"[A-D]", m.group(1))
        if letters:
            return "".join(sorted(set(letters)))
    return None

# ========== 自测：用400条金标准答案测试提取器 ==========
data = json.load(open(EVAL_PATH, encoding="utf-8"))
results = [extract_answer(d["output"]) for d in data]
ok = [r for r in results if r]

print(f"提取成功率: {len(ok)}/{len(data)} ({len(ok)/len(data)*100:.1f}%)")
from collections import Counter
print("提取出的答案分布(前5):", Counter(ok).most_common(5))
print("\n=== 抽查3条(人工核对提取对不对) ===")
for d, r in list(zip(data, results))[:3]:
    print("提取结果:", r, "| 原文开头:", d["output"][:60].replace("\n", " "))
