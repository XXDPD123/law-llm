"""全量数据体检：并发版(8工位),结果带idx身份证"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from utils import load_key

TRAIN_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_train.json"
OUT = "/home/xingxing/law-llm/eval/results/train_audit_all.jsonl"

data = json.load(open(TRAIN_PATH, encoding="utf-8"))
samples = list(enumerate(data))          # [(0, 样本), (1, 样本), ...] 带上编号

key = load_key()
if not key:
    raise SystemExit("找不到key")
client = OpenAI(api_key=key, base_url="https://api.deepseek.com")


def audit_one(item):
    idx, d = item
    question = d["instruction"] + "\n" + d["input"]
    prompt = f"""你是法律教材质检员。检查这条司法考试题标准答案的质量：解析引用的法条是否真实正确、论证是否支持所选选项、有无编造或自相矛盾。
评分：0=解析有实质性错误；1=方向对但有瑕疵；2=正确完整

题目：
{question}

标准答案：
{d["output"]}

只输出一行JSON：{{"quality": 0或1或2, "issue": "有问题一句话点明,没问题写无"}}"""
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        text = resp.choices[0].message.content.strip()
        for fence in ("```json", "```"):
            if text.startswith(fence):
                text = text[len(fence):]
        if text.endswith("```"):
            text = text[:-3]
        r = json.loads(text.strip())
    except Exception as e:
        r = {"quality": None, "issue": f"失败:{e}"}
    r["idx"] = idx                      # ★身份证:并发乱序也不怕,靠它对回样本
    return r


done = 0
with open(OUT, "w", encoding="utf-8") as f:
    with ThreadPoolExecutor(max_workers=8) as pool:          # 8个工位
        futures = [pool.submit(audit_one, item) for item in samples]
        for fut in as_completed(futures):                    # 谁先干完先收谁
            r = fut.result()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            if done % 500 == 0:
                print(f"{done}/{len(samples)}")

rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
ok = [r for r in rows if r.get("quality") is not None]
from collections import Counter
dist = Counter(r["quality"] for r in ok)
print(f"\n=== 全量体检报告(共{len(ok)}条,失败{len(rows)-len(ok)}) ===")
print(f"2分:{dist[2]} | 1分:{dist[1]} | 0分:{dist[0]}")
print(f"★ 噪声率: {dist[0]/len(ok)*100:.1f}%  完美率: {dist[2]/len(ok)*100:.1f}%")