"""训练数据体检：抽样让裁判检查训练样本的解析质量，量化噪声率"""
import json
import random
import sys
from collections import Counter
from openai import OpenAI
from utils import load_key    # 用公共工具箱

TRAIN_PATH = "/home/xingxing/law-llm/data/processed/law_exam_v1_train.json"
OUT = "/home/xingxing/law-llm/eval/results/train_audit.jsonl"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100

random.seed(42)               # 固定抽样，可复现
data = json.load(open(TRAIN_PATH, encoding="utf-8"))
samples = random.sample(data, min(N, len(data)))

key = load_key()
if not key:
    raise SystemExit("找不到key")
client = OpenAI(api_key=key, base_url="https://api.deepseek.com")


def audit(question, gold):
    prompt = f"""你是法律教材质检员。下面是一道司法考试题和它的标准答案(含解析)。
请检查这条标准答案本身的质量：解析引用的法条是否真实正确、论证是否支持所选选项、有无编造或自相矛盾。

评分：0=解析有实质性错误(法条错误/矛盾/编造)；1=方向对但有瑕疵；2=正确完整

题目：
{question}

标准答案：
{gold}

只输出一行JSON：{{"quality": 0或1或2, "issue": "有问题一句话点明,没问题写无"}}"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = resp.choices[0].message.content.strip()
    for fence in ("```json", "```"):     # 剥markdown围栏(老朋友了)
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


with open(OUT, "w", encoding="utf-8") as f:
    for i, d in enumerate(samples):
        question = d["instruction"] + "\n" + d["input"]
        try:
            r = audit(question, d["output"])
        except Exception as e:
            r = {"quality": None, "issue": f"解析失败:{e}"}
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(samples)} 已体检")

rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
ok = [r for r in rows if r.get("quality") is not None]
dist = Counter(r["quality"] for r in ok)
print("\n=== 训练数据体检报告 ===")
print(f"样本数: {len(ok)} (失败{len(rows)-len(ok)}条)")
print(f"质量分布: 2分(好){dist[2]} | 1分(瑕疵){dist[1]} | 0分(实质错误){dist[0]}")
print(f"★ 噪声率(0分占比): {dist[0]/len(ok)*100:.1f}%")
print(f"完美率(2分占比): {dist[2]/len(ok)*100:.1f}%")
print("\n=== 0分样本的问题点(前5条) ===")
shown = 0
for r in ok:
    if r["quality"] == 0 and shown < 5:
        print("-", r["issue"][:80])
        shown += 1