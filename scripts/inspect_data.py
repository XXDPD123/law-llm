"""数据体检脚本：搞清楚 16 万条数据的构成、长度和重复情况"""
import json
from collections import Counter #计数器用来统计多少次

RAW = "/home/xingxing/law-llm/data/raw/DISC-Law-SFT-Pair.jsonl"

task_counter = Counter()   # 各任务类型有多少条
dup_counter = Counter()    # 完全重复的 input 出现次数
input_lens, output_lens = [], []

with open(RAW, encoding="utf-8") as f:   #with作用是代码块结束自动关闭文件，打开文件命名为f,**读这个文件的时候，用 utf-8 规则把二进制翻译成中文、英文等文字**。
    for line_no, line in enumerate(f):    #enumerate(f)找到文件行号和改行的内容
        d = json.loads(line)  #将字符串转化为字典模式
        # id 形如 "jud_doc_sum-1"，取前缀当任务类型
        task = d["id"].rsplit("-", 1)[0]  #`rsplit(分隔符, 次数)`：**从右边开始分割，只分割 1 次**，`[0]` 取分割结果第 0 个元素
        task_counter[task] += 1
        dup_counter[d["input"][:200]] += 1   # 取前200字做指纹查重
        input_lens.append(len(d["input"]))
        output_lens.append(len(d["output"]))

n = len(input_lens)
print(f"总条数: {n}")
print(f"任务类型数: {len(task_counter)}\n")
print("=== 任务类型分布(前10) ===")
for task, cnt in task_counter.most_common(10):
    print(f"{task:25s} {cnt:6d} 条  ({cnt/n*100:.1f}%)")

def stats(name, lens):
    lens.sort()
    print(f"\n=== {name}长度统计(字符) ===")
    print(f"最短 {lens[0]} | 平均 {sum(lens)//n} | 中位数 {lens[n//2]} | 最长 {lens[-1]}")
    print(f"超过2000字符的占比: {sum(1 for x in lens if x>2000)/n*100:.1f}%")

stats("input", input_lens)
stats("output", output_lens)

dups = sum(c - 1 for c in dup_counter.values() if c > 1)
print(f"\n=== 重复情况 ===")
print(f"疑似重复条目数: {dups} ({dups/n*100:.1f}%)")