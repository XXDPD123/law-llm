"""构建v2数据集：根据全量体检报告，过滤掉0分(确诊坏死)样本"""
import json

TRAIN = "/home/xingxing/law-llm/data/processed/law_exam_v1_train.json"
AUDIT = "/home/xingxing/law-llm/eval/results/train_audit_all.jsonl"
OUT = "/home/xingxing/law-llm/data/processed/law_exam_v2_train.json"

data = json.load(open(TRAIN, encoding="utf-8"))
# 字典当索引:idx→分数,查一条O(1)(7640条全量join,秒完成;双层for循环就是它的反面教材)
audit = {r["idx"]: r["quality"] for r in map(json.loads, open(AUDIT, encoding="utf-8"))}

kept = []
for idx, d in enumerate(data):
    if audit.get(idx, 0) >= 1:     # 1分和2分保留;0分与查无体检结果的都扔
        kept.append(d)

json.dump(kept, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"v1: {len(data)} 条 → v2: {len(kept)} 条 (剔除 {len(data)-len(kept)} 条, "
      f"剔除率 {(len(data)-len(kept))/len(data)*100:.1f}%)")