import json
import random

input_file = "train_data_800.jsonl"
output_file = "train_data_balanced.jsonl"

print(f"--- 開始平衡資料集 ---")

balanced_data = []
no_promise_samples = []
not_clear_samples = []

# 1. 讀取並分類資料
with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        output_json = json.loads(data['output']) if isinstance(data['output'], str) else data['output']
        
        # 原始資料先全部加進去
        balanced_data.append(data)
        
        # 收集稀有樣本
        if output_json.get("promise_status") == "No":
            no_promise_samples.append(data)
        
        if output_json.get("evidence_quality") == "Not Clear":
            not_clear_samples.append(data)

# 2. 進行資料擴增 (Oversampling)
# 將 149 筆的 No 複製 3 次 (大約增加 450 筆)，讓 Yes/No 比例接近 650:600
for _ in range(3):
    balanced_data.extend(no_promise_samples)

# 將 94 筆的 Not Clear 複製 2 次 (大約增加 188 筆)，強化模糊邊界的辨識力
for _ in range(2):
    balanced_data.extend(not_clear_samples)

# 3. 打亂順序並輸出
random.shuffle(balanced_data)

with open(output_file, 'w', encoding='utf-8') as f:
    for item in balanced_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f"✅ 平衡完成！新的訓練集 {output_file} 共包含 {len(balanced_data)} 筆資料。")