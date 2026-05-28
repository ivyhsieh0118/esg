import json
from collections import Counter

def analyze_label_distribution(file_path):
    print(f"--- 開始分析 {file_path} 的標籤分佈 ---")
    
    # 建立四個計數器來統計各欄位的答案
    counts = {
        "promise_status": Counter(),
        "verification_timeline": Counter(),
        "evidence_status": Counter(),
        "evidence_quality": Counter()
    }
    
    total_samples = 0
    error_samples = 0

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                
                try:
                    # 讀取 JSONL 的每一行
                    data = json.loads(line)
                    
                    # 取出 'output' 欄位 (裡面包著答案的 JSON 字串)
                    output_data = data.get('output', '{}')
                    
                    # 將字串轉回 JSON 字典
                    if isinstance(output_data, str):
                        output_json = json.loads(output_data)
                    else:
                        output_json = output_data

                    total_samples += 1
                    
                    # 統計各欄位的數量
                    for key in counts.keys():
                        val = output_json.get(key, "MISSING") # 萬一欄位遺失標記為 MISSING
                        counts[key][val] += 1
                        
                except json.JSONDecodeError:
                    error_samples += 1
    except FileNotFoundError:
        print(f"❌ 找不到檔案：{file_path}，請確認檔名或路徑是否正確。")
        return

    print(f"\n✅ 總共成功讀取 {total_samples} 筆資料 (解析失敗: {error_samples} 筆)\n")
    
    # 印出精美的統計報表
    for field, counter in counts.items():
        print(f"📊 【{field}】 分佈狀況：")
        # 依照數量多寡降序排列
        for val, count in counter.most_common():
            percentage = (count / total_samples) * 100 if total_samples > 0 else 0
            print(f"  - {val:<25} : {count:>4} 筆 ({percentage:>5.1f}%)")
        print("-" * 50)

if __name__ == "__main__":
    # 這裡放你的訓練集檔名
    analyze_label_distribution("train_data_800.jsonl")