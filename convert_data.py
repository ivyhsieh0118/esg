import json
import pandas as pd
import os
import random

# 設定檔名與路徑
input_file = 'vpesg_4k_train_1000.json'
jsonl_output = 'train_data.jsonl'
csv_output = 'submission.csv'

def convert():
    if not os.path.exists(input_file):
        print(f"錯誤：找不到檔案 {input_file}")
        return

    with open(input_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    formatted_jsonl = []
    csv_rows = []

    for entry in raw_data:
        # --- 1. 定義標準輸出的字典 (加入階層邏輯清理機制) ---
        p_status = entry.get("promise_status", "No")
        e_status = entry.get("evidence_status", "No")
        
        # 強制對齊邏輯：若沒承諾，後續欄位全部強制為 N/A
        if p_status == "No":
            timeline = "N/A"
            e_status = "N/A"
            e_quality = "N/A"
        else:
            timeline = entry.get("verification_timeline", "N/A")
            # 若有承諾但沒證據，證據品質強制為 N/A
            if e_status == "No":
                e_quality = "N/A"
            else:
                e_quality = entry.get("evidence_quality") or "N/A"

        model_output = {
            "promise_status": p_status,
            "verification_timeline": timeline,
            "evidence_status": e_status,
            "evidence_quality": e_quality
        }
        
        # --- 2. 訓練資料處理 (JSONL) ---
        # 強化 Instruction，加入階層邏輯的順序引導
        formatted_jsonl.append({
            "instruction": (
                "你是一個專業的 ESG 永續承諾驗證專家。請根據給定的文本，嚴格依照邏輯順序判斷並以 JSON 輸出四個欄位：\n"
                "1. 判斷是否有承諾 (promise_status: 'Yes'/'No')。\n"
                "2. 若有承諾，評估完成時程 (verification_timeline: 'already', 'between_2_and_5_years', 'more_than_5_years', 'N/A')。\n"
                "3. 判斷是否提供支持證據 (evidence_status: 'Yes'/'No')。\n"
                "4. 若有證據，評估證據清晰度 (evidence_quality: 'Clear', 'Not Clear', 'Misleading', 'N/A')。\n"
                "若前項判斷為否，後續相關欄位請填 'N/A'。嚴禁輸出任何非 JSON 的解釋文字。"
            ),
            "input": f"領域: {entry.get('esg_type', 'N/A')}\n文本: {entry.get('data', '')}",
            "output": json.dumps(model_output, ensure_ascii=False)
        })
        
        # --- 3. CSV 資料處理 (提交格式) ---
        # 僅保留競賽要求的欄位，確保上傳不會失敗
        csv_rows.append({
            "id": entry.get("id"),
            "promise_status": model_output["promise_status"],
            "verification_timeline": model_output["verification_timeline"],
            "evidence_status": model_output["evidence_status"],
            "evidence_quality": model_output["evidence_quality"]
        })

    # --- 4. 寫入 JSONL ---
    # 1. 隨機洗牌 (確保模型不會學到順序)
    random.shuffle(formatted_jsonl)

    # 2. 切分資料 (80% 訓練，20% 測試)
    split_idx = int(len(formatted_jsonl) * 0.8)
    train_data = formatted_jsonl[:split_idx]
    test_data = formatted_jsonl[split_idx:]

    # 3. 分別儲存檔案
    with open('train_data_800.jsonl', 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    with open('test_data_200.jsonl', 'w', encoding='utf-8') as f:
        for item in test_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"資料切分完成：訓練集 {len(train_data)} 筆，測試集 {len(test_data)} 筆")


    # --- 5. 寫入 CSV ---
    df = pd.DataFrame(csv_rows)
    # 確保欄位順序完全正確
    df = df[["id", "promise_status", "verification_timeline", "evidence_status", "evidence_quality"]]
    df.to_csv(csv_output, index=False, encoding='utf-8-sig')

    print(f"處理完成！")
    print(f"- 產生提交格式範本: {csv_output}")

if __name__ == "__main__":
    convert()