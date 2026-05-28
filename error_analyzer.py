import json
import re
from collections import defaultdict, Counter

def analyze_errors(file_path):
    print(f"--- 開始深度錯誤分析：{file_path} ---")
    
    # 用來記錄每個欄位的混淆矩陣 (真實答案 -> 模型預測)
    confusion_matrices = {
        "promise_status": defaultdict(Counter),
        "verification_timeline": defaultdict(Counter),
        "evidence_status": defaultdict(Counter),
        "evidence_quality": defaultdict(Counter)
    }
    
    total_samples = 0
    error_samples = []

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"找不到檔案 {file_path}")
        return

    samples = re.split(r'========== 測試樣本 \d+ ==========', content)
    
    for i, sample in enumerate(samples):
        if not sample.strip():
            continue
            
        gt_match = re.search(r'【正確答案】:\s*(\{.*?\})', sample, re.DOTALL)
        pred_match = re.search(r'【模型預測】:\s*(\{.*?\})', sample, re.DOTALL)
        
        if gt_match and pred_match:
            total_samples += 1
            gt_json = json.loads(gt_match.group(1))
            try:
                pred_json = json.loads(pred_match.group(1))
                if "error" in pred_json:
                    continue
            except:
                continue
                
            has_error = False
            # 統計真實答案對應到的預測答案
            for key in confusion_matrices.keys():
                gt_val = gt_json.get(key, "N/A")
                pred_val = pred_json.get(key, "N/A")
                confusion_matrices[key][gt_val][pred_val] += 1
                
                if gt_val != pred_val:
                    has_error = True
            
            # 如果有錯，把這筆記錄下來 (選取前5筆當作 Debug 參考)
            if has_error and len(error_samples) < 5:
                error_samples.append((total_samples, gt_json, pred_json))

    # === 印出分析報告 ===
    print("\n" + "="*50)
    print("🔍 錯誤模式深度分析報告 (Error Pattern Analysis)")
    print("="*50)
    
    for field, matrix in confusion_matrices.items():
        print(f"\n📌 欄位: {field}")
        print("-" * 30)
        for gt_val, preds in matrix.items():
            total_gt = sum(preds.values())
            correct = preds.get(gt_val, 0)
            print(f"  真實標籤為 '{gt_val}' 的共有 {total_gt} 筆:")
            
            # 列出模型到底把它預測成什麼
            for pred_val, count in preds.most_common():
                if gt_val == pred_val:
                    print(f"    ✅ 預測正確 '{pred_val}': {count} 筆 ({(count/total_gt)*100:.1f}%)")
                else:
                    print(f"    ❌ 錯誤預測成 '{pred_val}': {count} 筆 ({(count/total_gt)*100:.1f}%)")

    print("\n" + "="*50)
    print("📝 抽樣 5 筆錯誤案例供肉眼 Debug:")
    for idx, gt, pred in error_samples:
        print(f"樣本編號 {idx}:")
        print(f"  真實: {gt}")
        print(f"  預測: {pred}\n")

if __name__ == "__main__":
    analyze_errors("evaluation_results.txt")