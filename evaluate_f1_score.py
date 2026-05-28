import json
import re
try:
    from sklearn.metrics import f1_score, precision_score, recall_score
except ImportError:
    print("請先執行： pip install scikit-learn")
    exit()

def evaluate_competition_metrics(file_path):
    print(f"--- 載入並解析官方指標 {file_path} ---")
    
    y_true = {
        "promise_status": [],
        "evidence_status": [],
        "evidence_quality": [],
        "verification_timeline": []
    }
    y_pred = {
        "promise_status": [],
        "evidence_status": [],
        "evidence_quality": [],
        "verification_timeline": []
    }
    
    invalid_json_count = 0
    total_samples = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"找不到檔案 {file_path}")
        return

    samples = re.split(r'========== 測試樣本 \d+ ==========', content)
    
    for sample in samples:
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
                    raise ValueError("JSON格式錯誤")
            except:
                invalid_json_count += 1
                pred_json = {k: "INVALID_FORMAT" for k in y_true.keys()}
            
            for key in y_true.keys():
                y_true[key].append(gt_json.get(key, "N/A"))
                y_pred[key].append(pred_json.get(key, "N/A"))
    
    print("\n" + "="*70)
    print("🏆 官方競賽指標全面評估報告 (Precision / Recall / Macro-F1)")
    print("="*70)
    print(f"總測試樣本數: {total_samples}")
    print(f"無效/崩潰 JSON 數量: {invalid_json_count}")
    print("-" * 70)
    
    if total_samples > 0:
        def calc_metrics(y_t, y_p):
            p = precision_score(y_t, y_p, average='macro', zero_division=0)
            r = recall_score(y_t, y_p, average='macro', zero_division=0)
            f1 = f1_score(y_t, y_p, average='macro', zero_division=0)
            return p, r, f1

        p_prom, r_prom, f1_prom = calc_metrics(y_true["promise_status"], y_pred["promise_status"])
        p_evid, r_evid, f1_evid = calc_metrics(y_true["evidence_status"], y_pred["evidence_status"])
        p_qual, r_qual, f1_qual = calc_metrics(y_true["evidence_quality"], y_pred["evidence_quality"])
        p_time, r_time, f1_time = calc_metrics(y_true["verification_timeline"], y_pred["verification_timeline"])
        
        print(f"【子任務一：承諾語句識別 (20%)】")
        print(f"   Precision: {p_prom:.4f} | Recall: {r_prom:.4f} | Macro-F1: {f1_prom:.4f}")
        
        print(f"\n【子任務二：支持證據連結 (30%)】")
        print(f"   Precision: {p_evid:.4f} | Recall: {r_evid:.4f} | Macro-F1: {f1_evid:.4f}")
        
        print(f"\n【子任務三：證據清晰度評估 (35%)】")
        print(f"   Precision: {p_qual:.4f} | Recall: {r_qual:.4f} | Macro-F1: {f1_qual:.4f}")
        
        print(f"\n【子任務四：預期驗證時機推論 (15%)】")
        print(f"   Precision: {p_time:.4f} | Recall: {r_time:.4f} | Macro-F1: {f1_time:.4f}")
        
        print("-" * 70)
        final_score = (f1_prom * 0.20) + (f1_evid * 0.30) + (f1_qual * 0.35) + (f1_time * 0.15)
        print(f"🚀 最終加權競賽總分 (Final Score): {final_score:.4f} / 1.0000")
        print("="*70 + "\n")

if __name__ == "__main__":
    evaluate_competition_metrics("evaluation_results_rag.txt")