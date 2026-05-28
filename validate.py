import torch
import json
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 1. 設定模型路徑
base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./final_esg_model_balanced"
output_file = "evaluation_results_v3.txt"

print("--- 正在載入模型與環境 ---")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, 
    device_map="auto", 
    torch_dtype=torch.bfloat16
)

model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

# 2. 準備測試資料
test_file = "test_data_200.jsonl"
print(f"載入測試檔案: {test_file}")
with open(test_file, 'r', encoding='utf-8') as f:
    test_samples = [json.loads(line) for line in f]

# 3. 定義 JSON 提取與解析函數
def extract_json(text):
    match = re.search(r'\{.*?\}', text, re.DOTALL)
    if match:
        try:
            # 確保提取出來的是合法 JSON 物件，方便後續比對
            parsed = json.loads(match.group())
            return parsed
        except json.JSONDecodeError:
            return {"error": "JSON 格式損壞"}
    return {"error": "無法提取有效 JSON"}

# 4. 【關鍵】：加入 2024 基準年的時程判斷邏輯，降低模型運算負擔
system_prompt = (
    "你是一個專業的 ESG 永續承諾驗證專家。請根據給定的文本，嚴格依照邏輯順序判斷並以 JSON 輸出四個欄位：\n\n"
    "【基準年設定】：本任務所有文本皆來自 2024 年發布之報告，請以 2024 年為基準判斷時程。\n\n"
    "1. 判斷是否有承諾 (promise_status: 'Yes'/'No')。\n"
    "2. 若有承諾，評估完成時程 (verification_timeline)。判斷標準如下：\n"
    "   - 'already': 目標已達成，或承諾年份為 2024 (含) 以前。\n"
    "   - 'between_2_and_5_years': 承諾年份落在 2026 至 2029 年之間。\n"
    "   - 'more_than_5_years': 承諾年份為 2030 年 (含) 以後。\n"
    "   - 'N/A': 未提及具體目標年份。\n"
    "3. 判斷是否提供支持證據 (evidence_status: 'Yes'/'No')。\n"
    "4. 若有證據，評估證據清晰度 (evidence_quality: 'Clear', 'Not Clear', 'Misleading', 'N/A')。\n\n"
    "若前項判斷為否，後續相關欄位請填 'N/A'。嚴禁輸出任何非 JSON 的解釋文字。"
)

# 用來計算正確率的計數器
correct_counts = {
    "promise_status": 0,
    "verification_timeline": 0,
    "evidence_status": 0,
    "evidence_quality": 0,
    "exact_match": 0 # 四個全對才算
}

# 5. 開始驗證
print(f"--- 開始驗證全部 {len(test_samples)} 筆資料，結果將寫入 {output_file} ---")

with open(output_file, 'w', encoding='utf-8') as out_f:
    for i, sample in enumerate(test_samples):
        messages = [
            {"role": "system", "content": system_prompt},
            # 對齊訓練資料的 Input 格式
            {"role": "user", "content": sample['input']}
        ]
        
        # 1. 第一步：純粹套用對話模板，產出字串 (tokenize=False)
        prompt_text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # 2. 第二步：將字串轉為標準的 Tokenizer 輸出 (解決 KeyError: 'shape' 的防呆寫法)
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        
        # 3. 正確執行 generate
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],           # 嚴格指定 Tensor
                attention_mask=inputs["attention_mask"], # 嚴格指定 Tensor
                max_new_tokens=200,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False
            )
            
            # 4. 切割生成結果
            input_length = inputs["input_ids"].shape[1]
            generated_tokens = outputs[0][input_length:]
            assistant_response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            
            # 解析結果
            result_json = extract_json(assistant_response)
            
            # 取得正確解答 (將資料集中的 JSON 字串轉為字典)
            if isinstance(sample['output'], str):
                truth_json = json.loads(sample['output'])
            else:
                truth_json = sample['output']
            
            # 計算分數
            is_exact_match = True
            if "error" not in result_json:
                for key in correct_counts.keys():
                    if key == "exact_match": continue
                    if result_json.get(key) == truth_json.get(key):
                        correct_counts[key] += 1
                    else:
                        is_exact_match = False
                
                # 如果四個欄位全對，Exact Match +1
                if is_exact_match:
                    correct_counts["exact_match"] += 1
            
            # 寫入檔案
            out_f.write(f"\n========== 測試樣本 {i + 1} ==========\n")
            out_f.write(f"【正確答案】: {json.dumps(truth_json, ensure_ascii=False)}\n")
            out_f.write(f"【模型預測】: {json.dumps(result_json, ensure_ascii=False)}\n")
            if not is_exact_match and "error" not in result_json:
                out_f.write("⚠️ [錯題標記] 此題未完全命中\n")
            out_f.write("========================================\n")
            
            if (i + 1) % 10 == 0:
                print(f"已完成 {i + 1} / {len(test_samples)} 筆...")

# 6. 輸出準確率報告
total = len(test_samples)
print("\n====== 📊 驗證準確率報告 ======")
print(f"1. 承諾判斷 (promise_status): {correct_counts['promise_status']/total:.1%}")
print(f"2. 時程評估 (verification_timeline): {correct_counts['verification_timeline']/total:.1%}")
print(f"3. 證據判斷 (evidence_status): {correct_counts['evidence_status']/total:.1%}")
print(f"4. 證據品質 (evidence_quality): {correct_counts['evidence_quality']/total:.1%}")
print(f"🏆 四項全對 (Exact Match): {correct_counts['exact_match']/total:.1%}")
print(f"詳細錯誤分析請查看: {output_file}")