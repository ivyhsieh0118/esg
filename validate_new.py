import torch
import json
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 1. 設定模型路徑 (請確認 final_esg_model 資料夾存在)
base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./final_esg_model"
output_file = "evaluation_results.txt" # 新增：指定輸出檔案名稱

print("--- 正在載入模型與環境 ---")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

# 載入基礎模型 (建議保持與訓練時相同的量化配置)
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

# 3. 定義 JSON 提取函數 (防禦性機制)
def extract_json(text):
    # 利用正規表達式抓取 `{` 到 `}` 的區塊
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return match.group()
    return '{"error": "無法提取有效 JSON"}'

# 4. 開始驗證
print(f"--- 開始驗證全部 {len(test_samples)} 筆資料，結果將寫入 {output_file} ---")

# 新增：開啟檔案準備寫入 (使用 'w' 模式會覆蓋舊檔案)
with open(output_file, 'w', encoding='utf-8') as out_f:
    
    # 修改：移除 [:10]，讓迴圈跑完整個 test_samples 列表
    for i, sample in enumerate(test_samples):
        # 使用 Chat Template 建立嚴格的身分隔離
        messages = [
            {
                "role": "system", 
                "content": (
                    "你是一個嚴格的 JSON 稽核機器。你的輸出必須且僅能包含一個完整的 JSON 物件。\n"
                    "嚴禁任何摘要、嚴禁解釋、嚴禁使用陣列。如果內容不明確，請填寫 'N/A'。\n"
                    '格式必須對應：{"promise_status": "...", "verification_timeline": "...", "evidence_status": "...", "evidence_quality": "..."}'
                )
            },
            {"role": "user", "content": f"根據以下文本嚴格輸出 JSON：\n{sample['input']}"}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")

        with torch.no_grad():
            # 強制使用 Greedy Search (temperature=0) 以保證格式穩定性
            outputs = model.generate(
                **inputs, 
                max_new_tokens=200,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
                temperature=0.0
            )
            
            # 解析輸出
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 抓取 assistant 之後的部分
            assistant_response = response.split("assistant")[-1].strip()
            result_json = extract_json(assistant_response)
            
            # 修改：將原本的 print 改為寫入檔案 (out_f.write 必須手動加上換行符號 \n)
            out_f.write(f"\n========== 測試樣本 {i + 1} ==========\n")
            out_f.write(f"【正確答案】: {sample['output']}\n")
            out_f.write(f"【模型預測】: {result_json}\n")
            out_f.write("========================================\n")
            
            # 選擇性：在終端機印出進度，避免畫面停滯讓你以為程式卡住
            if (i + 1) % 10 == 0:
                print(f"已完成 {i + 1} / {len(test_samples)} 筆...")

print(f"--- 驗證完成！所有結果已儲存至 {output_file} ---")