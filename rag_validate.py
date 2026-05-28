import torch
import json
import re
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sentence_transformers import SentenceTransformer
import faiss

# ==========================================
# 1. 設定與環境初始化
# ==========================================
base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
adapter_path = "./final_esg_model_balanced" # 這裡用你原本訓練好的模型即可
output_file = "evaluation_results_rag.txt"

print("--- 正在載入生成模型與 Tokenizer ---")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, device_map="auto", torch_dtype=torch.bfloat16
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

# ==========================================
# 2. 建立 RAG 向量知識庫 (Vector DB)
# ==========================================
print("--- 正在載入 Embedding 模型 (用於 RAG 檢索) ---")
# 使用 BAAI 的輕量級強大中文 Embedding 模型
embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5")

knowledge_base_file = "train_data_balanced.jsonl" # 🌟 使用我們剛剛平衡好的資料
test_file = "test_data_200.jsonl"

print(f"--- 正在將 {knowledge_base_file} 轉換為向量知識庫 ---")
kb_texts = []
kb_answers = []

with open(knowledge_base_file, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        kb_texts.append(data['input'])
        kb_answers.append(data['output'] if isinstance(data['output'], str) else json.dumps(data['output'], ensure_ascii=False))

# 計算訓練集的向量並放入 FAISS 索引中
kb_embeddings = embedder.encode(kb_texts, convert_to_numpy=True, show_progress_bar=True)
dimension = kb_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(kb_embeddings)
print(f"✅ 知識庫建立完成！共包含 {index.ntotal} 筆參考資料。")

# 讀取測試集
with open(test_file, 'r', encoding='utf-8') as f:
    test_samples = [json.loads(line) for line in f]

# ==========================================
# 3. 定義 JSON 提取與 Prompt 組合函數
# ==========================================
def extract_json(text):
    match = re.search(r'\{.*?\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            pass
    return {"error": "無法提取有效 JSON"}

system_prompt_base = (
    "你是一個專業的 ESG 永續承諾驗證專家。請根據給定的文本，參考提供的【類似案例】，嚴格以 JSON 輸出四個欄位：\n"
    "1. promise_status ('Yes'/'No')\n"
    "2. verification_timeline ('already', 'between_2_and_5_years', 'more_than_5_years', 'N/A')\n"
    "3. evidence_status ('Yes'/'No')\n"
    "4. evidence_quality ('Clear', 'Not Clear', 'Misleading', 'N/A')\n"
    "若無承諾，後續欄位請填 'N/A'。嚴禁輸出任何非 JSON 的解釋文字。"
)

# ==========================================
# 4. 開始 RAG 動態推論
# ==========================================
print(f"--- 開始 RAG 驗證全部 {len(test_samples)} 筆資料 ---")

correct_counts = {"promise_status": 0, "verification_timeline": 0, "evidence_status": 0, "evidence_quality": 0, "exact_match": 0}

with open(output_file, 'w', encoding='utf-8') as out_f:
    for i, sample in enumerate(test_samples):
        query_text = sample['input']
        
        # 🌟 RAG 魔法：尋找最相似的 3 篇訓練資料
        query_embedding = embedder.encode([query_text], convert_to_numpy=True)
        distances, indices = index.search(query_embedding, k=3)
        
        # 組合 Dynamic Few-Shot Prompt
        few_shot_examples = "以下是 3 個與本題相似的過往判定案例供你參考：\n\n"
        for rank, idx in enumerate(indices[0]):
            few_shot_examples += f"[參考案例 {rank+1}]\n文本：{kb_texts[idx]}\n正確判定：{kb_answers[idx]}\n\n"
        
        # 將參考範例加入 System Prompt 中
        dynamic_system_prompt = system_prompt_base + "\n\n" + few_shot_examples
        
        messages = [
            {"role": "system", "content": dynamic_system_prompt},
            {"role": "user", "content": f"請對以下文本進行判定：\n{query_text}"}
        ]
        
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=200,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False
            )
            
            input_length = inputs["input_ids"].shape[1]
            generated_tokens = outputs[0][input_length:]
            assistant_response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            
            result_json = extract_json(assistant_response)
            truth_json = json.loads(sample['output']) if isinstance(sample['output'], str) else sample['output']
            
            # 計算分數
            is_exact_match = True
            if "error" not in result_json:
                for key in correct_counts.keys():
                    if key == "exact_match": continue
                    if result_json.get(key) == truth_json.get(key):
                        correct_counts[key] += 1
                    else:
                        is_exact_match = False
                if is_exact_match:
                    correct_counts["exact_match"] += 1
            
            # 寫入檔案
            out_f.write(f"\n========== 測試樣本 {i + 1} ==========\n")
            out_f.write(f"【檢索到的相似度最高案例】:\n{kb_texts[indices[0][0]][:50]}...\n")
            out_f.write(f"【正確答案】: {json.dumps(truth_json, ensure_ascii=False)}\n")
            out_f.write(f"【模型預測】: {json.dumps(result_json, ensure_ascii=False)}\n")
            out_f.write("========================================\n")
            
            if (i + 1) % 10 == 0:
                print(f"已完成 {i + 1} / {len(test_samples)} 筆...")

print(f"\n====== 📊 RAG 驗證準確率報告 ======")
total = len(test_samples)
for key in ["promise_status", "verification_timeline", "evidence_status", "evidence_quality"]:
    print(f"{key}: {correct_counts[key]/total:.1%}")
print(f"🏆 四項全對 (Exact Match): {correct_counts['exact_match']/total:.1%}")