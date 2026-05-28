import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

# 1. 模型與 Tokenizer 設定
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right" 

# 2. 準備 4-bit 量化設定
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    device_map="auto", 
    quantization_config=bnb_config
)

# 3. [改進] 同時準備訓練集與驗證集
print("正在載入資料集...")
dataset = load_dataset(
    'json', 
    data_files={
        'train': 'train_data_balanced.jsonl',
        'test': 'test_data_200.jsonl'
    }
)

# 4. 格式化處理函數
def format_and_add_text_column(example):
    # [改進] 直接取用 convert_data.py 中精心設計的 instruction
    # 若該筆資料沒有 instruction，才使用備用的預設提示詞
    default_sys = "你是一個專業的 ESG 稽核員。請嚴格以 JSON 格式輸出，不可包含解釋文字。"
    system_prompt = example.get('instruction', default_sys)
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example['input']},
        {"role": "assistant", "content": example['output']}
    ]
    
    text = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=False
    )
    
    return {"text": text}

# 5. 轉換資料集格式
print("正在轉換資料集格式...")
train_dataset = dataset['train'].map(format_and_add_text_column)
eval_dataset = dataset['test'].map(format_and_add_text_column)

# 6. LoRA 設定
peft_config = LoraConfig(
    r=16, 
    lora_alpha=32, 
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], 
    task_type="CAUSAL_LM"
)

# 7. [改進] SFTConfig 訓練參數優化
sft_config = SFTConfig(
    output_dir="./esg_model_balanced_output",
    dataset_text_field="text",         
    per_device_train_batch_size=4,       # [改進] 提升以加快速度 (依顯存調整)
    per_device_eval_batch_size=4,        # [改進] 驗證時的 batch size
    gradient_accumulation_steps=4,       # [改進] 4 * 4 = 16 (維持總 Batch Size 不變)
    learning_rate=2e-4,
    num_train_epochs=3,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    eval_strategy="epoch",               # [改進] 每個 epoch 結束後進行驗證
    save_strategy="epoch",               # [改進] 每個 epoch 儲存一次
    load_best_model_at_end=True,         # [改進] 訓練結束時，自動載入 eval_loss 最低的模型
    metric_for_best_model="eval_loss",
    packing=False,
    max_length=1024,
)

# 8. SFTTrainer 宣告
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,           # [改進] 放入驗證集
    args=sft_config, 
    peft_config=peft_config,
    processing_class=tokenizer,
)

# 9. 開始訓練
print("開始正式訓練...")
trainer.train()

# 10. 儲存最終最佳模型
trainer.save_model("./final_esg_model_balanced") # 👈 換一個新的最終模型資料夾名稱
print("訓練完成！最佳模型已儲存至 ./final_esg_model_balanced")