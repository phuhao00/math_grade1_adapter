"""
小学一年级数学大模型训练脚本
针对 Apple Silicon Mac 优化，使用 MPS 加速
"""

import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
import warnings

warnings.filterwarnings("ignore")

# 设置设备
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

DEVICE = get_device()
print(f"使用设备: {DEVICE}")

# 配置
MODEL_NAME = "Qwen/Qwen2.5-0.5B"  # 使用 0.5B 小模型，适合 16GB 内存
DATA_PATH = "data/grade1_math_data.json"
OUTPUT_DIR = "model/grade1_math_model"
MAX_LENGTH = 256

class MathDataset(Dataset):
    """一年级数学数据集"""
    
    def __init__(self, data_path, tokenizer, max_length=256):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        # 构建对话格式
        text = f"问题：{item['instruction']}\n回答：{item['output']}{self.tokenizer.eos_token}"
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": encoding["input_ids"].squeeze()
        }


def load_model_and_tokenizer():
    """加载模型和分词器"""
    print("正在加载预训练模型...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        padding_side="right"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float32,  # MPS 需要 float32
    )
    
    return model, tokenizer


def setup_lora(model):
    """配置 LoRA 微调"""
    print("配置 LoRA 微调...")
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,  # LoRA 秩
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # 目标层
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


def train():
    """主训练函数"""
    print("=" * 50)
    print("小学一年级数学大模型训练")
    print("=" * 50)
    
    # 加载模型
    model, tokenizer = load_model_and_tokenizer()
    
    # 应用 LoRA
    model = setup_lora(model)
    
    # 准备数据
    print("准备训练数据...")
    dataset = MathDataset(DATA_PATH, tokenizer, MAX_LENGTH)
    print(f"训练样本数: {len(dataset)}")
    
    # 数据扩增：重复数据以增加训练量
    class AugmentedDataset(Dataset):
        def __init__(self, base_dataset, repeat=10):
            self.base_dataset = base_dataset
            self.repeat = repeat
            
        def __len__(self):
            return len(self.base_dataset) * self.repeat
        
        def __getitem__(self, idx):
            return self.base_dataset[idx % len(self.base_dataset)]
    
    augmented_dataset = AugmentedDataset(dataset, repeat=10)
    print(f"扩增后训练样本数: {len(augmented_dataset)}")
    
    # 训练参数 - 针对 M5 16GB 优化
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=4,  # M5 16GB 可以用 4
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_steps=50,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        fp16=False,  # MPS 不支持 fp16
        bf16=False,
        dataloader_num_workers=0,  # MPS 建议设为 0
        remove_unused_columns=False,
        report_to="none",
    )
    
    # 数据整理器
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=augmented_dataset,
        data_collator=data_collator,
    )
    
    # 开始训练
    print("\n开始训练...")
    print("-" * 50)
    trainer.train()
    
    # 保存模型
    print("\n保存模型...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    # 同时保存合并后的模型
    print("合并并保存完整模型...")
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(f"{OUTPUT_DIR}_merged")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}_merged")
    
    print("=" * 50)
    print("训练完成！")
    print(f"LoRA 模型保存至: {OUTPUT_DIR}")
    print(f"合并模型保存至: {OUTPUT_DIR}_merged")
    print("=" * 50)


if __name__ == "__main__":
    train()
