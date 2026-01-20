"""
测试脚本 - 快速验证模型效果
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings

warnings.filterwarnings("ignore")

MODEL_PATH = "model/grade1_math_model_merged"

def test_model():
    print("正在加载模型...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    model = model.to(device)
    model.eval()
    print(f"模型加载完成，使用设备: {device}")
    
    # 测试问题
    test_questions = [
        "1加1等于多少？",
        "5加4等于几？",
        "10减3等于多少？",
        "什么是正方形？",
        "9点整时钟表指针怎么指？",
        "1元等于多少角？",
        "小明有5个苹果，吃了2个，还剩几个？",
        "你好",
    ]
    
    print("\n" + "=" * 60)
    print("测试一年级数学问答模型")
    print("=" * 60)
    
    for q in test_questions:
        prompt = f"问题：{q}\n回答："
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.2,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "回答：" in response:
            response = response.split("回答：")[-1].strip()
        if "问题：" in response:
            response = response.split("问题：")[0].strip()
        
        print(f"\n问: {q}")
        print(f"答: {response}")
        print("-" * 60)

if __name__ == "__main__":
    test_model()
