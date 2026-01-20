"""
小学一年级数学问答交互脚本
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
import re

warnings.filterwarnings("ignore")

# 模型路径
MODEL_PATH = "model/grade1_math_model_merged"

# 一年级数学范围检查关键词
GRADE1_KEYWORDS = [
    # 数字相关
    "加", "减", "等于", "多少", "几", "数", "算",
    # 图形
    "正方形", "长方形", "圆形", "三角形", "图形", "边", "角",
    # 钟表
    "钟", "点", "时间", "几点", "半",
    # 人民币
    "元", "角", "分", "钱", "人民币",
    # 比较
    "大", "小", "比较", "多", "少", "长", "短",
    # 应用题关键词
    "苹果", "糖", "书", "铅笔", "人", "只", "个", "条", "本",
    "一共", "还剩", "还有", "原来",
    # 数位
    "个位", "十位", "两位数", "一位数",
    # 基础问候
    "你好", "你是谁", "你会", "教我", "什么是"
]

# 超纲关键词（不应该回答的内容）
OUT_OF_SCOPE = [
    "乘法", "除法", "乘", "除", "倍", "分数", "小数", "百分",
    "面积", "周长", "体积", "平方", "立方",
    "方程", "未知数", "x", "代数",
    "负数", "绝对值", "根号", "平方根",
    "角度", "度数", "直角", "锐角", "钝角",
    "千", "万", "亿",  # 超过100的大数
    "公里", "千米", "吨",  # 复杂单位
    "概率", "统计", "平均",
]


def is_grade1_math(question: str) -> bool:
    """检查问题是否在一年级数学范围内"""
    question = question.lower()
    
    # 检查是否包含超纲内容
    for keyword in OUT_OF_SCOPE:
        if keyword in question:
            return False
    
    # 检查数字范围（100以内）
    numbers = re.findall(r'\d+', question)
    for num in numbers:
        if int(num) > 100:
            return False
    
    # 检查是否包含一年级数学关键词
    for keyword in GRADE1_KEYWORDS:
        if keyword in question:
            return True
    
    # 如果包含数字和基本运算，也认为是数学问题
    if numbers and any(op in question for op in ['+', '-', '加', '减']):
        return True
    
    # 默认放宽：如果问题很短且包含数字，可能是数学问题
    if len(question) < 20 and numbers:
        return True
        
    return True  # 对于不确定的问题，尝试回答


def get_out_of_scope_response(question: str) -> str:
    """返回超纲提示"""
    for keyword in OUT_OF_SCOPE:
        if keyword in question:
            return f"小朋友，'{keyword}'这个内容超出了一年级的范围哦！一年级我们主要学习20以内的加减法、认识图形、看钟表和认识人民币。你可以问我这些方面的问题！"
    
    # 检查数字是否超范围
    numbers = re.findall(r'\d+', question)
    for num in numbers:
        if int(num) > 100:
            return f"小朋友，{num}这个数字太大啦！一年级我们主要学习100以内的数字，20以内的加减法。你可以问我小一点的数字哦！"
    
    return "小朋友，这个问题可能超出了一年级的范围。你可以问我加法、减法、认识图形、看钟表这些问题！"


def load_model():
    """加载训练好的模型"""
    print("正在加载数学小助手模型...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
        
        # 设置设备
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        
        model = model.to(device)
        model.eval()
        
        print(f"模型加载成功！使用设备: {device}")
        return model, tokenizer, device
        
    except Exception as e:
        print(f"模型加载失败: {e}")
        print("请先运行 train.py 训练模型！")
        return None, None, None


def generate_response(model, tokenizer, device, question: str) -> str:
    """生成回答"""
    
    # 检查是否超纲
    if not is_grade1_math(question):
        return get_out_of_scope_response(question)
    
    # 构建输入
    prompt = f"问题：{question}\n回答："
    
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )
    
    # 解码
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 提取回答部分
    if "回答：" in response:
        response = response.split("回答：")[-1].strip()
    
    # 清理多余的问答对
    if "问题：" in response:
        response = response.split("问题：")[0].strip()
    
    return response


def chat():
    """交互式问答"""
    print("=" * 50)
    print("🧮 小学一年级数学小助手 🧮")
    print("=" * 50)
    print("欢迎小朋友！我可以帮你解答一年级数学问题。")
    print("包括：20以内加减法、认识图形、看钟表、认识人民币等")
    print("输入 'quit' 或 'exit' 退出")
    print("-" * 50)
    
    model, tokenizer, device = load_model()
    if model is None:
        return
    
    while True:
        try:
            question = input("\n你的问题: ").strip()
            
            if not question:
                continue
                
            if question.lower() in ['quit', 'exit', '退出', '再见']:
                print("\n再见，小朋友！好好学习数学哦！👋")
                break
            
            response = generate_response(model, tokenizer, device, question)
            print(f"\n数学小助手: {response}")
            
        except KeyboardInterrupt:
            print("\n\n再见！👋")
            break
        except Exception as e:
            print(f"出错了: {e}")


if __name__ == "__main__":
    chat()
