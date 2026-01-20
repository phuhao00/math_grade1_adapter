# 小学一年级数学大模型

一个专门针对小学一年级数学知识的小型语言模型，能够回答一年级范围内的数学问题。

## 一年级数学知识范围

- **数的认识**: 0-100的数字
- **加法**: 20以内的加法
- **减法**: 20以内的减法  
- **比较大小**: 多少、大小、长短
- **认识图形**: 正方形、长方形、圆形、三角形
- **认识钟表**: 整点和半点
- **人民币**: 元、角、分的认识

## 项目结构

```
math_student/
├── data/
│   └── grade1_math_data.json    # 训练数据
├── model/                        # 保存训练好的模型
├── train.py                      # 训练脚本
├── chat.py                       # 问答交互脚本
└── requirements.txt              # 依赖包
```

## 使用方法

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 训练模型
```bash
python train.py
```

### 3. 进行问答
```bash
python chat.py
```

## 硬件要求

- Apple Silicon Mac (M1/M2/M3/M4/M5)
- 16GB+ 内存
- 使用 MPS (Metal Performance Shaders) 加速
