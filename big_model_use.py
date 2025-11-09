# 调用千问1.5 0.5B chat模型
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 指定模型ID
model_id = "Qwen/Qwen1.5-0.5B-Chat"

# 设置设备，优先制模型在CPU上运行
device = "cpu" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_id)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(model_id).to(device)

print("Model loaded successfully")

# 准备对话
message = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "你好，介绍一下自己"}
]

# 使用分词器的模板格式输入
text = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)

# 编码输入文本
model_inputs = tokenizer([text], return_tensors="pt").to(device)
print("Inputs encoded successfully")
print(model_inputs)

# 使用模型生成响应
# max_new_tokens 控制了生成的最大长度
generated_ids = model.generate(
    model_inputs.input_ids,
    max_new_tokens=512
)

# 解码输出
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

# 解码生成响应 token_id
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(f"Response: {response}")


