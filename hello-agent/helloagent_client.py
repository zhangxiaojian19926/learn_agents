import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict


# 加载.env文件
load_dotenv()

class HelloAgentsLLM:
    def __init__(self, model:str = None,apiKey:str = None, baseUrl:str = None, timeout:int = None): # type: ignore
        """初始化客户端"""
        self.model = model or os.getenv("LLM_MODEL_ID")
        apiKey = apiKey or os.getenv("LLM_API_KEY") # type: ignore
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL") # type: ignore
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))
        
        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("请检查环境变量是否正确设置，检查.env文件是否正确填写。")
        
        self.client = OpenAI(api_key=apiKey, base_url=baseUrl, timeout=timeout)
        
    def think(self, messages:List[Dict[str, str]], temperature:float = 0) -> str:
        """
        调用模型进行思考
        :param messages: 聊天记录
        :param temperature: 模型温度
        :return: 模型输出
        """
        
        print(self.model, "开始思考...")
        try:
            response = self.client.chat.completions.create(
                model=self.model, # type: ignore
                messages=messages, # type: ignore
                temperature=temperature,
                stream=True,
            )     # type: ignore
            
            # 处理模型输出
            print(self.model, "开始处理模型输出...")   
            collected_content = []
            for chunk in response:
                content = chunk.choices[0].delta.content or ""
                # print(content, end="", flush=True)
                collected_content.append(content)
            print()
            return "".join(collected_content)
        
        except Exception as e:
            print(f"错误:{self.model}执行时出现问题 - {e}")
            return f"错误:{self.model}执行时出现问题 - {e}"
        
# --- 测试代码 ----
if __name__ == "__main__":
    llm = HelloAgentsLLM()
    messages = [
        {"role": "system", "content": "你是一个助手"},
        {"role": "user", "content": "写一个快速排序算法"},
    ]
    print(llm.think(messages))