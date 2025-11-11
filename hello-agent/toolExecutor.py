from typing import List, Dict
from search_tool import search
import os

class ToolExecutor:
    """
    工具执行器
    """
    def __init__(self):
        self.tools: Dict[str, any] = {} # type: ignore
        
    def register_tool(self, tool_name: str, tool_description:str, tool_function: any): # type: ignore
        """
        注册工具
        """
        if tool_name in self.tools:
            print(f"错误: 工具 '{tool_name}' 已经存在, 将被覆盖")
            
        self.tools[tool_name] = {
            "description": tool_description,
            "function": tool_function
        }
        
        print(f"工具 '{tool_name}' 注册成功")
        
    def getTools(self, tool_name) -> callable: # type: ignore
        """
        根据名称获取所有工具
        """
        return self.tools.get(tool_name, {}).get("function")
    
    def getAvailableTools(self) -> str:
        """
        获取所有可用的工具名称
        """
        return "\n".join(
            f"- {name}: {info['description']}"
            for name, info in self.tools.items()
        )
        
if __name__ == "__main__":
    # 1. 创建工具执行器
    executor = ToolExecutor()
    
    # 2. 注册工具
    executor.register_tool(
        tool_name="search",
        tool_description="一个网页搜索引擎。当你需要回答关于实事、事实以及在你的知识库里找不到的信息时，应使用这个工具。",
        tool_function=search
    )
    
    # 3. 获取所有可用的工具名称
    print("可用工具:\n", executor.getAvailableTools())
    
    # 4. 获取工具函数
    print("工具执行")
    tool_name = "search"
    tool_input = "英伟达最新的GPU型号是什么"
    tool_function = executor.getTools(tool_name)
    
    if tool_function:
        print(f"正在执行工具 '{tool_name}'...")
        observation = tool_function(tool_input)
        print(f"工具 '{tool_name}' 输出: {observation}")
    else:
        print(f"错误: 工具 '{tool_name}' 不存在")
    