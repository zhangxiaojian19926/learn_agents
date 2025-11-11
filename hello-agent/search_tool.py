from serpapi import SerpApiClient
from dotenv import load_dotenv
import os

load_dotenv()

def search(query: str) -> str:
    """
    使用SerpAPI进行搜索并返回结果。
    """
    print("正在使用SerpAPI进行搜索...")
    
    try:
        api_key = os.environ.get("SERPAPI_API_KEY")
        if not api_key:
            return "错误:未配置SERPAPI_API_KEY环境变量。"
        
        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "cn",
            "hl":"zh-CN",
        }
        
        client = SerpApiClient(params)
        result = client.get_json()
        
        if "answer_box_list" in result:
            return "\n".join(result["answer_box_list"])
        
        if "answer_box" in result and "answer" in result["answer_box"]:
            return result["answer_box"]["answer"]
        
        if "organic_results" in result:
            snippets = [
                f"[{i+1}] {result.get('title', '')}\n{result.get('snippet', '')}"
                for i, result in enumerate(result["organic_results"][:3])
            ]
            
            return "\n\n".join(snippets)
            
        if "knowledge_graph" in result and "description" in result["knowledge_graph"]:
            return "\n".join([result["knowledge_graph"]["description"]])
        
        return f"未找到{query}结果。"

    except Exception as e:
        return f"错误:执行SerpAPI搜索时出现问题 - {e}"
    
