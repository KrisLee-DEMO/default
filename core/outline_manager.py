from typing import Dict, Any, Optional
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
import json
import os
import glob
from core.llm_client import LLMClient

class OutlineGenerator:
    """
    大纲生成器，负责根据前文和总纲自动生成下一章大纲
    """
    
    def __init__(self, model: str = "gemini-1.5-flash"):
        """
        初始化大纲生成器
        
        Args:
            model: 用于生成大纲的LLM模型名称
        """
        # 设置HTTP代理，确保能连接到Gemini
        PROXY_URL = "http://127.0.0.1:1087"
        os.environ["http_proxy"] = PROXY_URL
        os.environ["https_proxy"] = PROXY_URL
        os.environ["all_proxy"] = PROXY_URL
        
        # 初始化LLM客户端
        self.llm_client = LLMClient(
            model=model
        )
        
        # 设置JSON输出解析器
        self.json_parser = JsonOutputParser()
        
        # 构建提示词模板，改进详细情节点要求
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """你是一位资深网文剧情策划，擅长根据当前剧情和长远目标策划下一章的详细大纲。
            请根据提供的信息，生成下一章的大纲。
            
            要求：
            1. 输出必须是完整的JSON格式，包含以下字段：
               - chapter_title: 具有网文吸引力的章节标题
               - core_conflict: 本章核心冲突/事件
               - detailed_points: 详细情节点，必须是一个包含4个字符串的列表，每个字符串对应一个部分：
                   ["开头铺垫的详细内容", "发展阶段的详细内容", "高潮部分的详细内容", "结尾悬念的详细内容"]
            2. 每个情节点都必须详细描述，不能留空
            3. 开头铺垫：描述场景、人物状态、环境等
            4. 发展：描述冲突的发展、人物的行动、事件的推进
            5. 高潮：描述核心冲突的爆发、关键转折点
            6. 结尾悬念：留下钩子，吸引读者继续阅读
            7. 只生成大纲，不要生成正文
            8. 大纲要符合网文写作规律，有吸引力和悬念
            9. 要考虑角色状态的变化
            10. 要与全局主线保持一致
            11. 输出格式必须正确，确保可以被Python的json.loads()解析
            12. 只返回JSON，不要包含任何其他文本
            
            格式要求：
            {format_instructions}
            
            全局主线：
            {global_context}
            
            最近一章摘要：
            {recent_summary}
            
            当前角色状态：
            {character_state}
            
            请生成下一章的详细大纲，确保每个情节点都有详细内容："""),
        ])
    
    def get_latest_summary(self, summaries_dir: str) -> str:
        """
        获取最近一章的摘要
        
        Args:
            summaries_dir: 摘要文件存放目录
            
        Returns:
            最近一章的摘要内容
        """
        # 获取所有摘要文件
        summary_files = glob.glob(os.path.join(summaries_dir, "*.txt"))
        if not summary_files:
            return "这是故事的开始，还没有任何章节摘要。"
        
        # 按修改时间排序，获取最新的摘要文件
        latest_file = max(summary_files, key=os.path.getmtime)
        
        # 读取摘要内容
        with open(latest_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    
    def generate_next_chapter_proposal(self, recent_summary: str, global_context: str, character_state: Dict[str, Any], max_tokens: Optional[int] = None, temperature: Optional[float] = 0.7) -> Dict[str, Any]:
        """
        生成下一章大纲提案
        
        Args:
            recent_summary: 最近一章的摘要
            global_context: 全局主线内容
            character_state: 当前角色状态
            max_tokens: 生成的最大token数（可选）
            temperature: 生成温度，控制创意程度（可选，默认0.7）
            
        Returns:
            包含下一章大纲的字典
        """
        try:
            # 将角色状态转换为字符串
            character_state_str = json.dumps(character_state, ensure_ascii=False, indent=2)
            
            # 构建完整提示词
            prompt = self.prompt_template.format(
                format_instructions=self.json_parser.get_format_instructions(),
                global_context=global_context,
                recent_summary=recent_summary,
                character_state=character_state_str
            )
            
            # 调用LLM生成大纲，使用传入的参数
            response_text, usage_info = self.llm_client.generate(
                system_prompt="",
                user_prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False
            )
            
            # 打印原始返回内容，用于调试
            print("\n=== LLM原始返回内容 ===")
            print(response_text)
            print("=== 原始返回结束 ===\n")
            
            # 清理并解析响应
            if response_text.strip().startswith("```json"):
                response_text = response_text.strip().replace("```json", "").replace("```", "").strip()
            
            try:
                # 使用解析器解析
                outline = self.json_parser.parse(response_text)
                
                return {
                    "outline": outline,
                    "raw_response": response_text,
                    "error": None
                }
            except Exception as e:
                # 解析失败时，返回原始响应和错误信息
                print(f"解析失败，原始响应：{response_text}")
                return {
                    "outline": {},
                    "raw_response": response_text,
                    "error": f"解析失败：{str(e)}"
                }
            
        except Exception as e:
            return {
                "outline": {},
                "error": f"生成大纲失败：{str(e)}"
            }
