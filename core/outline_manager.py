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
    
    def __init__(
        self,
        model: str = "gemini-1.5-flash",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None
    ):
        """
        初始化大纲生成器
        
        Args:
            model: 用于生成大纲的LLM模型名称
            api_key: 用于调用LLM的API密钥
            base_url: LLM服务的基础URL
        """
        # 设置HTTP代理，确保能连接到Gemini
        PROXY_URL = "http://127.0.0.1:1087"
        os.environ["http_proxy"] = PROXY_URL
        os.environ["https_proxy"] = PROXY_URL
        os.environ["all_proxy"] = PROXY_URL
        
        # 初始化LLM客户端
        self.llm_client = LLMClient(
            model=model,
            api_key=api_key,
            base_url=base_url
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
            
            最近章节摘要（按时间顺序，最多10章）：
            {recent_summary}
            
            当前角色状态：
            {character_state}
            
            请生成下一章的详细大纲，确保每个情节点都有详细内容："""),
        ])
    
    @staticmethod
    def get_recent_summaries(summaries_dir: str, limit: int = 10) -> str:
        """
        获取最近若干章的摘要，按时间顺序拼接
        
        Args:
            summaries_dir: 摘要文件存放目录
            limit: 需要返回的摘要数量
            
        Returns:
            最近多章摘要的拼接文本
        """
        # 获取所有摘要文件（兼容 .md 与 .txt）
        summary_files = []
        for pattern in ("*.md", "*.txt"):
            summary_files.extend(glob.glob(os.path.join(summaries_dir, pattern)))
        if not summary_files:
            return "无"
        
        # 按修改时间倒序，选取最近 limit 个，再按时间顺序排列
        summary_files.sort(key=os.path.getmtime, reverse=True)
        selected_files = list(reversed(summary_files[:limit]))
        
        summaries = []
        for idx, summary_file in enumerate(selected_files, start=1):
            title = os.path.splitext(os.path.basename(summary_file))[0]
            with open(summary_file, "r", encoding="utf-8") as f:
                content = f.read().strip()
            summaries.append(f"### {idx}. {title}\n{content}")
        
        return "\n\n---\n\n".join(summaries) if summaries else "无"
    
    def generate_next_chapter_proposal(self, recent_summaries: str, global_context: str, character_state: Dict[str, Any], max_tokens: Optional[int] = None, temperature: Optional[float] = 0.7) -> Dict[str, Any]:
        """
        生成下一章大纲提案
        
        Args:
            recent_summaries: 最近多章的摘要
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
                recent_summary=recent_summaries,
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
