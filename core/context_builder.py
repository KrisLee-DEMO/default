import os
import json
from typing import Dict, List, Optional
from .rag_manager import RAGManager

class ContextBuilder:
    """
    上下文构建器，负责拼装生成新章节所需的完整上下文
    
    核心功能：
    1. 读取全局设定（世界观、角色卡）
    2. 从RAG获取相关历史情节
    3. 读取最近章节的原文和摘要
    4. 拼装完整的System Prompt和User Prompt
    
    设计思路：
    - 采用模块化设计，便于维护和扩展
    - 支持灵活配置，适应不同类型的小说创作需求
    - 严格按照"无限上下文"逻辑拼装，确保LLM获取足够的背景信息
    - 解决问题：彻底解决LLM在长文本写作中的"遗忘"和"上下文丢失"问题
    """
    
    def __init__(self, 
                 config_path: str = "./configs",
                 raw_chapters_path: str = "./data/raw_chapters",
                 summaries_path: str = "./data/summaries",
                 rag_manager: Optional[RAGManager] = None):
        """
        初始化上下文构建器
        
        Args:
            config_path: 配置文件路径
            raw_chapters_path: 原始章节文件路径
            summaries_path: 摘要文件路径
            rag_manager: RAG管理器实例，如果为None则创建新实例
        """
        # 保存路径配置
        self.config_path = config_path
        self.raw_chapters_path = raw_chapters_path
        self.summaries_path = summaries_path
        
        # 初始化RAG管理器
        self.rag_manager = rag_manager or RAGManager()
        
        # 加载全局设定
        self.global_settings = self._load_global_settings()
    
    def _load_global_settings(self) -> Dict[str, str]:
        """
        加载全局设定，包括世界观和角色卡
        
        Returns:
            包含世界观和角色卡的字典
        
        设计思路：
        - 读取静态配置文件，作为LLM生成的基础框架
        - 支持Markdown和JSON格式，便于人类编辑和机器读取
        - 解决问题：确保LLM始终了解小说的基本设定
        """
        settings = {}
        
        # 读取世界观设定（Markdown格式）
        world_file = os.path.join(self.config_path, "world_setting.md")
        if os.path.exists(world_file):
            with open(world_file, "r", encoding="utf-8") as f:
                settings["world_setting"] = f.read()
        else:
            settings["world_setting"] = ""
        
        # 读取角色卡（JSON格式）
        characters_file = os.path.join(self.config_path, "characters.json")
        if os.path.exists(characters_file):
            with open(characters_file, "r", encoding="utf-8") as f:
                settings["characters"] = json.dumps(json.load(f), ensure_ascii=False)
        else:
            settings["characters"] = "{}"
        
        return settings
    
    def _get_latest_chapters(self, num_chapters: int = 5) -> List[str]:
        """
        获取最近的章节文件路径
        
        Args:
            num_chapters: 要获取的章节数量
            
        Returns:
            章节文件路径列表，按时间倒序排列
        """
        # 获取所有章节文件
        chapter_files = [
            os.path.join(self.raw_chapters_path, f)
            for f in os.listdir(self.raw_chapters_path)
            if f.endswith(".md")
        ]
        
        # 按修改时间倒序排列
        chapter_files.sort(key=os.path.getmtime, reverse=True)
        
        # 返回最近的num_chapters个章节
        return chapter_files[:num_chapters]
    
    def _get_chapter_content(self, chapter_path: str, end_chars: Optional[int] = None) -> str:
        """
        获取章节内容，可选择只返回末尾的部分内容
        
        Args:
            chapter_path: 章节文件路径
            end_chars: 要返回的末尾字符数，如果为None则返回全文
            
        Returns:
            章节内容
        """
        with open(chapter_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        if end_chars:
            return content[-end_chars:]
        return content
    
    def _get_chapter_summary(self, chapter_path: str) -> str:
        """
        获取章节摘要
        
        Args:
            chapter_path: 章节文件路径
            
        Returns:
            章节摘要
        """
        # 生成摘要文件名（兼容 .md/.txt）
        chapter_name = os.path.basename(chapter_path)
        base_name, _ = os.path.splitext(chapter_name)
        candidate_files = [
            os.path.join(self.summaries_path, f"{base_name}_summary.md"),
            os.path.join(self.summaries_path, f"{base_name}_summary.txt"),
        ]
        
        for summary_file in candidate_files:
            if os.path.exists(summary_file):
                with open(summary_file, "r", encoding="utf-8") as f:
                    return f.read()
        return ""
    
    def build_context(self, 
                      outline_text: str, 
                      style_requirements: str = "",
                      num_relevant_chunks: int = 5,
                      recent_chapters: int = 5,
                      last_chapter_chars: int = 2000) -> Dict[str, str]:
        """
        构建完整的生成上下文
        
        Args:
            outline_text: 本章大纲
            style_requirements: 风格要求
            num_relevant_chunks: 从RAG获取的相关片段数量
            recent_chapters: 要包含的最近章节数量
            last_chapter_chars: 上一章末尾要包含的字符数
            
        Returns:
            包含system_prompt和user_prompt的字典
            
        设计思路：
        1. 收集所有必要的上下文信息
        2. 按照逻辑顺序拼装成完整的Prompt
        3. 确保信息的连贯性和相关性
        4. 解决问题：为LLM提供足够的上下文，避免"遗忘"和"上下文丢失"
        """
        # 1. 获取全局设定
        # 设计原因：提供小说的基础框架，确保LLM了解世界观和角色
        world_setting = self.global_settings["world_setting"]
        characters = self.global_settings["characters"]
        
        # 2. 从RAG获取相关历史情节
        # 设计原因：提供与当前大纲相关的历史上下文，确保情节连贯性
        relevant_context = self.rag_manager.query_relevant_context(
            outline_text=outline_text,
            k=num_relevant_chunks
        )
        
        # 3. 获取最近章节的摘要和上一章的末尾内容
        # 设计原因：提供短期记忆，确保LLM了解最近的情节发展
        latest_chapters = self._get_latest_chapters(num_chapters=recent_chapters)
        
        # 收集最近章节的摘要
        recent_summaries = []
        for chapter_path in latest_chapters:
            summary = self._get_chapter_summary(chapter_path)
            if summary:
                recent_summaries.append(summary)
        
        # 获取上一章的末尾内容
        last_chapter_content = ""
        if latest_chapters:
            last_chapter_content = self._get_chapter_content(
                latest_chapters[0],  # 最新的章节排在第一位
                end_chars=last_chapter_chars
            )
        
        # 4. 构建System Prompt
        # 设计原因：提供生成的基本规则和框架
        
        # 准备章节摘要，避免在f-string中使用反斜杠
        summaries_text = "\n\n---\n\n".join(recent_summaries) if recent_summaries else "无"
        
        system_prompt = f"""你是一位专业的小说作家，正在协助用户创作一本长篇小说。请严格按照以下要求进行创作：

# 全局设定
## 世界观
{world_setting}

## 角色卡
{characters}

# 写作规则
1. 严格遵循提供的大纲和风格要求，确保完整呈现大纲中的所有情节要点
2. 保持情节的连贯性和逻辑性，充分展开故事内容
3. 保持角色性格的一致性，详细刻画人物的动作、表情和心理活动
4. 使用生动、流畅的语言，详细描述场景、环境和氛围
5. 确保章节内容完整，不要中途截断，要有明确的开头、发展和结尾
6. 充分利用分配的tokens，生成符合预期长度的章节内容
7. 确保与之前的情节衔接自然
8. 输出格式为纯文本，不要包含任何标记或注释

# 上下文信息
## 相关历史情节
{relevant_context}

## 最近章节摘要
{summaries_text}

## 上一章末尾内容
{last_chapter_content if last_chapter_content else "无"}
"""
        
        # 5. 构建User Prompt
        # 设计原因：提供具体的生成指令和要求
        user_prompt = f"""请根据以下大纲和风格要求，创作完整的本章内容：

# 本章大纲
{outline_text}

# 风格要求
{style_requirements if style_requirements else "保持与前文一致的风格"}

## 创作要求
1. 请充分展开情节，详细描述场景、人物动作、对话和心理活动
2. **确保章节内容完整，绝对不要在情节中途截断**
3. **章节必须有明确的结尾，不能在关键情节或悬念处停止**
4. 充分利用分配的tokens，生成符合预期长度的章节内容
5. 严格遵循大纲中的所有情节要点，不要遗漏任何关键内容
6. 章节结尾要有自然的过渡或总结，为下一章做好铺垫

请开始创作本章内容，确保生成完整的章节：
"""
        
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt
        }
    
    def update_global_settings(self) -> None:
        """
        更新全局设定，重新加载配置文件
        
        设计思路：
        - 支持动态更新配置，无需重启应用
        - 解决问题：允许用户在创作过程中调整世界观和角色设定
        """
        self.global_settings = self._load_global_settings()
