from typing import Dict, Any, Optional
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
import json
import os
from core.llm_client import LLMClient

class StateManager:
    """
    状态管理器，负责分析新生成的章节内容，自动提取剧情摘要，并计算角色属性/背包物品的变更
    """
    
    def __init__(self, model="gemini-2.5-flash", api_key: Optional[str] = None, base_url: Optional[str] = None):
        """
        初始化状态管理器
        - 使用指定的模型
        - 复用现有代理配置（端口1087）
        - 使用固定Temperature=0.0，确保数据提取精准度
        
        Args:
            model: 用于分析状态的LLM模型
            api_key: API密钥
            base_url: API基础URL
        """
        # 确保代理配置生效
        PROXY_URL = "http://127.0.0.1:1087"
        os.environ["http_proxy"] = PROXY_URL
        os.environ["https_proxy"] = PROXY_URL
        os.environ["all_proxy"] = PROXY_URL
        
        # 初始化LLM客户端，使用指定模型、API密钥和base_url
        self.llm_client = LLMClient(
            api_key=api_key,
            base_url=base_url,
            model=model
        )
        
        # 设置JSON输出解析器
        self.json_parser = JsonOutputParser()
        
        # 构建提示词模板，添加格式指令
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """你是一个RPG游戏的数据管理员。请分析最新章节剧情，对比原有状态，输出更新后的完整状态。
            要求：
            1. 严格基于输入的原有状态和新章节内容进行分析
            2. **必须包含**以下字段：
               - **chapter_summary**：200字以内的章节摘要，简洁概括章节主要内容
               - inventory：物品增减情况
               - status：HP/Sanity/Buffs状态
               - location：角色当前位置
               - relations：角色关系变化
            3. 输出必须是完整的JSON格式，包含原有状态的所有字段和更新后的内容
            4. 只返回JSON，不要包含任何其他文本、解释或注释
            5. 保持JSON格式的正确性，确保可以被Python的json.loads()解析
            6. 不要在JSON外添加任何标记，如```json或其他格式标记
            
            输出示例：
            {
                "chapter_summary": "主角在森林中遇到神秘老人，获得了一把古老的剑，同时发现了一个隐藏的洞穴。",
                "inventory": {
                    "items": ["古老的剑", "药水", "地图"],
                    "gold": 100
                },
                "status": {
                    "hp": 100,
                    "sanity": 95,
                    "buffs": ["勇气祝福"]
                },
                "location": "神秘森林",
                "relations": {
                    "朋友": ["小明"],
                    "敌人": ["黑暗巫师"]
                }
            }
            
            格式要求：
            {format_instructions}
            
            原有状态：
            {current_json}
            
            新章节内容：
            {chapter_text}
            
            请输出包含chapter_summary字段的完整JSON，只返回JSON："""),
        ])
    
    def analyze_and_archive(self, chapter_text: str, current_json_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        分析新章节内容，生成更新后的状态
        
        Args:
            chapter_text: 新生成的章节内容
            current_json_data: 当前的角色状态JSON数据
            
        Returns:
            包含更新后的状态和摘要的字典
            格式：{"new_state": Dict, "summary": str, "error": Optional[str]}
        """
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                # 初始化原始响应变量，防止异常时未定义
                raw_response = ""
                
                # 将当前JSON数据转换为字符串
                current_json_str = json.dumps(current_json_data, ensure_ascii=False, indent=2)
                
                # 构建完整提示词，添加格式指令
                prompt = self.prompt_template.format(
                    format_instructions=self.json_parser.get_format_instructions(),
                    current_json=current_json_str,
                    chapter_text=chapter_text
                )
                
                # 调用LLM生成分析结果
                # 使用非流式生成，因为我们需要完整的JSON响应
                response_text, usage_info = self.llm_client.generate(
                    system_prompt="",
                    user_prompt=prompt,
                    temperature=0.0,
                    max_tokens=2000,
                    stream=False
                )
                
                # 保存原始响应文本用于调试
                raw_response = response_text
                
                # 增强的响应文本清理
                response_text = response_text.strip()
                
                # 移除代码块标记
                if response_text.startswith("```json"):
                    response_text = response_text.replace("```json", "").replace("```", "").strip()
                # 处理可能的其他标记
                if response_text.startswith("json"):
                    response_text = response_text[4:].strip()
                
                # 检查是否返回的是JSON格式
                if response_text.startswith("{") and ("chapter_summary" in response_text or "}" in response_text):
                    # 是JSON格式，确保响应文本是完整的JSON对象
                    if not response_text.endswith("}"):
                        # 尝试找到最后一个}的位置
                        last_brace = response_text.rfind("}")
                        if last_brace != -1:
                            response_text = response_text[:last_brace+1]
                        else:
                            # 没有找到}，使用默认JSON结构
                            response_text = "{\"chapter_summary\": \"\", \"inventory\": {}, \"status\": {}, \"location\": \"\", \"relations\": {}}"
                else:
                    # 不是JSON格式，可能是直接返回的摘要文本
                    # 提取纯文本摘要，移除可能的格式标记
                    summary_text = response_text
                    # 移除可能的标题
                    if summary_text.startswith("**摘要：**"):
                        summary_text = summary_text[6:].strip()
                    if summary_text.startswith("摘要："):
                        summary_text = summary_text[3:].strip()
                    # 替换引号，避免JSON解析错误
                    summary_text = summary_text.replace("\"", "'").replace("\n", " ")
                    # 构建JSON结构
                    response_text = f"{{\"chapter_summary\": \"{summary_text}\", \"inventory\": {{}}, \"status\": {{}}, \"location\": \"\", \"relations\": {{}}}}"
                
                # 增强的JSON解析逻辑
                parsed_result = None
                
                # 第一次尝试：直接使用json.loads解析
                try:
                    parsed_result = json.loads(response_text)
                except json.JSONDecodeError:
                    print(f"第一次解析失败，尝试清理响应文本：{response_text}")
                    
                    # 第二次尝试：清理响应文本后再解析
                    try:
                        # 移除所有换行符和多余空格
                        clean_response = response_text.replace('\n', '').strip()
                        # 尝试添加缺失的JSON结构
                        if clean_response.startswith('"chapter_summary"'):
                            # 构建完整的JSON结构
                            clean_response = f'{{{clean_response}, "inventory": {{}}, "status": {{}}, "location": "", "relations": {{}}}}'
                        parsed_result = json.loads(clean_response)
                    except json.JSONDecodeError:
                        print(f"第二次解析失败，尝试使用默认JSON结构")
                        
                        # 第三次尝试：使用LangChain的解析器
                        try:
                            parsed_result = self.json_parser.parse(response_text)
                        except Exception:
                            # 所有解析都失败，使用默认JSON结构
                            print(f"所有解析都失败，使用默认JSON结构")
                            parsed_result = {
                                "chapter_summary": "",
                                "inventory": {},
                                "status": {},
                                "location": "",
                                "relations": {}
                            }
                
                # 验证必要字段存在，添加备用生成机制
                if not parsed_result:
                    # 解析结果为空，使用默认JSON结构
                    parsed_result = {
                        "chapter_summary": "",
                        "inventory": {},
                        "status": {},
                        "location": "",
                        "relations": {}
                    }
                
                # 确保chapter_summary字段存在
                if "chapter_summary" not in parsed_result or not parsed_result["chapter_summary"]:
                    # 尝试自动生成摘要
                    try:
                        # 使用LLM客户端生成摘要
                        summary_response, usage_info = self.llm_client.generate(
                            system_prompt="你是一个专业的小说编辑，请为以下小说章节生成一个简洁的摘要，不超过200字。",
                            user_prompt=chapter_text,
                            temperature=0.3,
                            max_tokens=200,
                            stream=False
                        )
                        parsed_result["chapter_summary"] = summary_response.strip()
                        print(f"自动生成的摘要: {parsed_result['chapter_summary']}")
                    except Exception as e:
                        print(f"自动生成摘要失败: {e}")
                        parsed_result["chapter_summary"] = "本章讲述了角色的主要活动和情节发展。"
                
                # 检查其他必要字段，确保完整性
                required_fields = ["inventory", "status", "location", "relations"]
                for field in required_fields:
                    if field not in parsed_result:
                        parsed_result[field] = {}
                
                # 提取章节摘要
                chapter_summary = parsed_result.pop("chapter_summary")
                
                return {
                    "new_state": parsed_result,
                    "summary": chapter_summary,
                    "error": None
                }
                
            except json.JSONDecodeError as e:
                # JSON解析失败
                retry_count += 1
                if retry_count >= max_retries:
                    return {
                        "new_state": {},
                        "summary": "",
                        "error": f"JSON解析失败：{str(e)}。原始响应：{raw_response[:200]}..."
                    }
                # 短暂延迟后重试
                import time
                time.sleep(1)
            except ValueError as e:
                # 缺少必要字段或格式错误
                retry_count += 1
                if retry_count >= max_retries:
                    return {
                        "new_state": {},
                        "summary": "",
                        "error": f"格式错误：{str(e)}。原始响应：{raw_response[:200]}..."
                    }
                import time
                time.sleep(1)
            except Exception as e:
                # 其他异常
                retry_count += 1
                if retry_count >= max_retries:
                    # 尝试生成默认摘要
                    try:
                        summary_response, usage_info = self.llm_client.generate(
                            system_prompt="你是一个专业的小说编辑，请为以下小说章节生成一个简洁的摘要，不超过200字。",
                            user_prompt=chapter_text,
                            temperature=0.3,
                            max_tokens=200,
                            stream=False
                        )
                        default_summary = summary_response.strip()
                    except:
                        default_summary = "本章讲述了角色的主要活动和情节发展。"
                    
                    return {
                        "new_state": current_json_data,  # 返回原始状态
                        "summary": default_summary,
                        "error": f"分析失败：{str(e)}。原始响应：{raw_response[:200]}..."
                    }
                import time
                time.sleep(1)
        
        # 所有重试都失败
        # 尝试生成默认摘要
        try:
            summary_response, usage_info = self.llm_client.generate(
                system_prompt="你是一个专业的小说编辑，请为以下小说章节生成一个简洁的摘要，不超过200字。",
                user_prompt=chapter_text,
                temperature=0.3,
                max_tokens=200,
                stream=False
            )
            default_summary = summary_response.strip()
        except:
            default_summary = "本章讲述了角色的主要活动和情节发展。"
        
        return {
            "new_state": current_json_data,  # 返回原始状态
            "summary": default_summary,
            "error": f"分析失败：所有重试均失败"
        }
