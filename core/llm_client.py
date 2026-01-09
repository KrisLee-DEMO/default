from typing import Dict, List, Optional, Any, Generator
from openai import OpenAI
import os
from dotenv import load_dotenv

class LLMClient:
    """
    LLM客户端，负责处理与LLM模型的交互
    
    核心功能：
    1. 支持多种OpenAI兼容模型（GPT-4, DeepSeek等）
    2. 支持流式输出和非流式输出
    3. 支持灵活配置模型参数
    4. 提供简单易用的API接口
    
    设计思路：
    - 采用抽象设计，便于扩展支持更多模型
    - 支持环境变量配置，提高安全性
    - 支持流式输出，提升用户体验
    - 解决问题：为系统提供可靠的LLM调用能力，支持实时生成
    """
    
    def __init__(self, 
                 api_key: Optional[str] = None, 
                 base_url: Optional[str] = None,
                 model: str = "gemini-pro"):
        """
        初始化LLM客户端
        
        Args:
            api_key: API密钥，如果为None则从环境变量获取
            base_url: API基础URL，如果为None则使用默认值
            model: 模型名称
        
        设计思路：
        - 支持从环境变量或参数获取配置，提高灵活性
        - 支持不同的API基础URL，便于切换不同的模型服务
        - 支持多种模型类型，包括OpenAI兼容模型和Gemini模型
        - 为Gemini模型设置特定的baseUrl
        """
        # 加载环境变量
        load_dotenv()
        
        # 设置模型
        self.model = model
        
        # 判断模型类型
        self.is_gemini = model.startswith("gemini-")
        
        # 获取API密钥
        if self.is_gemini:
            # 第三方转发站需要使用用户提供的API密钥
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                # 如果没有提供API密钥，抛出明确的错误提示
                raise ValueError("Gemini API密钥未提供，请在侧边栏配置API Key或设置OPENAI_API_KEY环境变量")
        else:
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("API密钥未提供，请设置OPENAI_API_KEY环境变量或直接传入参数")
        
        # 获取基础URL
        if self.is_gemini:
            # 为Gemini模型设置特定的baseUrl，优先使用用户传入的base_url
            # 移除末尾可能存在的模型路径，避免重复
            user_base_url = base_url or "https://api.gptsapi.net"  # 使用用户传入的base_url或默认转发站
            # 清理base_url，移除可能的模型路径后缀
            self.base_url = user_base_url.rstrip('/').split('/v1beta/models')[0] if '/v1beta/models' in user_base_url else user_base_url.rstrip('/')
        else:
            # 其他模型使用传入的baseUrl或环境变量
            self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        
        # 初始化客户端
        # 所有模型统一使用OpenAI SDK，但根据模型类型使用不同的配置
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def generate(self, 
                 system_prompt: str, 
                 user_prompt: str, 
                 temperature: float = 0.7,
                 max_tokens: int = 2000,
                 stream: bool = True) -> Any:
        """
        调用LLM生成文本
        
        Args:
            system_prompt: 系统提示词
            user_prompt: 用户提示词
            temperature: 生成温度，控制随机性
            max_tokens: 最大生成 tokens 数
            stream: 是否启用流式输出
            
        Returns:
            如果stream=True，返回包含生成器和token使用信息的元组 (generator, usage_info)
            如果stream=False，返回包含完整文本和token使用信息的元组 (text, usage_info)
            
        设计思路：
        1. 支持流式和非流式两种输出模式
        2. 提供灵活的参数配置
        3. 适配不同模型的输入格式
        4. 对于Gemini模型，直接调用其generateContent端点
        5. 对于其他模型，使用OpenAI SDK调用chat/completions端点
        6. 返回token使用信息，便于成本控制
        """
        # 添加详细的调试日志
        print(f"\n=== LLM调用调试信息 ===")
        print(f"模型类型: {'Gemini' if self.is_gemini else '其他模型'}")
        print(f"使用模型: {self.model}")
        print(f"调用URL: {self.base_url}")
        print(f"使用Token: {self.api_key[:8]}...{self.api_key[-4:] if len(self.api_key) > 12 else self.api_key}")  # 脱敏显示
        print(f"请求参数: ")
        print(f"  - temperature: {temperature}")
        print(f"  - max_tokens: {max_tokens}")
        print(f"  - stream: {stream}")
        print(f"=== 调试信息结束 ===\n")
        
        # 对于Gemini模型，直接调用generateContent端点
        if self.is_gemini:
            import requests
            
            # 构建Gemini API请求URL
            # 检查base_url是否已经包含模型路径，避免重复
            base_url_clean = self.base_url.rstrip('/')
            if base_url_clean.endswith('/v1beta/models'):
                gemini_url = f"{base_url_clean}/{self.model}:generateContent"
            else:
                # 确保base_url和模型路径之间只有一个/v1beta/models
                base_url_without_model = base_url_clean.split('/v1beta/models')[0] if '/v1beta/models' in base_url_clean else base_url_clean
                gemini_url = f"{base_url_without_model}/v1beta/models/{self.model}:generateContent"
            print(f"\n=== Gemini特定调用信息 ===")
            print(f"实际调用URL: {gemini_url}")
            print(f"=== Gemini调用信息结束 ===\n")
            
            # 构建Gemini API请求体
            # 合并系统提示词和用户提示词
            combined_prompt = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
            
            payload = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": combined_prompt
                            }
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_tokens
                }
            }
            
            # 添加请求头
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key
            }
            
            try:
                # 发送请求
                response = requests.post(gemini_url, json=payload, headers=headers)
                response.raise_for_status()  # 抛出HTTP错误
                
                # 解析响应
                response_json = response.json()
                print(f"\n=== Gemini响应内容 ===")
                print(f"响应状态码: {response.status_code}")
                print(f"响应内容: {response_json}")
                print(f"=== Gemini响应结束 ===\n")
                
                # 提取生成的文本
                generated_text = response_json["candidates"][0]["content"]["parts"][0]["text"]
                
                # 提取token使用信息
                usage_info = {}
                if "usageMetadata" in response_json:
                    usage_metadata = response_json["usageMetadata"]
                    usage_info = {
                        'prompt_tokens': usage_metadata.get('promptTokenCount', 0),
                        'completion_tokens': usage_metadata.get('candidatesTokenCount', 0),
                        'total_tokens': usage_metadata.get('totalTokenCount', 0),
                        'thoughts_tokens': usage_metadata.get('thoughtsTokenCount', 0)  # 添加Gemini特有的thoughts tokens
                    }
                
                # 返回结果（目前仅支持非流式）
                return generated_text, usage_info
            except requests.exceptions.RequestException as e:
                print(f"\n=== Gemini调用错误详情 ===")
                print(f"完整错误: {str(e)}")
                print(f"错误类型: {type(e).__name__}")
                if hasattr(e, 'response') and e.response is not None:
                    print(f"响应状态码: {e.response.status_code}")
                    try:
                        print(f"响应内容: {e.response.json()}")
                    except:
                        print(f"响应内容: {e.response.text}")
                print(f"=== Gemini错误详情结束 ===\n")
                raise
        # 对于其他模型，使用OpenAI SDK调用chat/completions端点
        else:
            # 构建messages - 所有模型统一使用OpenAI格式
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            try:
                # 调用LLM生成 - 所有模型统一使用OpenAI SDK
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=stream
                )
            except Exception as e:
                print(f"\n=== LLM调用错误详情 ===")
                print(f"完整错误: {str(e)}")
                print(f"错误类型: {type(e).__name__}")
                print(f"调用URL: {self.base_url}")
                print(f"使用Token: {self.api_key[:8]}...{self.api_key[-4:] if len(self.api_key) > 12 else self.api_key}")  # 脱敏显示
                print(f"=== 错误详情结束 ===\n")
                raise
            
            if stream:
                # 流式生成时，我们需要收集完整响应才能获取usage信息
                # 但为了保持流式体验，我们返回生成器和一个可调用对象来获取usage
                def get_usage():
                    # 非流式响应才有usage属性，这里需要处理
                    try:
                        # 对于流式响应，usage信息在最后一个chunk中
                        # 但由于我们已经返回了生成器，这里无法直接获取
                        # 我们需要修改_stream_response来收集usage信息
                        return {}
                    except Exception as e:
                        print(f"获取token使用信息失败: {e}")
                        return {}
                
                # 返回生成器和usage获取函数
                return self._stream_response(response), get_usage
            else:
                # 非流式响应，直接返回文本和usage信息
                usage_info = {}
                if hasattr(response, 'usage'):
                    usage_info = {
                        'prompt_tokens': response.usage.prompt_tokens,
                        'completion_tokens': response.usage.completion_tokens,
                        'total_tokens': response.usage.total_tokens
                    }
                return response.choices[0].message.content, usage_info
    
    def _stream_response(self, response: Any) -> Generator[str, None, None]:
        """
        处理流式响应，返回生成器
        
        Args:
            response: 流式响应对象
            
        Yields:
            生成的文本片段
            
        设计思路：
        - 逐块处理流式响应
        - 提取生成的文本片段
        - 以生成器形式返回，便于上层应用处理
        - 所有模型统一使用OpenAI格式的流式响应
        """
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
    
    def generate_summary(self, 
                         text: str, 
                         max_summary_length: int = 200,
                         temperature: float = 0.3) -> str:
        """
        生成文本摘要
        
        Args:
            text: 要摘要的文本
            max_summary_length: 摘要最大长度（字符数）
            temperature: 生成温度
            
        Returns:
            生成的摘要
            
        设计思路：
        - 专门用于生成章节摘要
        - 采用低温度，确保摘要准确
        - 限制摘要长度，便于后续使用
        """
        system_prompt = f"""你是一位专业的小说编辑，请为以下小说章节生成一个简洁的摘要。
要求：
1. 摘要长度不超过{max_summary_length}字符
2. 准确概括章节的主要内容和情节发展
3. 保持客观中立的语气
4. 不要包含任何评价性语言
5. 只输出摘要内容，不要添加任何其他信息
"""
        
        response = self.generate(
            system_prompt=system_prompt,
            user_prompt=text,
            temperature=temperature,
            max_tokens=max_summary_length * 2,  # 预留足够的生成空间
            stream=False
        )
        
        # 返回生成的文本（忽略usage_info，因为摘要生成不需要显示token使用信息）
        return response[0]
    
    def get_available_models(self) -> List[str]:
        """
        获取可用模型列表
        
        Returns:
            可用模型列表
            
        设计思路：
        - 提供获取可用模型的功能
        - 便于前端界面展示和用户选择
        - 支持多种模型类型
        """
        if self.is_gemini:
            # Gemini模型列表
            return [
                "gemini-pro",
                "gemini-pro-vision",
                "gemini-3-pro-preview"
            ]
        else:
            try:
                models = self.client.models.list()
                return [model.id for model in models]
            except Exception as e:
                print(f"获取模型列表失败: {e}")
                # 返回默认模型列表
                return [
                    "gpt-4-1106-preview",
                    "gpt-3.5-turbo-1106",
                    "deepseek-chat",
                    "deepseek-coder",
                    "gemini-pro",
                    "gemini-pro-vision",
                    "gemini-3-pro-preview"
                ]
    
    def set_model(self, model: str) -> None:
        """
        设置当前使用的模型
        
        Args:
            model: 模型名称
            
        设计思路：
        - 支持动态切换模型
        - 便于用户根据需要选择不同模型
        - 支持在不同类型的模型之间切换
        """
        old_is_gemini = self.is_gemini
        self.model = model
        self.is_gemini = model.startswith("gemini-")
        
        # 如果模型类型改变，重新初始化客户端
        if old_is_gemini != self.is_gemini:
            self._reinitialize_client()
    
    def set_api_key(self, api_key: str) -> None:
        """
        设置API密钥
        
        Args:
            api_key: API密钥
            
        设计思路：
        - 支持动态更新API密钥
        - 提高安全性和灵活性
        - 支持不同模型类型的API密钥
        """
        self.api_key = api_key
        # 重新初始化客户端
        self._reinitialize_client()
    
    def set_base_url(self, base_url: str) -> None:
        """
        设置API基础URL
        
        Args:
            base_url: API基础URL
            
        设计思路：
        - 支持动态切换API服务
        - 便于使用不同的模型提供商
        - 所有模型都使用OpenAI SDK，所以设置base_url后需要重新初始化客户端
        """
        self.base_url = base_url
        # 重新初始化客户端（所有模型都需要）
        self._reinitialize_client()
    
    def _reinitialize_client(self) -> None:
        """
        重新初始化客户端
        
        设计思路：
        - 封装客户端初始化逻辑，便于复用
        - 所有模型统一使用OpenAI SDK，包括Gemini模型（通过OpenAI兼容端点）
        """
        # 所有模型统一使用OpenAI SDK初始化
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
