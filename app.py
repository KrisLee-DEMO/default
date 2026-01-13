import os
from typing import Optional

# --- 强制代理配置 (v2rayN HTTP端口) ---
# 解决 Google API 地理位置报错和连接问题
PROXY_URL = "http://127.0.0.1:1087"

os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
os.environ["all_proxy"] = PROXY_URL

print(f"🌍 系统代理已强制指向: {PROXY_URL}，请确保 v2rayN 节点已切换至 非HK 地区 (如美国/日本)")
# ------------------------------------

import streamlit as st
import json
from datetime import datetime
from core.rag_manager import RAGManager
from core.context_builder import ContextBuilder
from core.llm_client import LLMClient
from core.state_manager import StateManager
from core.outline_manager import OutlineGenerator
from core.git_handler import GitManager

# 设置页面配置
st.set_page_config(
    page_title="AI小说写作助手",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 初始化核心组件
@st.cache_resource

def init_core_components(embeddings_api_key: Optional[str] = None):
    """
    初始化核心组件，使用Streamlit缓存避免重复初始化
    
    设计思路：
    - 使用@st.cache_resource装饰器，确保核心组件只初始化一次
    - 提高应用性能，避免每次刷新页面都重新初始化
    - 确保组件状态在会话中保持一致
    """
    rag_manager = RAGManager(embeddings_api_key=embeddings_api_key)
    context_builder = ContextBuilder(
        config_path=CONFIG_PATH,
        raw_chapters_path=RAW_CHAPTERS_PATH,
        summaries_path=SUMMARIES_PATH,
        rag_manager=rag_manager
    )
    return rag_manager, context_builder

# 获取项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 初始化 Git 管理器
try:
    git_manager = GitManager(repo_path=PROJECT_ROOT)
except Exception as e:
    git_manager = None
    print(f"⚠️ Git 初始化失败：{e}")

# 配置文件路径
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs")
WORLD_SETTING_FILE = os.path.join(CONFIG_PATH, "world_setting.md")
CHARACTERS_FILE = os.path.join(CONFIG_PATH, "characters.json")

# 数据文件路径
DATA_PATH = os.path.join(PROJECT_ROOT, "data")
RAW_CHAPTERS_PATH = os.path.join(DATA_PATH, "raw_chapters")
SUMMARIES_PATH = os.path.join(DATA_PATH, "summaries")

# 确保目录存在
os.makedirs(RAW_CHAPTERS_PATH, exist_ok=True)
os.makedirs(SUMMARIES_PATH, exist_ok=True)
os.makedirs(CONFIG_PATH, exist_ok=True)

# 侧边栏配置
st.sidebar.title("AI小说写作助手")
st.sidebar.divider()

# 1. 系统设置
st.sidebar.subheader("系统设置")

# API Key配置
# 注意：Gemini模型已内置API密钥，其他模型需要输入API密钥
api_key = st.sidebar.text_input(
    "API Key",
    type="password",
    placeholder="Gemini模型已内置密钥，其他模型请输入",
    help="用于调用LLM模型的API密钥（Gemini模型已内置）"
)

# Embeddings API Key配置
# 用于调用v1/embeddings接口的API密钥
embeddings_api_key = st.sidebar.text_input(
    "Embeddings API Key",
    type="password",
    placeholder="用于调用v1/embeddings接口的API密钥",
    help="用于调用v1/embeddings接口的API密钥（Gemini原生接口）"
)

# 初始化核心组件 - 移到API密钥定义之后
rag_manager, context_builder = init_core_components(embeddings_api_key=embeddings_api_key)

# 初始化会话状态
# 新增会话状态用于自动化状态归档
if 'proposed_new_state' not in st.session_state:
    st.session_state.proposed_new_state = {}
if 'proposed_summary' not in st.session_state:
    st.session_state.proposed_summary = ""
if 'current_json_data' not in st.session_state:
    st.session_state.current_json_data = {}
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'proposed_change_log' not in st.session_state:
    st.session_state.proposed_change_log = []

# 模型选择 - 默认使用gemini-pro
model_options = [
    "gemini-2.5-flash",  # 默认模型改为普通版gemini-pro，免费配额更宽松
    "gemini-3-pro-preview",
    "gemini-2.5-pro",
    "gemini-3-flash-preview",
    "gpt-4-1106-preview",
    "gpt-3.5-turbo-1106",
    "deepseek-chat",
    "deepseek-coder"
]

# 大纲生成模型选择
selected_outline_model = st.sidebar.selectbox(
    "大纲生成模型",
    options=model_options,
    index=0,  # 默认选择第一个选项，即gemini-pro
    help="选择用于生成大纲的LLM模型"
)

# 文章生成模型选择
selected_model = st.sidebar.selectbox(
    "文章生成模型",
    options=model_options,
    index=0,  # 默认选择第一个选项，即gemini-pro
    help="选择用于生成章节内容的LLM模型"
)

# 智能分析状态模型选择
selected_analysis_model = st.sidebar.selectbox(
    "智能分析模型",
    options=model_options,
    index=0,  # 默认选择第一个选项，即gemini-pro
    help="选择用于智能分析状态的LLM模型"
)

# 基础URL配置（可选）
base_url = st.sidebar.text_input(
    "API基础URL",
    placeholder="https://api.openai.com/v1",
    help="可选，用于自定义API服务地址"
)

# 2. 世界观概览
st.sidebar.subheader("世界观概览")

# 显示世界观摘要
if os.path.exists(WORLD_SETTING_FILE):
    with open(WORLD_SETTING_FILE, "r", encoding="utf-8") as f:
        world_setting = f.read()
    
    # 只显示前200字符作为摘要
    if len(world_setting) > 200:
        st.sidebar.write(f"{world_setting[:200]}...")
    else:
        st.sidebar.write(world_setting)
else:
    st.sidebar.write("尚未设置世界观")

# 显示角色数量
if os.path.exists(CHARACTERS_FILE):
    with open(CHARACTERS_FILE, "r", encoding="utf-8") as f:
        characters = json.load(f)
    
    if isinstance(characters, list):
        st.sidebar.write(f"角色数量: {len(characters)}")
    elif isinstance(characters, dict):
        st.sidebar.write(f"角色数量: {len(characters.get('characters', []))}")
else:
    st.sidebar.write("尚未设置角色卡")

# 3. 向量数据库统计
st.sidebar.subheader("数据库统计")

stats = rag_manager.get_vector_store_stats()
st.sidebar.write(f"总片段数: {stats['total_chunks']}")
st.sidebar.write(f"总章节数: {stats['total_documents']}")

# 4. 生成设置
st.sidebar.subheader("生成设置")

# 章节字数设置
max_tokens = st.sidebar.slider(
    "章节字数设置（tokens）",
    min_value=1000,
    max_value=100000,
    value=6000,
    step=500,
    help="控制生成章节的大致字数，1 token约等于1-2个汉字。建议设置3000-5000 tokens生成完整章节"
)

# 生成温度设置
temperature = st.sidebar.slider(
    "生成温度",
    min_value=0.0,
    max_value=2.0,
    value=0.7,
    step=0.1,
    help="控制生成内容的随机性，值越高生成的内容越随机，值越低越保守"
)

# 主界面标签页
tab1, tab2 = st.tabs(["📝 写作模式", "🌍 世界观编辑器"])

# ------------------------
# 1. 写作模式
# ------------------------
with tab1:
    st.title("写作模式")
    
    # AI自动构思下一章大纲功能区
    st.subheader("AI大纲生成器")
    
    # 初始化大纲输入的session_state
    if 'outline_text' not in st.session_state:
        st.session_state.outline_text = ""
    
    # AI自动构思下一章大纲按钮
    if st.button("🧠 AI 自动构思下一章大纲", type="secondary"):
        with st.spinner("正在构思下一章大纲..."):
            # 初始化大纲生成器，使用用户选择的大纲生成模型
            outline_generator = OutlineGenerator(
                model=selected_outline_model,
                api_key=api_key or None,
                base_url=base_url or None
            )
            
            # 读取最近10章的摘要
            recent_summaries_text = OutlineGenerator.get_recent_summaries(SUMMARIES_PATH, limit=10)
            
            # 读取全局主线
            global_plot_file = os.path.join(CONFIG_PATH, "global_plot.md")
            if os.path.exists(global_plot_file):
                with open(global_plot_file, "r", encoding="utf-8") as f:
                    global_context = f.read()
            else:
                global_context = ""
                st.warning("未找到全局主线文件 configs/global_plot.md")
            
            # 读取当前角色状态
            characters_file = os.path.join(CONFIG_PATH, "characters.json")
            if os.path.exists(characters_file):
                with open(characters_file, "r", encoding="utf-8") as f:
                    character_state = json.load(f)
            else:
                character_state = {}
                st.warning("未找到角色状态文件 configs/characters.json")
            
            # 生成下一章大纲，使用侧边栏的生成设置
            result = outline_generator.generate_next_chapter_proposal(
                recent_summaries=recent_summaries_text,
                global_context=global_context,
                character_state=character_state,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            if result["error"]:
                st.error(f"大纲生成失败：{result['error']}")
            else:
                # 格式化大纲内容，添加字段验证
                outline = result["outline"]
                
                # 验证必要字段，添加默认值
                chapter_title = outline.get("chapter_title", "未知章节标题")
                core_conflict = outline.get("core_conflict", "")
                detailed_points = outline.get("detailed_points", ["", "", "", ""])
                
                # 确保detailed_points至少有4个元素
                while len(detailed_points) < 4:
                    detailed_points.append("")
                
                # 格式化大纲
                formatted_outline = f"# {chapter_title}\n\n"
                
                if core_conflict:
                    formatted_outline += f"## 本章核心冲突/事件\n{core_conflict}\n\n"
                
                formatted_outline += f"## 详细情节点\n"
                formatted_outline += f"1. 开头铺垫：{detailed_points[0]}\n"
                formatted_outline += f"2. 发展：{detailed_points[1]}\n"
                formatted_outline += f"3. 高潮：{detailed_points[2]}\n"
                formatted_outline += f"4. 结尾悬念：{detailed_points[3]}\n"
                
                # 更新session_state，自动填充到输入框
                st.session_state.outline_text = formatted_outline
                st.success("大纲生成成功！")
    
    # 大纲输入区
    st.subheader("本章大纲")
    outline_text = st.text_area(
        "请输入本章的大纲",
        value=st.session_state.outline_text,
        height=150,
        placeholder="例如：主角在森林中遇到神秘老人，获得了一把古老的剑..."
    )
    
    # 更新session_state
    st.session_state.outline_text = outline_text
    
    # 风格要求
    style_requirements = st.text_input(
        "风格要求（可选）",
        placeholder="例如：保持紧张刺激的节奏，注重环境描写..."
    )
    

    
    # 生成按钮
    col1, col2 = st.columns(2)
    with col1:
        generate_button = st.button("生成章节", type="primary", use_container_width=True)
    
    with col2:
        refresh_context_button = st.button("刷新上下文", use_container_width=True)
    
    # 显示RAG检索到的上下文
    st.subheader("RAG检索结果")
    context_expander = st.expander("查看相关历史情节", expanded=False)
    
    # 初始化上下文
    if 'context' not in st.session_state:
        st.session_state.context = {}
    
    # 刷新上下文
    if refresh_context_button and outline_text:
        with st.spinner("正在检索相关历史情节..."):
            # 构建上下文
            st.session_state.context = context_builder.build_context(
                outline_text=outline_text,
                style_requirements=style_requirements
            )
    
    # 显示上下文
    if st.session_state.context and "system_prompt" in st.session_state.context:
        # 提取相关历史情节部分
        system_prompt = st.session_state.context["system_prompt"]
        relevant_context_start = system_prompt.find("## 相关历史情节")
        recent_summaries_start = system_prompt.find("## 最近章节摘要")
        
        if relevant_context_start != -1:
            relevant_context = system_prompt[relevant_context_start:recent_summaries_start]
            context_expander.markdown(relevant_context)
    
    # 生成章节
    if generate_button and outline_text:
        # 检查API密钥
        if not api_key:
            st.error("请在侧边栏配置API Key")
        else:
            with st.spinner("正在生成章节..."):
                # 构建上下文（如果尚未构建）
                if not st.session_state.context:
                    st.session_state.context = context_builder.build_context(
                        outline_text=outline_text,
                        style_requirements=style_requirements
                    )
                
                # 初始化LLM客户端
                llm_client = LLMClient(
                    api_key=api_key,
                    base_url=base_url if base_url else None,
                    model=selected_model
                )
                
                # 生成章节内容
                st.subheader("生成结果")
                generated_text = ""
                
                # 创建一个空的占位符
                text_placeholder = st.empty()
                
                # 流式生成，添加temperature参数
                response = llm_client.generate(
                    system_prompt=st.session_state.context["system_prompt"],
                    user_prompt=st.session_state.context["user_prompt"],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=True
                )
                
                # 处理返回的元组：(generator, get_usage)
                if isinstance(response, tuple) and len(response) == 2:
                    generator, get_usage_func = response
                    
                    # 流式生成文本
                    generated_text = ""
                    for chunk in generator:
                        generated_text += chunk
                        text_placeholder.markdown(generated_text)
                    
                    # 保存生成的文本到会话状态
                    st.session_state.generated_text = generated_text
                    
                    # 获取并显示token使用信息
                    usage_info = {}
                    try:
                        # 尝试获取usage信息
                        usage_info = get_usage_func()
                    except Exception as e:
                        print(f"获取token使用信息失败: {e}")
                    
                    # 如果没有获取到usage信息，使用非流式生成来获取完整响应和usage
                    if not usage_info:
                        try:
                            # 使用非流式生成获取完整响应和usage信息
                            full_response, usage_info = llm_client.generate(
                                system_prompt=st.session_state.context["system_prompt"],
                                user_prompt=st.session_state.context["user_prompt"],
                                max_tokens=max_tokens,
                                stream=False
                            )
                        except Exception as e:
                            print(f"非流式获取token使用信息失败: {e}")
                else:
                    # 兼容旧版本返回格式
                    generated_text = ""
                    for chunk in response:
                        generated_text += chunk
                        text_placeholder.markdown(generated_text)
                    
                    # 保存生成的文本到会话状态
                    st.session_state.generated_text = generated_text
                    usage_info = {}
                
                # 显示token使用信息和本章字数
                chapter_word_count = len(generated_text)
                if usage_info:
                    st.success(f"✅ 生成完成！")
                    st.info(f"💡 生成统计：")
                    st.info(f"   - 提示词tokens: {usage_info.get('prompt_tokens', 'N/A')}")
                    st.info(f"   - 生成tokens: {usage_info.get('completion_tokens', 'N/A')}")
                    st.info(f"   - 总tokens: {usage_info.get('total_tokens', 'N/A')}")
                    st.info(f"   - 本章字数: {chapter_word_count}")
                else:
                    st.success(f"✅ 生成完成！")
                    st.info(f"💡 生成统计：")
                    st.info(f"   - Token使用情况：无法获取完整的token使用信息")
                    st.info(f"   - 本章字数: {chapter_word_count}")
    
    # 编辑和保存区域
    if 'generated_text' in st.session_state:
        st.subheader("编辑与保存")
        
        # 编辑生成的文本
        edited_text = st.text_area(
            "编辑生成的章节内容",
            value=st.session_state.generated_text,
            height=300
        )
        
        # 章节标题
        chapter_title = st.text_input("章节标题", placeholder="例如：第一章 神秘的森林")
        
        # ------------------------
        # 自动化状态归档功能
        # ------------------------
        
        # 步骤1：智能分析状态按钮
        if not st.session_state.analysis_complete:
            analyze_button = st.button("⚡️ 智能分析状态 (Analyze State)", type="secondary")
            
            if analyze_button:
                with st.spinner("正在分析章节内容，提取状态变更..."):
                    # 加载当前角色状态JSON
                    characters_file = CHARACTERS_FILE
                    with open(characters_file, "r", encoding="utf-8") as f:
                        st.session_state.current_json_data = json.load(f)
                    
                    # 初始化状态管理器，使用用户选择的模型、API密钥和base_url
                    state_manager = StateManager(
                        model=selected_analysis_model,
                        api_key=api_key,
                        base_url=base_url
                    )
                    
                    # 准备最近10章摘要，帮助模型理解长线剧情
                    recent_summaries_text = OutlineGenerator.get_recent_summaries(SUMMARIES_PATH, limit=10)
                    
                    # 分析章节内容，生成更新后的状态
                    result = state_manager.analyze_and_archive(
                        chapter_text=edited_text,
                        current_json_data=st.session_state.current_json_data,
                        recent_summaries=recent_summaries_text
                    )
                    
                    if result["error"]:
                        st.error(f"分析失败：{result['error']}")
                    else:
                        # 保存分析结果到会话状态
                        st.session_state.proposed_new_state = result["new_state"]
                        st.session_state.proposed_summary = result["summary"]
                        st.session_state.proposed_change_log = result.get("change_log", [])
                        st.session_state.analysis_complete = True
                        st.rerun()
        
        # 步骤2：显示状态变更对比，允许用户微调
        if st.session_state.analysis_complete:
            st.markdown("---")
            st.subheader("智能状态分析结果")
            
            # 显示章节摘要
            st.info(f"📝 章节摘要：{st.session_state.proposed_summary}")

            # 显示变更摘要（如有）
            if st.session_state.proposed_change_log:
                with st.expander("查看变更摘要（change_log）", expanded=False):
                    for item in st.session_state.proposed_change_log:
                        st.write(f"- {item}")
            
            # 显示状态变更对比
            st.expander("查看状态变更对比", expanded=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("当前状态")
                st.json(st.session_state.current_json_data)
            
            with col2:
                st.subheader("建议新状态")
                # 允许用户手动微调
                proposed_json_str = json.dumps(st.session_state.proposed_new_state, ensure_ascii=False, indent=2)
                user_edited_json_str = st.text_area(
                    "编辑建议状态（JSON格式）",
                    value=proposed_json_str,
                    height=400
                )
            
            # 步骤3：确认归档按钮
            commit_button = st.button("✅ 确认归档 (Commit & Save)", type="primary")
            
            if commit_button:
                try:
                    # 解析用户编辑后的JSON
                    final_new_state = json.loads(user_edited_json_str)
                    
                    # 生成章节ID
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    chapter_id = f"chapter_{timestamp}"
                    
                    # 保存原始章节
                    if not chapter_title:
                        chapter_title = f"章节_{timestamp}"
                    
                    # 构建完整的章节内容
                    full_chapter_content = f"# {chapter_title}\n\n{edited_text}"
                    
                    # 1. 保存章节文本到文件
                    chapter_file = os.path.join(RAW_CHAPTERS_PATH, f"{timestamp}_{chapter_title}.md")
                    with open(chapter_file, "w", encoding="utf-8") as f:
                        f.write(full_chapter_content)
                    
                    # 2. 保存更新后的角色状态
                    characters_file = CHARACTERS_FILE
                    with open(characters_file, "w", encoding="utf-8") as f:
                        json.dump(final_new_state, f, ensure_ascii=False, indent=2)
                    # 写入后更新上下文，以便后续写作读取最新角色状态
                    context_builder.update_global_settings()
                    
                    # 3. 保存章节摘要
                    summary_file = os.path.join(SUMMARIES_PATH, f"{timestamp}_{chapter_title}_summary.md")
                    with open(summary_file, "w", encoding="utf-8") as f:
                        f.write(st.session_state.proposed_summary)
                    
                    # 4. 添加到向量数据库
                    with st.spinner("正在更新向量数据库..."):
                        rag_manager.add_chapter_to_db(
                            text=edited_text,
                            chapter_id=chapter_id,
                            metadata={
                                "chapter_title": chapter_title,
                                "timestamp": timestamp,
                                "word_count": len(edited_text)
                            }
                        )

                    # 5. Git 版本控制
                    commit_hash = None
                    if git_manager:
                        commit_message = f"feat({chapter_id}): AI 生成初稿 + 状态更新"
                        commit_hash = git_manager.commit_changes(
                            file_paths=[chapter_file, summary_file, characters_file],
                            commit_message=commit_message
                        )
                        if commit_hash:
                            st.toast(f"✅ Git 版本已保存 (Hash: {commit_hash[:7]})")
                    
                    st.success("✅ 章节已归档，状态已更新！")
                    
                    # 6. 清空会话状态，准备写下一章
                    del st.session_state.generated_text
                    del st.session_state.context
                    del st.session_state.proposed_new_state
                    del st.session_state.proposed_summary
                    del st.session_state.proposed_change_log
                    del st.session_state.analysis_complete
                    
                    st.rerun()
                    
                except json.JSONDecodeError as e:
                    st.error(f"❌ JSON格式错误：{str(e)}")
                except Exception as e:
                    st.error(f"❌ 归档失败：{str(e)}")
        
        # 保留原始的保存按钮，作为备用选项
        st.markdown("---")
        st.subheader("备用保存选项")
        old_save_button = st.button("📄 直接保存章节（不更新状态）")
        
        if old_save_button:
            # 生成章节ID
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            chapter_id = f"chapter_{timestamp}"
            
            # 保存原始章节
            if not chapter_title:
                chapter_title = f"章节_{timestamp}"
            
            # 构建完整的章节内容
            full_chapter_content = f"# {chapter_title}\n\n{edited_text}"
            
            # 保存到文件
            chapter_file = os.path.join(RAW_CHAPTERS_PATH, f"{timestamp}_{chapter_title}.md")
            with open(chapter_file, "w", encoding="utf-8") as f:
                f.write(full_chapter_content)
            
            # 生成摘要
            with st.spinner("正在生成章节摘要..."):
                llm_client = LLMClient(
                    api_key=api_key,
                    base_url=base_url if base_url else None,
                    model=selected_model
                )
                
                summary = llm_client.generate_summary(edited_text)
                
                # 保存摘要
                summary_file = os.path.join(SUMMARIES_PATH, f"{timestamp}_{chapter_title}_summary.md")
                with open(summary_file, "w", encoding="utf-8") as f:
                    f.write(summary)
            
            # 添加到向量数据库
            with st.spinner("正在更新向量数据库..."):
                rag_manager.add_chapter_to_db(
                    text=edited_text,
                    chapter_id=chapter_id,
                    metadata={
                        "chapter_title": chapter_title,
                        "timestamp": timestamp,
                        "word_count": len(edited_text)
                    }
                )

            # Git 版本控制（即使未更新状态，也记录正文与摘要）
            characters_file = CHARACTERS_FILE
            commit_hash = None
            if git_manager:
                commit_message = f"feat({chapter_id}): AI 生成初稿"
                commit_hash = git_manager.commit_changes(
                    file_paths=[chapter_file, summary_file, characters_file],
                    commit_message=commit_message
                )
                if commit_hash:
                    st.toast(f"✅ Git 版本已保存 (Hash: {commit_hash[:7]})")
            
            st.success(f"章节已成功保存！\n\n文件路径: {chapter_file}\n摘要路径: {summary_file}")
            
            # 清空会话状态
            del st.session_state.generated_text
            del st.session_state.context

# ------------------------
# 2. 世界观编辑器
# ------------------------
with tab2:
    st.title("世界观编辑器")
    
    # 编辑器选项卡
    editor_tab1, editor_tab2 = st.tabs(["🌎 世界观设定", "👥 角色卡"])
    
    # ------------------------
    # 2.1 世界观设定编辑器
    # ------------------------
    with editor_tab1:
        st.subheader("世界观设定")
        
        # 读取现有世界观设定
        world_setting_content = ""
        if os.path.exists(WORLD_SETTING_FILE):
            with open(WORLD_SETTING_FILE, "r", encoding="utf-8") as f:
                world_setting_content = f.read()
        
        # 编辑器
        edited_world_setting = st.text_area(
            "编辑世界观设定",
            value=world_setting_content,
            height=400
        )
        
        # 保存按钮
        if st.button("保存世界观设定", type="primary"):
            with open(WORLD_SETTING_FILE, "w", encoding="utf-8") as f:
                f.write(edited_world_setting)
            
            # 更新上下文构建器的全局设定
            context_builder.update_global_settings()
            
            st.success("世界观设定已成功保存！")
    
    # ------------------------
    # 2.2 角色卡编辑器
    # ------------------------
    with editor_tab2:
        st.subheader("角色卡")
        
        # 读取现有角色卡
        characters_content = ""
        if os.path.exists(CHARACTERS_FILE):
            with open(CHARACTERS_FILE, "r", encoding="utf-8") as f:
                characters_data = json.load(f)
                characters_content = json.dumps(characters_data, ensure_ascii=False, indent=2)
        else:
            # 默认角色卡模板
            characters_content = json.dumps({
                "characters": [
                    {
                        "name": "主角",
                        "age": 20,
                        "personality": "勇敢、正直",
                        "appearance": "身高180cm，黑发",
                        "background": "普通家庭出身",
                        "skills": ["剑术", "魔法"]
                    }
                ]
            }, ensure_ascii=False, indent=2)
        
        # 编辑器
        edited_characters = st.text_area(
            "编辑角色卡（JSON格式）",
            value=characters_content,
            height=400
        )
        
        # 验证JSON格式
        is_valid_json = True
        try:
            json.loads(edited_characters)
        except json.JSONDecodeError as e:
            is_valid_json = False
            st.error(f"JSON格式错误: {e}")
        
        # 保存按钮
        if is_valid_json and st.button("保存角色卡", type="primary"):
            with open(CHARACTERS_FILE, "w", encoding="utf-8") as f:
                f.write(edited_characters)
            
            # 更新上下文构建器的全局设定
            context_builder.update_global_settings()
            
            st.success("角色卡已成功保存！")

# 页脚
st.markdown("""
---

**AI小说写作助手** - 基于LangChain + ChromaDB + Streamlit构建

提示：
1. 首次使用请在侧边栏配置API Key
2. 建议先在世界观编辑器中设置基础设定
3. 生成章节前可以先刷新上下文查看相关历史情节
4. 生成的章节会自动保存到本地文件并更新向量数据库
""", unsafe_allow_html=True)
