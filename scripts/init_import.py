#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
初始化导入脚本
用于将已有的小说文本导入到系统中，完成章节切分、摘要生成和向量嵌入
"""

import os

# --- 强制代理配置 (v2rayN HTTP端口) ---
# 解决 Google API 地理位置报错和连接问题
PROXY_URL = "http://127.0.0.1:1087"

os.environ["http_proxy"] = PROXY_URL
os.environ["https_proxy"] = PROXY_URL
os.environ["all_proxy"] = PROXY_URL

print(f"🌍 系统代理已强制指向: {PROXY_URL}，请确保 v2rayN 节点已切换至 非HK 地区 (如美国/日本)")
# ------------------------------------

import re
import sys
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.llm_client import LLMClient
from core.rag_manager import RAGManager

# 配置参数
DRAFT_FILE = "my_current_draft.txt"  # 输入文件
RAW_CHAPTERS_DIR = os.path.join("data", "raw_chapters")  # 原始章节保存目录
SUMMARIES_DIR = os.path.join("data", "summaries")  # 摘要保存目录
MAX_SUMMARY_LENGTH = 200  # 摘要最大长度
ENCODING = "utf-8"  # 文件编码

# 确保目录存在
os.makedirs(RAW_CHAPTERS_DIR, exist_ok=True)
os.makedirs(SUMMARIES_DIR, exist_ok=True)


def split_chapters(text: str) -> list:
    """
    智能切分章节
    
    Args:
        text: 完整的小说文本
        
    Returns:
        切分后的章节列表，每个元素是(章节标题, 章节内容)的元组
    """
    # 使用正则表达式识别章节标题
    # 支持中文格式："第x章" 或 "第x章 标题"
    # 支持英文格式："Chapter X" 或 "Chapter X: Title"
    chapter_pattern = r"(?i)(第\d+章|Chapter \d+)[：:]?\s*(.*?)"  
    
    # 查找所有章节标题及其位置
    matches = list(re.finditer(chapter_pattern, text))
    
    chapters = []
    
    # 如果没有找到章节标题，将整个文本作为第一章
    if not matches:
        chapters.append(("第1章", text))
        return chapters
    
    # 切分章节
    for i, match in enumerate(matches):
        chapter_title = match.group(0).strip()
        start_pos = match.end()
        
        # 确定章节结束位置
        if i < len(matches) - 1:
            end_pos = matches[i + 1].start()
        else:
            end_pos = len(text)
        
        # 提取章节内容
        chapter_content = text[start_pos:end_pos].strip()
        
        # 添加到章节列表
        chapters.append((chapter_title, chapter_content))
    
    return chapters


def save_chapter(chapter_num: int, chapter_title: str, chapter_content: str) -> str:
    """
    保存章节到文件
    
    Args:
        chapter_num: 章节编号
        chapter_title: 章节标题
        chapter_content: 章节内容
        
    Returns:
        保存的文件路径
    """
    # 生成文件名：chap_001.md
    filename = f"chap_{chapter_num:03d}.md"
    file_path = os.path.join(RAW_CHAPTERS_DIR, filename)
    
    # 构建完整的章节内容（带标题）
    full_content = f"# {chapter_title}\n\n{chapter_content}"
    
    # 保存文件
    with open(file_path, "w", encoding=ENCODING) as f:
        f.write(full_content)
    
    return file_path


def generate_summary(llm_client: LLMClient, text: str) -> str:
    """
    生成章节摘要
    
    Args:
        llm_client: LLM客户端实例
        text: 章节内容
        
    Returns:
        生成的摘要
    """
    return llm_client.generate_summary(
        text=text,
        max_summary_length=MAX_SUMMARY_LENGTH,
        temperature=0.3
    )


def save_summary(chapter_num: int, summary: str) -> str:
    """
    保存摘要到文件
    
    Args:
        chapter_num: 章节编号
        summary: 章节摘要
        
    Returns:
        保存的文件路径
    """
    # 生成文件名：chap_001_summary.txt
    filename = f"chap_{chapter_num:03d}_summary.txt"
    file_path = os.path.join(SUMMARIES_DIR, filename)
    
    # 保存文件
    with open(file_path, "w", encoding=ENCODING) as f:
        f.write(summary)
    
    return file_path


def print_config_templates():
    """
    打印配置文件模板
    """
    print("\n" + "="*60)
    print("配置文件模板")
    print("="*60)
    
    # characters.json 模板
    print("\n1. characters.json 模板：")
    print("="*40)
    characters_template = '''{
  "characters": [
    {
      "name": "角色名",
      "age": 年龄,
      "race": "种族",
      "gender": "性别",
      "personality": "性格描述",
      "appearance": "外貌描述",
      "background": "背景故事",
      "skills": [
        "技能1",
        "技能2"
      ],
      "equipment": [
        "装备1",
        "装备2"
      ],
      "relationships": [
        {
          "name": "关联角色名",
          "type": "关系类型（如：恋人、朋友、敌人）",
          "description": "关系描述"
        }
      ],
      "goals": [
        "目标1",
        "目标2"
      ]
    }
  ]
}'''
    print(characters_template)
    
    # world_settings.md 模板
    print("\n2. world_settings.md 模板：")
    print("="*40)
    world_settings_template = '''# 世界观名称

## 世界背景
简要描述世界的起源、历史和现状

## 魔法系统（如果有）
描述世界中的魔法规则、分类和来源

## 主要势力
列出世界中的主要势力、组织或国家

## 地理环境
描述世界的地理特征、主要大陆、城市等

## 主要种族
描述世界中的主要种族及其特点

## 历史事件
列出影响世界发展的重要历史事件

## 世界观规则
列出世界中的基本规则和设定
'''
    print(world_settings_template)


def main():
    """
    主函数
    """
    print("开始初始化导入...")
    
    # 1. 读取输入文件
    print(f"\n1. 读取文件: {DRAFT_FILE}")
    if not os.path.exists(DRAFT_FILE):
        print(f"错误：文件 {DRAFT_FILE} 不存在！")
        print(f"请将您的小说文本保存为 {DRAFT_FILE} 并放在项目根目录下")
        return
    
    with open(DRAFT_FILE, "r", encoding=ENCODING) as f:
        text = f.read()
    
    print(f"   读取成功，共 {len(text)} 字符")
    
    # 2. 切分章节
    print("\n2. 切分章节...")
    chapters = split_chapters(text)
    print(f"   成功切分 {len(chapters)} 个章节")
    
    # 3. 初始化LLM客户端
    print("\n3. 初始化LLM客户端...")
    try:
        llm_client = LLMClient()
        print("   LLM客户端初始化成功")
    except Exception as e:
        print(f"   错误：LLM客户端初始化失败 - {e}")
        print("   请确保已设置OPENAI_API_KEY环境变量")
        return
    
    # 4. 初始化RAG管理器
    print("\n4. 初始化RAG管理器...")
    rag_manager = RAGManager()
    print("   RAG管理器初始化成功")
    
    # 5. 处理每个章节
    for i, (chapter_title, chapter_content) in enumerate(chapters, 1):
        chapter_num = i
        
        print(f"\n5. 处理第 {chapter_num} 章: {chapter_title}")
        
        # 保存章节
        print(f"   a. 保存章节...")
        chapter_file = save_chapter(chapter_num, chapter_title, chapter_content)
        print(f"      保存成功: {chapter_file}")
        
        # 生成摘要
        print(f"   b. 生成摘要...")
        summary = generate_summary(llm_client, chapter_content)
        print(f"      摘要生成成功，共 {len(summary)} 字符")
        
        # 保存摘要
        summary_file = save_summary(chapter_num, summary)
        print(f"      摘要保存成功: {summary_file}")
        
        # 添加到向量数据库
        print(f"   c. 添加到向量数据库...")
        rag_manager.add_chapter_to_db(
            text=chapter_content,
            chapter_id=f"chapter_{chapter_num:03d}",
            metadata={
                "chapter_title": chapter_title,
                "chapter_num": chapter_num,
                "word_count": len(chapter_content),
                "timestamp": datetime.now().isoformat()
            }
        )
        print(f"      添加成功")
    
    # 6. 打印配置文件模板
    print_config_templates()
    
    print("\n" + "="*60)
    print("初始化导入完成！")
    print("="*60)
    print("\n接下来您需要：")
    print("1. 根据上述模板，在 configs/ 目录下创建 characters.json 和 world_settings.md")
    print("2. 填写您的角色设定和世界观设定")
    print("3. 运行 streamlit run app.py 开始使用AI小说写作助手")


if __name__ == "__main__":
    main()
