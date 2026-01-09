from typing import Optional
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

class RAGManager:
    """
    RAG管理器，负责处理向量数据库的操作
    核心功能：
    1. 将章节文本切片并存入ChromaDB
    2. 根据大纲查询相关历史情节
    
    设计思路：
    - 使用ChromaDB实现本地持久化向量存储，避免依赖外部服务
    - 采用文本切片策略，将长文本分割成小块，提高检索精度
    - 结合Google Generative AI Embeddings生成高质量向量表示
    - 支持相似性搜索，为新章节生成提供相关历史上下文
    """

    def __init__(self, db_path: str = "./data/world_db", embeddings_api_key: Optional[str] = None):
        """
        初始化RAG管理器
        
        Args:
            db_path: ChromaDB存储路径
            embeddings_api_key: 用于调用v1/embeddings接口的API密钥
        """
        # 确保数据库路径存在
        os.makedirs(db_path, exist_ok=True)
        
        # 获取嵌入模型 - 使用Google Generative AI Embeddings，直接调用Gemini原生接口
        # v1/embeddings接口使用Gemini原生，其他接口继续使用第三方转发站
        # 优先使用传入的API密钥，其次从环境变量获取
        embed_api_key = embeddings_api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")
        
        if embed_api_key:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/text-embedding-004",  # 正确的Gemini嵌入模型名称
                google_api_key=embed_api_key,  # 使用传入的API密钥或环境变量
                task_type="retrieval_document"  # 优化用于文档检索
            )
            self.embeddings_api_key_provided = True
        else:
            # 当API密钥为空时，不初始化嵌入模型，而是在使用时才报错
            print("警告：Embeddings API密钥未提供，请在侧边栏配置Embeddings API Key或设置GOOGLE_API_KEY/OPENAI_API_KEY环境变量")
            self.embeddings = None
            self.embeddings_api_key_provided = False
        
        # 初始化文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", "", "。", "！", "？"]
        )
        
        # 初始化ChromaDB
        # 即使没有embeddings，也初始化ChromaDB，使用默认的嵌入函数
        # 这样应用程序可以启动，只是在需要嵌入时才会报错
        self.vector_store = Chroma(
            persist_directory=db_path,
            embedding_function=self.embeddings,  # 如果为None，Chroma会使用默认的嵌入函数
            collection_name="novel_chapters"
        )
    
    def add_chapter_to_db(self, text: str, chapter_id: str, metadata: dict = None) -> None:
        """
        将章节文本添加到向量数据库
        
        Args:
            text: 章节正文内容
            chapter_id: 章节ID，格式建议：chapter_xxx
            metadata: 章节元数据，如chapter_num, title等
        
        设计思路：
        1. 将长文本分割成小块，每个块独立嵌入
        2. 为每个块添加元数据，便于后续检索和过滤
        3. 存储到向量数据库，供后续相似性搜索使用
        """
        # 检查embeddings是否可用
        if not self.embeddings_api_key_provided:
            print("警告：Embeddings API密钥未提供，无法添加章节到向量数据库")
            return
        
        # 设置默认元数据
        if metadata is None:
            metadata = {}
        metadata["chapter_id"] = chapter_id
        
        # 分割文本成小块
        # 关键设计：通过文本切片，将长章节分割成多个语义完整的小块
        # 解决问题：长文本直接嵌入会导致信息压缩过度，影响检索准确性
        chunks = self.text_splitter.split_text(text)
        
        # 为每个块生成唯一ID
        chunk_ids = [f"{chapter_id}_chunk_{i}" for i in range(len(chunks))]
        
        # 为每个块添加元数据
        chunk_metadata = [
            {**metadata, "chunk_index": i, "total_chunks": len(chunks)}
            for i in range(len(chunks))
        ]
        
        # 将所有块添加到向量数据库
        # 设计原因：批量添加提高效率，减少数据库操作次数
        self.vector_store.add_texts(
            texts=chunks,
            metadatas=chunk_metadata,
            ids=chunk_ids
        )
        
        # 持久化数据库
        self.vector_store.persist()
    
    def query_relevant_context(self, outline_text: str, k: int = 5) -> str:
        """
        根据章节大纲查询相关历史上下文
        
        Args:
            outline_text: 本章大纲文本
            k: 返回的相关片段数量
            
        Returns:
            拼接后的相关上下文文本
            
        设计思路：
        1. 将大纲作为查询向量
        2. 在向量数据库中搜索最相似的k个文本块
        3. 拼接这些文本块，作为生成新章节的相关背景
        4. 解决问题：为LLM提供相关历史信息，避免上下文丢失
        """
        # 检查embeddings是否可用
        if not self.embeddings_api_key_provided:
            print("警告：Embeddings API密钥未提供，无法查询相关上下文")
            return ""  # 返回空字符串，让后续处理能够继续
        
        # 执行相似性搜索
        # 设计原因：通过向量相似性匹配，找到与当前大纲最相关的历史情节
        relevant_chunks = self.vector_store.similarity_search(
            query=outline_text,
            k=k
        )
        
        # 拼接相关片段
        # 设计原因：将多个相关片段组合成连贯的上下文，便于LLM理解
        context = "\n\n---\n\n".join([chunk.page_content for chunk in relevant_chunks])
        
        return context
    
    def get_vector_store_stats(self) -> dict:
        """
        获取向量数据库统计信息
        
        Returns:
            数据库统计信息字典
        """
        # 获取集合
        collection = self.vector_store.get()
        
        return {
            "total_chunks": len(collection["ids"]),
            "total_documents": len(set([meta["chapter_id"] for meta in collection["metadatas"]])) if collection["metadatas"] else 0
        }
