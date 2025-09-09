#!/usr/bin/env python3
"""
BM25增强功能测试脚本

这个脚本测试新添加的BM25功能：
1. 标题和正文权重分配
2. 停用词过滤
"""

import asyncio
from dotenv import dotenv_values
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike
from pipeline.ingestion import read_data, build_bm25_index, load_bm25_index
from pipeline.rag import BM25Retriever

async def test_bm25_enhanced():
    """测试BM25增强功能"""
    
    # 加载配置
    config = dotenv_values(".env")
    
    # 构建或加载BM25索引
    print("正在构建/加载BM25索引...")
    bm25_docs, bm25_metadata = load_bm25_index("bm25_index.json")
    if bm25_docs is None:
        data = read_data(config["data_dir"])
        bm25_docs, bm25_metadata = build_bm25_index(data, "bm25_index.json")
        print(f"构建了BM25索引，包含 {len(bm25_docs)} 个文档")
    else:
        print(f"加载了BM25索引，包含 {len(bm25_docs)} 个文档")
    
    # 测试不同的配置
    test_configs = [
        {
            "name": "默认配置",
            "title_weight": 2.0,
            "content_weight": 1.0,
            "stopwords_file": None
        },
        {
            "name": "高标题权重",
            "title_weight": 3.0,
            "content_weight": 1.0,
            "stopwords_file": None
        },
        {
            "name": "使用停用词",
            "title_weight": 2.0,
            "content_weight": 1.0,
            "stopwords_file": "stopwords.txt"
        },
        {
            "name": "高权重+停用词",
            "title_weight": 3.0,
            "content_weight": 1.0,
            "stopwords_file": "stopwords.txt"
        }
    ]
    
    test_queries = [
        "网络设备配置",
        "系统故障",
        "设备维护"
    ]
    
    for config in test_configs:
        print(f"\n=== 测试配置: {config['name']} ===")
        print(f"标题权重: {config['title_weight']}")
        print(f"正文权重: {config['content_weight']}")
        print(f"停用词文件: {config['stopwords_file']}")
        
        # 初始化BM25检索器
        bm25_retriever = BM25Retriever(
            documents=bm25_docs,
            metadata_list=bm25_metadata,
            similarity_top_k=3,
            title_weight=config['title_weight'],
            content_weight=config['content_weight'],
            stopwords_file=config['stopwords_file']
        )
        
        for query in test_queries:
            print(f"\n--- 查询: '{query}' ---")
            results = bm25_retriever._retrieve(query)
            
            for i, result in enumerate(results):
                title = result.metadata.get('document_title', 'Unknown')
                file_path = result.metadata.get('file_path', 'Unknown')
                print(f"  {i+1}. 分数: {result.score:.3f}")
                print(f"     标题: {title}")
                print(f"     路径: {file_path}")
                
                # 检查标题中是否包含查询词
                query_in_title = any(word in title for word in query.split())
                if query_in_title:
                    print(f"     * 查询词出现在标题中")
    
    # 测试停用词过滤效果
    print(f"\n=== 停用词过滤测试 ===")
    
    # 创建包含停用词的测试查询
    test_queries_with_stopwords = [
        "如何配置网络设备",  # 包含停用词"如何"
        "系统故障的排查方法",  # 包含停用词"的"
        "进行设备维护工作"   # 包含停用词"进行"
    ]
    
    bm25_retriever_with_stopwords = BM25Retriever(
        documents=bm25_docs,
        metadata_list=bm25_metadata,
        similarity_top_k=3,
        stopwords_file="stopwords.txt"
    )
    
    bm25_retriever_without_stopwords = BM25Retriever(
        documents=bm25_docs,
        metadata_list=bm25_metadata,
        similarity_top_k=3,
        stopwords_file=None
    )
    
    for query in test_queries_with_stopwords:
        print(f"\n--- 查询: '{query}' ---")
        
        print("使用停用词过滤:")
        results_with = bm25_retriever_with_stopwords._retrieve(query)
        for i, result in enumerate(results_with):
            print(f"  {i+1}. 分数: {result.score:.3f}")
        
        print("不使用停用词过滤:")
        results_without = bm25_retriever_without_stopwords._retrieve(query)
        for i, result in enumerate(results_without):
            print(f"  {i+1}. 分数: {result.score:.3f}")

if __name__ == "__main__":
    asyncio.run(test_bm25_enhanced())