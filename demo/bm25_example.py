#!/usr/bin/env python3
"""
BM25检索使用示例

这个脚本演示了如何使用BM25检索作为向量检索的补充
"""

import asyncio
from dotenv import dotenv_values
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.openai_like import OpenAILike
from pipeline.ingestion import read_data, build_bm25_index, load_bm25_index
from pipeline.rag import BM25Retriever, QdrantRetriever, HybridRetriever
from pipeline.rag import generation_with_knowledge_retrieval
from pipeline.ingestion import build_vector_store

async def bm25_demo():
    """演示BM25检索功能"""
    
    # 加载配置
    config = dotenv_values(".env")
    
    # 初始化模型
    llm = OpenAILike(
        model=config["llm_model"], 
        api_base=config["api_base_url"]+"/v1",
        api_key=config["api_key"],
        is_chat_model=True,
    )
    
    embed_model = OpenAILikeEmbedding(
        model_name=config["embed_model"],
        api_base=config["api_base_url"] + "/v1",
        api_key=config["api_key"],
        is_query_mode=True,
        max_retries=10,
        timeout=60.0,
    )
    
    # 构建或加载BM25索引
    print("正在构建/加载BM25索引...")
    bm25_docs, bm25_metadata = load_bm25_index("bm25_index.json")
    if bm25_docs is None:
        data = read_data(config["data_dir"])
        bm25_docs, bm25_metadata = build_bm25_index(data, "bm25_index.json")
        print(f"构建了BM25索引，包含 {len(bm25_docs)} 个文档")
    else:
        print(f"加载了BM25索引，包含 {len(bm25_docs)} 个文档")
    
    # 初始化BM25检索器
    bm25_retriever = BM25Retriever(
        documents=bm25_docs,
        metadata_list=bm25_metadata,
        similarity_top_k=3
    )
    
    # 初始化向量检索器
    client, vector_store = await build_vector_store(config, reindex=False)
    vector_retriever = QdrantRetriever(vector_store, embed_model, similarity_top_k=3)
    
    # 测试查询
    test_queries = [
        "如何配置网络设备",
        "系统故障排查方法",
        "设备维护流程"
    ]
    
    for query in test_queries:
        print(f"\n=== 查询: {query} ===")
        
        # 1. 单独使用BM25检索
        print("\n1. BM25检索结果:")
        bm25_results = bm25_retriever._retrieve(query)
        for i, result in enumerate(bm25_results):
            print(f"  {i+1}. 分数: {result.score:.3f}")
            print(f"     标题: {result.metadata.get('document_title', 'Unknown')}")
            print(f"     路径: {result.metadata.get('file_path', 'Unknown')}")
        
        # 2. 单独使用向量检索
        print("\n2. 向量检索结果:")
        vector_results = vector_retriever._retrieve(query)
        for i, result in enumerate(vector_results):
            print(f"  {i+1}. 分数: {result.score:.3f}")
            print(f"     标题: {result.metadata.get('document_title', 'Unknown')}")
            print(f"     路径: {result.metadata.get('file_path', 'Unknown')}")
        
        # 3. 使用混合检索
        print("\n3. 混合检索结果:")
        hybrid_retriever = HybridRetriever(
            vector_retriever=vector_retriever,
            bm25_retriever=bm25_retriever,
            alpha=0.5,  # 向量检索权重
            similarity_top_k=4
        )
        hybrid_results = hybrid_retriever._retrieve(query)
        for i, result in enumerate(hybrid_results):
            print(f"  {i+1}. 综合分数: {result.score:.3f}")
            print(f"     标题: {result.metadata.get('document_title', 'Unknown')}")
            print(f"     路径: {result.metadata.get('file_path', 'Unknown')}")
        
        # 4. 使用单独BM25检索生成答案
        print("\n4. 单独BM25检索生成的答案:")
        response, nodes, prompt = await generation_with_knowledge_retrieval(
            query_str=query,
            retriever=vector_retriever,
            llm=llm,
            bm25_retriever=bm25_retriever,
            use_bm25_only=True,
            debug=True
        )
        print(f"答案: {response.text}")
        
        # 5. 使用混合检索生成答案
        print("\n5. 混合检索生成的答案:")
        response, nodes, prompt = await generation_with_knowledge_retrieval(
            query_str=query,
            retriever=vector_retriever,
            llm=llm,
            bm25_retriever=bm25_retriever,
            use_hybrid=True,
            hybrid_alpha=0.5,
            debug=True
        )
        print(f"答案: {response.text}")
        print("-" * 50)

if __name__ == "__main__":
    asyncio.run(bm25_demo())