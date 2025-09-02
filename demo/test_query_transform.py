#!/usr/bin/env python3
"""
测试query_transform模块的脚本
"""

import asyncio
from dotenv import dotenv_values
from llama_index.llms.openai_like import OpenAILike
from custom.query_transform import QueryTransformer, MultiQueryTransformer


async def test_query_transform():
    """测试query转换功能"""
    config = dotenv_values(".env")
    
    # 初始化LLM
    llm = OpenAILike(
        model=config["llm_model"], 
        api_base=config["api_base_url"],
        api_key=config["api_key"],
        is_chat_model=True,
    )
    
    # 初始化转换器
    query_transformer = QueryTransformer(llm)
    multi_query_transformer = MultiQueryTransformer(llm)
    
    # 测试query
    test_query = "如何查询指定用户详单？"
    
    print(f"原始query: {test_query}")
    print("\n" + "="*50)
    
    # 测试HyDE策略
    print("测试HyDE策略:")
    hyde_query = await query_transformer.hyde_transform(test_query)
    print(f"HyDE转换结果: {hyde_query}")
    print("\n" + "-"*30)
    
    # 测试rewrite策略
    print("测试rewrite策略:")
    rewrite_query = await query_transformer.rewrite_query(test_query)
    print(f"rewrite转换结果: {rewrite_query}")
    print("\n" + "-"*30)
    
    # 测试expand策略
    print("测试expand策略:")
    expand_query = await query_transformer.expand_query(test_query)
    print(f"expand转换结果: {expand_query}")
    print("\n" + "-"*30)
    
    # 测试多query生成
    print("测试多query生成:")
    multi_queries = await multi_query_transformer.generate_queries(test_query, num_queries=3)
    for i, query in enumerate(multi_queries, 1):
        print(f"Query {i}: {query}")


if __name__ == "__main__":
    asyncio.run(test_query_transform())