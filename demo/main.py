import asyncio
import json
from re import T

from dotenv import dotenv_values
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai_like import OpenAILike
# from llama_index.llms.openai import OpenAI
from qdrant_client import models
from tqdm.asyncio import tqdm

from pipeline.ingestion import build_pipeline, build_vector_store, read_data
from pipeline.qa import read_jsonl, save_answers
from pipeline.rag import QdrantRetriever, generation_with_knowledge_retrieval
from custom.query_transform import QueryTransformer, MultiQueryTransformer


async def main():
    config = dotenv_values(".env")

    # 初始化 LLM 嵌入模型 和 Reranker
    # llm = Ollama(
    #     model="qwen", base_url=config["OLLAMA_URL"], temperature=0, request_timeout=120
    # )
    # llm = OpenAI(
    #     model="Qwen3-14B", 
    #     api_base="http://10.254.222.172:9090/v1",
    #     api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281",
    # )

    llm = OpenAILike(
        model=config["llm_model"], 
        api_base=config["api_base_url"],
        api_key=config["api_key"],
        is_chat_model=True,
    )

    # response = llm.complete("请介绍一下你自己")
    # print(str(response))

    embed_model = OpenAILikeEmbedding(
        model_name=config["embed_model"],
        api_base=config["api_base_url"],
        api_key=config["api_key"],
        is_query_mode=True, # Improves performance for query embeddings
        max_retries=10, # Number of retries on server timeouts
        timeout=60.0, # Timeout for each API call
    )

    # text_embedding = embed_model.get_text_embedding("你好")
    # print(text_embedding)
    Settings.embed_model = embed_model

    # 初始化 数据ingestion pipeline 和 vector store
    client, vector_store = await build_vector_store(config, reindex=False)

    collection_info = await client.get_collection(
        config["COLLECTION_NAME"] or "aiops24"
    )

    if collection_info.points_count == 0:
        # data = read_data("data")
        data = read_data(config["data_dir"])
        # data = read_data("data_test")
        pipeline = build_pipeline(llm, embed_model, vector_store=vector_store)
        # 暂时停止实时索引
        await client.update_collection(
            collection_name=config["COLLECTION_NAME"] or "aiops24",
            optimizer_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )
        await pipeline.arun(documents=data, show_progress=True, num_workers=1)
        # 恢复实时索引
        await client.update_collection(
            collection_name=config["COLLECTION_NAME"] or "aiops24",
            optimizer_config=models.OptimizersConfigDiff(indexing_threshold=20000),
        )
        print(len(data))

    retriever = QdrantRetriever(vector_store, embed_model, similarity_top_k=3)

    # queries = read_jsonl("question_head3.jsonl")

    with open(config["query_file"]) as f:
        queries = json.loads(f.read())

    # 初始化query转换器
    query_transformer = QueryTransformer(llm)
    # multi_query_transformer = MultiQueryTransformer(llm)
    
    # 获取query转换策略
    transform_strategy = config.get("QUERY_TRANSFORM_STRATEGY", "hyde")
    
    # 生成答案
    print(f"Start generating answers with {transform_strategy} strategy...")

    results = []
    for query in tqdm(queries, total=len(queries)):
        if transform_strategy == "none":
            # 不使用query转换
            transformed_query = query["query"]
        else:
            # 使用指定策略转换query
            transformed_query = await query_transformer.transform_query(
                query["query"], strategy=transform_strategy
            )
        # print(f"原始query: {query['query']}")
        # print(f"转换后的query: {transformed_query}")
        result = await generation_with_knowledge_retrieval(
            query["query"], retriever, llm, transformed_query
        )
        results.append(result)

    all_keyword_acc = 0
    all_sim_acc = 0
    N = 0 
    for answer, gt_obj in tqdm(zip(results, queries)):
        # answer = answer_obj['answer']
        keywords = gt_obj['keywords']
        gt = gt_obj['answer']
        doc = gt_obj["document"] #"document": "emsplus",
        #print("-----------------------------")
        M = len(keywords)
        N += 1
        keyword_acc = 0
        for keyword in keywords:
            if keyword in answer.text:
                keyword_acc += 1
        keyword_acc /= M
        all_keyword_acc += keyword_acc
    all_keyword_acc /= N
    all_sim_acc /= N
    acc = all_keyword_acc
    print("N:", N)
    print("average acc:", acc * 100)
    print("-----")

    # 处理结果
    save_answers(queries, results, "emsplus_result.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
