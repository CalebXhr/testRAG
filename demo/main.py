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
from llama_index.postprocessor.cohere_rerank import CohereRerank
# from llama_index.llms.openai import OpenAI
from qdrant_client import models
from tqdm.asyncio import tqdm

from pipeline.ingestion import build_pipeline, build_bm25_pipeline, build_vector_store, read_data, build_bm25_index, load_bm25_index
from pipeline.qa import read_jsonl, save_answers
from pipeline.rag import QdrantRetriever, BM25Retriever, generation_with_knowledge_retrieval
from custom.query_transform import QueryTransformer, MultiQueryTransformer
from custom.template import QA_TEMPLATE, QA_TEMPLATE_2
from typing import Iterable
import jsonlines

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
        api_base=config["api_base_url"]+"/v1",
        api_key=config["api_key"],
        is_chat_model=True,
    )       

    # response = llm.complete("请介绍一下你自己")
    # print(str(response))

    embed_model = OpenAILikeEmbedding(
        model_name=config["embed_model"],
        api_base=config["api_base_url"] + "/v1",
        api_key=config["api_key"],
        is_query_mode=True, # Improves performance for query embeddings
        max_retries=10, # Number of retries on server timeouts
        timeout=60.0, # Timeout for each API call
    )

    rerank_model = CohereRerank(
        model=config["rerank_model"],
        base_url=config["api_base_url"],
        api_key=config["api_key"],
        top_n=int(config["rerank_top_k"]),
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
        nodes = await pipeline.arun(documents=data, show_progress=True, num_workers=1)
        # 恢复实时索引
        await client.update_collection(
            collection_name=config["COLLECTION_NAME"] or "aiops24",
            optimizer_config=models.OptimizersConfigDiff(indexing_threshold=20000),
        )
        print(len(data))
        
        # 保存处理后的nodes用于后续BM25索引构建
        processed_nodes = nodes

    retriever = QdrantRetriever(vector_store, embed_model, similarity_top_k=int(config["similarity_top_k"]))
    
    # 初始化BM25检索器
    bm25_retriever = None
    if config.get("use_bm25", "False").lower() == "true":
        # 加载或构建BM25索引
        bm25_docs, bm25_metadata = load_bm25_index(config.get("bm25_index_path", "bm25_index.json"))
        if bm25_docs is None:
            # 如果索引不存在，构建新的索引
            if 'processed_nodes' in locals() and processed_nodes:
                # 直接使用处理好的nodes构建BM25索引
                bm25_docs, bm25_metadata = build_bm25_index(processed_nodes, config.get("bm25_index_path", "bm25_index.json"))
            else:
                # 如果没有处理好的nodes，则构建pipeline处理数据
                data = read_data(config["data_dir"])
                bm25_pipeline = build_bm25_pipeline(llm)
                bm25_nodes = await bm25_pipeline.arun(documents=data, show_progress=True, num_workers=1)
                bm25_docs, bm25_metadata = build_bm25_index(bm25_nodes, config.get("bm25_index_path", "bm25_index.json"))
            print(f"构建了BM25索引，包含 {len(bm25_docs)} 个文档")
        
        bm25_retriever = BM25Retriever(
            documents=bm25_docs,
            metadata_list=bm25_metadata,
            similarity_top_k=int(config.get("bm25_top_k", "2")),
            title_weight=float(config.get("bm25_title_weight", "2.0")),
            content_weight=float(config.get("bm25_content_weight", "1.0")),
            stopwords_file=config.get("bm25_stopwords_file", "stopwords.txt")
        )
        print("BM25检索器初始化完成")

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

    # 定义异步函数处理每个查询，包含query转换和知识检索，返回答案、节点、prompt、转换后的query
    async def process_query(query):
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
        return await generation_with_knowledge_retrieval(
            query["query"], retriever, llm, transformed_query, 
            qa_template=QA_TEMPLATE_2,
            reranker=rerank_model if config["rerank_model"] != "none" else None,
            context_strategy=config["context_strategy"],
            nothink_mode=True if config["nothink_mode"] == "True" else False,
            bm25_retriever=bm25_retriever,
            use_hybrid=True if config.get("use_hybrid", "False").lower() == "true" else False,
            use_bm25_only=True if config.get("use_bm25_only", "False").lower() == "true" else False,
            hybrid_alpha=float(config.get("hybrid_alpha", "0.5"))
        ) + (transformed_query,)

    # 使用asyncio.gather并行执行所有查询
    tasks = [process_query(query) for query in queries]
    # tasks = [process_query(queries[0])]
    results = await tqdm.gather(*tasks, total=len(queries))


    # 计算指标, 关键词准确率, 语义相似度准确率
    all_keyword_acc = 0
    all_sim_acc = 0
    keyword_accs = []
    keyword_hits = []
    N = 0 
    for answer, gt_obj in tqdm(zip(results, queries)):
        # answer = answer_obj['answer']
        keywords = gt_obj['keywords']
        gt = gt_obj['answer']
        doc = gt_obj["document"] #"document": "emsplus",
        hits = []
        #print("-----------------------------")
        M = len(keywords)
        N += 1
        keyword_acc = 0
        for keyword in keywords:
            if keyword in answer[0].text.split("</think>")[-1]:
                keyword_acc += 1
                hits.append("1")
            else:
                hits.append("0")
        keyword_acc /= M
        keyword_accs.append(keyword_acc)
        keyword_hits.append(hits)
        print("keywords:", keywords)
        print("hits:", hits)
        all_keyword_acc += keyword_acc
    all_keyword_acc /= N
    all_sim_acc /= N
    acc = all_keyword_acc
    print("N:", N)
    print("average acc:", acc * 100)
    print("-----")

    # 处理结果,
    import os
    import datetime
    answers = [{"keyword_hit_score": all_keyword_acc, "config": config}]
    for query, result, keyword_acc, keyword_hit in zip(queries, results, keyword_accs, keyword_hits):
        answers.append(
            {"id": query["id"], 
            "query": query["query"], 
            "expected_answer": query["answer"], 
            "answer": result[0].text,
            "keyword_acc": keyword_acc,
            "key_words": [query["keywords"][i] + "----" + keyword_hit[i] for i in range(len(query["keywords"]))],
            "node_with_scores": [str(node) for node in result[1]],
            "fmt_qa_prompt": result[2],
            "transformed_query": result[3],
            }
        )

    answer_file = config["answer_file"]
    if not answer_file:
        raise ValueError("answer_file 在 config 中未正确配置")
    if os.path.exists(os.path.exists(answer_file)):
        print("answer_file 所在目录已存在")
        file_names = answer_file.split(".")
        current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        answer_file = file_names[0] + "_" + current_time + "." + file_names[1]

    with open(answer_file, "w", encoding="utf-8") as f:
        # ensure_ascii=False 确保中文等非ASCII字符正常显示
        # indent=2 增加缩进，使JSON文件更易读
        json.dump(answers, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    asyncio.run(main())
