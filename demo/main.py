import asyncio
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
        model="Qwen3-14B", 
        api_base="http://10.254.222.172:9090/v1",
        api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281",
        is_chat_model=True,
    )

    response = llm.complete("请介绍一下你自己")
    print(str(response))


    # embed_model = OpenAILikeEmbedding(
    #     model_name="bge-m3",
    #     api_base="http://10.254.222.172:9090/v1",  # Matches the vLLM server address
    #     api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281", # An API key is often not needed for local setups
    #     is_query_mode=True, # Improves performance for query embeddings
    #     max_retries=10, # Number of retries on server timeouts
    #     timeout=60.0, # Timeout for each API call
    # )

    # text_embedding = embed_model.get_text_embedding("你好")
    # print(text_embedding)
    # Settings.embed_model = embed_model

    # # # 初始化 数据ingestion pipeline 和 vector store
    # client, vector_store = await build_vector_store(config, reindex=False)

    # collection_info = await client.get_collection(
    #     config["COLLECTION_NAME"] or "aiops24"
    # )

    # if collection_info.points_count == 0:
    #     data = read_data("data")
    #     pipeline = build_pipeline(llm, embeding, vector_store=vector_store)
    #     # 暂时停止实时索引
    #     await client.update_collection(
    #         collection_name=config["COLLECTION_NAME"] or "aiops24",
    #         optimizer_config=models.OptimizersConfigDiff(indexing_threshold=0),
    #     )
    #     await pipeline.arun(documents=data, show_progress=True, num_workers=1)
    #     # 恢复实时索引
    #     await client.update_collection(
    #         collection_name=config["COLLECTION_NAME"] or "aiops24",
    #         optimizer_config=models.OptimizersConfigDiff(indexing_threshold=20000),
    #     )
    #     print(len(data))

    # retriever = QdrantRetriever(vector_store, embeding, similarity_top_k=3)

    # queries = read_jsonl("question.jsonl")

    # # 生成答案
    # print("Start generating answers...")

    # results = []
    # for query in tqdm(queries, total=len(queries)):
    #     result = await generation_with_knowledge_retrieval(
    #         query["query"], retriever, llm
    #     )
    #     results.append(result)

    # # 处理结果
    # save_answers(queries, results, "submit_result.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
