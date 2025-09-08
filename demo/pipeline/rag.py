from typing import List, Optional
import qdrant_client
import numpy as np
import asyncio
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from llama_index.core.llms.llm import LLM
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.core import (
    QueryBundle,
    PromptTemplate,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.core.base.llms.types import CompletionResponse
from llama_index.postprocessor.cohere_rerank import CohereRerank

from custom.template import QA_TEMPLATE, QA_TEMPLATE_2


class QdrantRetriever(BaseRetriever):
    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embed_model: BaseEmbedding,
        similarity_top_k: int = 2,
    ) -> None:
        self._vector_store = vector_store
        self._embed_model = embed_model
        self._similarity_top_k = similarity_top_k
        super().__init__()

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        query_embedding = self._embed_model.get_query_embedding(query_bundle.query_str)
        vector_store_query = VectorStoreQuery(
            query_embedding, similarity_top_k=self._similarity_top_k
        )
        query_result = await self._vector_store.aquery(vector_store_query)

        node_with_scores = []
        for node, similarity in zip(query_result.nodes, query_result.similarities):
            node_with_scores.append(NodeWithScore(node=node, score=similarity))
        return node_with_scores

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        query_embedding = self._embed_model.get_query_embedding(query_bundle.query_str)
        vector_store_query = VectorStoreQuery(
            query_embedding, similarity_top_k=self._similarity_top_k
        )
        query_result = self._vector_store.query(vector_store_query)

        node_with_scores = []
        for node, similarity in zip(query_result.nodes, query_result.similarities):
            node_with_scores.append(NodeWithScore(node=node, score=similarity))
        return node_with_scores


class BM25Retriever(BaseRetriever):
    def __init__(
        self,
        documents: List[str],
        metadata_list: List[dict],
        similarity_top_k: int = 2,
    ) -> None:
        self._documents = documents
        self._metadata_list = metadata_list
        self._similarity_top_k = similarity_top_k
        
        # 初始化BM25，使用jieba进行中文分词
        import jieba
        tokenized_docs = [list(jieba.cut(doc)) for doc in documents]
        self._bm25 = BM25Okapi(tokenized_docs)
        super().__init__()

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return self._retrieve(query_bundle)

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        import jieba
        query_tokens = list(jieba.cut(query_bundle.query_str))
        scores = self._bm25.get_scores(query_tokens)
        
        # 获取top-k结果
        top_indices = np.argsort(scores)[::-1][:self._similarity_top_k]
        
        node_with_scores = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有相关性的结果
                # 创建包含文本内容的TextNode对象
                from llama_index.core.schema import TextNode
                text_node = TextNode(
                    text=self._documents[idx],
                    metadata=self._metadata_list[idx]
                )
                
                node = NodeWithScore(
                    node=text_node,
                    score=float(scores[idx]),
                    metadata=self._metadata_list[idx]
                )
                node_with_scores.append(node)
        
        return node_with_scores


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        vector_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        alpha: float = 0.5,
        similarity_top_k: int = 4,
    ) -> None:
        self._vector_retriever = vector_retriever
        self._bm25_retriever = bm25_retriever
        self._alpha = alpha  # 向量检索权重
        self._similarity_top_k = similarity_top_k
        super().__init__()

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        # 并行执行两种检索
        vector_results, bm25_results = await asyncio.gather(
            self._vector_retriever.aretrieve(query_bundle),
            self._bm25_retriever.aretrieve(query_bundle)
        )
        
        # 合并结果并重新排序
        combined_results = self._merge_results(vector_results, bm25_results)
        return combined_results[:self._similarity_top_k]

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        vector_results = self._vector_retriever._retrieve(query_bundle)
        bm25_results = self._bm25_retriever._retrieve(query_bundle)
        
        combined_results = self._merge_results(vector_results, bm25_results)
        return combined_results[:self._similarity_top_k]

    def _merge_results(self, vector_results: List[NodeWithScore], bm25_results: List[NodeWithScore]) -> List[NodeWithScore]:
        # 归一化分数
        vector_scores = [r.score for r in vector_results]
        bm25_scores = [r.score for r in bm25_results]
        
        if vector_scores:
            max_vector = max(vector_scores)
            vector_scores = [s/max_vector for s in vector_scores] if max_vector > 0 else vector_scores
        
        if bm25_scores:
            max_bm25 = max(bm25_scores)
            bm25_scores = [s/max_bm25 for s in bm25_scores] if max_bm25 > 0 else bm25_scores
        
        # 合并结果
        all_results = {}
        
        # 处理向量检索结果
        for i, result in enumerate(vector_results):
            key = str(result.metadata)  # 使用metadata作为唯一标识
            if key not in all_results:
                all_results[key] = {
                    'result': result,
                    'vector_score': vector_scores[i] if i < len(vector_scores) else 0,
                    'bm25_score': 0
                }
        
        # 处理BM25检索结果
        for i, result in enumerate(bm25_results):
            key = str(result.metadata)
            if key in all_results:
                all_results[key]['bm25_score'] = bm25_scores[i] if i < len(bm25_scores) else 0
            else:
                all_results[key] = {
                    'result': result,
                    'vector_score': 0,
                    'bm25_score': bm25_scores[i] if i < len(bm25_scores) else 0
                }
        
        # 计算综合分数
        final_results = []
        for key, data in all_results.items():
            combined_score = (self._alpha * data['vector_score'] + 
                            (1 - self._alpha) * data['bm25_score'])
            
            # 创建新的NodeWithScore
            result = NodeWithScore(
                node=data['result'].node,
                score=combined_score,
                metadata=data['result'].metadata
            )
            final_results.append(result)
        
        # 按综合分数排序
        final_results.sort(key=lambda x: x.score, reverse=True)
        return final_results


async def generation_with_knowledge_retrieval(
    query_str: str,
    retriever: BaseRetriever,
    llm: LLM,
    query_transformed: str | None = None,
    qa_template: str = QA_TEMPLATE,
    reranker: BaseNodePostprocessor | None = None,
    debug: bool = False,
    progress=None,
    context_strategy: str = "default",
    nothink_mode: bool = False,
    bm25_retriever: Optional[BaseRetriever] = None,
    use_hybrid: bool = False,
    use_bm25_only: bool = False,
    hybrid_alpha: float = 0.5
) -> CompletionResponse:
    query_bundle = QueryBundle(query_str=query_transformed or query_str)
    
    # 选择检索方式
    if use_bm25_only and bm25_retriever:
        # 单独使用BM25检索
        node_with_scores = await bm25_retriever.aretrieve(query_bundle)
    elif use_hybrid and bm25_retriever:
        # 混合检索
        hybrid_retriever = HybridRetriever(
            vector_retriever=retriever,
            bm25_retriever=bm25_retriever,
            alpha=hybrid_alpha,
            similarity_top_k=4
        )
        node_with_scores = await hybrid_retriever.aretrieve(query_bundle)
    else:
        # 单独使用向量检索
        node_with_scores = await retriever.aretrieve(query_bundle)
    if debug:
        # print(f"retrieved:\n{node_with_scores}\n------")
        print(f"retrieved {len(node_with_scores)} nodes")
        for node in node_with_scores:
            print(node)
    # if reranker:
    #     node_with_scores = reranker.postprocess_nodes(node_with_scores, query_bundle)
    #     if debug:
    #         print(f"reranked:\n{node_with_scores}\n------")
    context_str = build_context_str(node_with_scores, context_strategy)
    fmt_qa_prompt = PromptTemplate(qa_template).format(
        context_str=context_str, query_str=query_str
    )
    
    if nothink_mode:
        fmt_qa_prompt += "\n/no_think"
    if debug:
        print(f"qa_prompt:\n{fmt_qa_prompt}\n------")
    ret = await llm.acomplete(fmt_qa_prompt)
    if progress:
        progress.update(1)
    return ret, node_with_scores, fmt_qa_prompt


def build_context_str(node_with_scores: List[NodeWithScore], strategy: str = "default") -> str:
    """Build context string from retrieved nodes based on specified strategy.
    
    Args:
        node_with_scores: List of nodes with similarity scores
        strategy: Context building strategy
            - "default": document_title + text
            - "with_path": document_title + text + file_path
            - "with_score": document_title + text + similarity_score
            - "full": all available metadata + text
            - "key_value": key-value format with file_path, title, and text
    """
    context_parts = []
    
    for node in node_with_scores:
        if strategy == "default":
            part = f"{node.metadata.get('document_title', 'Unknown')}: {node.text}"
        elif strategy == "with_path":
            file_path = node.metadata.get('file_path', 'Unknown')
            part = f"{file_path}: {node.metadata.get('document_title', 'Unknown')}: {node.text}"
        elif strategy == "with_score":
            score = getattr(node, 'score', 0.0)
            part = f"{node.metadata.get('document_title', 'Unknown')} (Score: {score:.3f}): {node.text}"
        elif strategy == "full":
            metadata_str = ", ".join([f"{k}: {v}" for k, v in node.metadata.items()])
            score = getattr(node, 'score', 0.0)
            part = f"Metadata: {metadata_str}, Score: {score:.3f}\nText: {node.text}"
        elif strategy == "key_value":
            file_path = node.metadata.get('file_path', 'Unknown')
            title = node.metadata.get('document_title', 'Unknown')
            part = f"file_path: {file_path}\ntitle: {title}\ntext: {node.text}"
        else:
            part = f"{node.metadata.get('document_title', 'Unknown')}: {node.text}"
        
        context_parts.append(part)
    
    return "\n\n".join(context_parts)

