from typing import List
import qdrant_client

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
    nothink_mode: bool = False
) -> CompletionResponse:
    query_bundle = QueryBundle(query_str=query_transformed or query_str)
    node_with_scores = await retriever.aretrieve(query_bundle)
    if debug:
        # print(f"retrieved:\n{node_with_scores}\n------")
        print(f"retrieved {len(node_with_scores)} nodes")
        for node in node_with_scores:
            print(node)
    if reranker:
        node_with_scores = reranker.postprocess_nodes(node_with_scores, query_bundle)
        if debug:
            print(f"reranked:\n{node_with_scores}\n------")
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

