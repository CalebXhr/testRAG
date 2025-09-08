from llama_index.core import SimpleDirectoryReader
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.extractors import SummaryExtractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.llms.llm import LLM
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, MetadataMode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
import json
import os

from custom.template import SUMMARY_EXTRACT_TEMPLATE
from custom.transformation import CustomFilePathExtractor, CustomTitleExtractor


def read_data(path: str = "data") -> list[Document]:
    reader = SimpleDirectoryReader(
        input_dir=path,
        recursive=True,
        required_exts=[
            ".txt",
        ],
    )
    return reader.load_data()


def build_pipeline(
    llm: LLM,
    embed_model: BaseEmbedding,
    template: str = None,
    vector_store: BasePydanticVectorStore = None,
) -> IngestionPipeline:
    transformation = [
        SentenceSplitter(chunk_size=1024, chunk_overlap=50),
        CustomTitleExtractor(metadata_mode=MetadataMode.EMBED),
        CustomFilePathExtractor(last_path_length=4, metadata_mode=MetadataMode.EMBED),
        # SummaryExtractor(
        #     llm=llm,
        #     metadata_mode=MetadataMode.EMBED,
        #     prompt_template=template or SUMMARY_EXTRACT_TEMPLATE,
        # ),
        embed_model,
    ]

    return IngestionPipeline(transformations=transformation, vector_store=vector_store)


def build_bm25_index(documents: list[Document], index_path: str = "bm25_index.json"):
    """构建BM25索引并保存到文件"""
    doc_texts = []
    metadata_list = []
    
    for doc in documents:
        doc_texts.append(doc.text)
        metadata_list.append(doc.metadata)
    
    bm25_data = {
        'documents': doc_texts,
        'metadata': metadata_list
    }
    
    # 确保目录存在
    dir_path = os.path.dirname(index_path)
    if dir_path:  # 只有当目录路径不为空时才创建目录
        os.makedirs(dir_path, exist_ok=True)
    
    with open(index_path, 'w', encoding='utf-8') as f:
        json.dump(bm25_data, f, ensure_ascii=False, indent=2)
    
    return doc_texts, metadata_list


def load_bm25_index(index_path: str = "bm25_index.json"):
    """从文件加载BM25索引"""
    if not os.path.exists(index_path):
        return None, None
    
    with open(index_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data['documents'], data['metadata']


async def build_vector_store(
    config: dict, reindex: bool = False
) -> tuple[AsyncQdrantClient, QdrantVectorStore]:
    client = AsyncQdrantClient(
        # url=config["QDRANT_URL"],
        # location=":memory:"
        path=config["qdrant_path"]
    )
    if reindex:
        try:
            await client.delete_collection(config["COLLECTION_NAME"] or "aiops24")
        except (UnexpectedResponse, ValueError) as e:
            print(f"Collection not found: {e}")

    try:
        await client.create_collection(
            collection_name=config["COLLECTION_NAME"] or "aiops24",
            vectors_config=models.VectorParams(
                size=config["VECTOR_SIZE"] or 1024, distance=models.Distance.DOT
            ),
        )
    except (UnexpectedResponse, ValueError) as e:
        print("Collection already exists")
    return client, QdrantVectorStore(
        aclient=client,
        collection_name=config["COLLECTION_NAME"] or "aiops24",
        parallel=4,
        batch_size=32,
    )
