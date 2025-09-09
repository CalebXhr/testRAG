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


def build_bm25_pipeline(
    llm: LLM = None,
    template: str = None,
) -> IngestionPipeline:
    """构建专门用于BM25索引的pipeline，不需要embedding步骤"""
    transformation = [
        SentenceSplitter(chunk_size=1024, chunk_overlap=50),
        CustomTitleExtractor(metadata_mode=MetadataMode.EMBED),
        CustomFilePathExtractor(last_path_length=4, metadata_mode=MetadataMode.EMBED),
        # SummaryExtractor(
        #     llm=llm,
        #     metadata_mode=MetadataMode.EMBED,
        #     prompt_template=template or SUMMARY_EXTRACT_TEMPLATE,
        # ),
    ]

    return IngestionPipeline(transformations=transformation)



def build_bm25_index(documents, index_path: str = "bm25_index.json"):
    """构建BM25索引并保存到文件
    
    支持两种输入类型：
    1. list[Document] - 原始文档对象
    2. list[TextNode] - 处理后的节点对象
    
    索引文本将包含文档内容、文件路径和标题信息
    """
    doc_texts = []
    metadata_list = []
    
    for doc in documents:
        # 检查对象类型并相应处理
        if hasattr(doc, 'text') and hasattr(doc, 'metadata'):
            # Document或TextNode对象
            metadata = doc.metadata
            # 构建包含路径和标题的增强文本
            enhanced_text = doc.text
            if metadata:
                # 添加文件路径信息
                if 'file_path' in metadata:
                    enhanced_text = f"文件路径: {metadata['file_path']}\n{enhanced_text}"
                # 添加标题信息
                if 'document_title' in metadata:
                    enhanced_text = f"标题: {metadata['document_title']}\n{enhanced_text}"
                # 添加文档名称信息
                if 'document_name' in metadata:
                    enhanced_text = f"文档名称: {metadata['document_name']}\n{enhanced_text}"
            
            doc_texts.append(enhanced_text)
            metadata_list.append(metadata)
        elif isinstance(doc, dict) and 'text' in doc and 'metadata' in doc:
            # 字典格式
            metadata = doc['metadata']
            enhanced_text = doc['text']
            if metadata:
                # 添加文件路径信息
                if 'file_path' in metadata:
                    enhanced_text = f"文件路径: {metadata['file_path']}\n{enhanced_text}"
                # 添加标题信息
                if 'title' in metadata:
                    enhanced_text = f"标题: {metadata['title']}\n{enhanced_text}"
                # 添加文档名称信息
                if 'document_name' in metadata:
                    enhanced_text = f"文档名称: {metadata['document_name']}\n{enhanced_text}"
            
            doc_texts.append(enhanced_text)
            metadata_list.append(metadata)
        else:
            # 未知类型，尝试转换为字符串
            doc_texts.append(str(doc))
            metadata_list.append({})
    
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
