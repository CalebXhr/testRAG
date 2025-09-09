# BM25检索功能使用指南

本文档介绍了如何在RAG系统中使用BM25检索作为向量检索的补充。

## 功能概述

BM25是一种基于词频和文档长度的经典检索算法，特别适合关键词匹配和精确查询。我们提供了以下功能：

1. **纯BM25检索**：使用传统的BM25算法进行检索
2. **混合检索**：结合向量检索和BM25检索的结果
3. **权重调节**：可以调节向量检索和BM25检索的权重比例

## 配置选项

在 `.env` 文件中添加以下配置：

```env
# BM25配置
use_bm25=False  # 是否使用BM25检索
use_bm25_only=False  # 是否单独使用BM25检索
use_hybrid=False  # 是否使用混合检索
hybrid_alpha=0.5  # 混合检索权重（向量检索权重，0-1之间）
bm25_top_k=2  # BM25检索top-k
bm25_index_path=bm25_index.json  # BM25索引文件路径
bm25_title_weight=2.0  # 标题权重（默认2.0，表示标题匹配的权重是正文的2倍）
bm25_content_weight=1.0  # 正文权重（默认1.0）
bm25_stopwords_file=stopwords.txt  # 停用词表文件路径
```

### 新功能说明

1. **标题权重调节**：
   - `bm25_title_weight`：控制标题匹配的权重，默认2.0表示标题匹配的权重是正文的2倍
   - `bm25_content_weight`：控制正文匹配的权重，默认1.0
   - 当查询词出现在文档标题中时，会显著提高该文档的检索分数

2. **停用词过滤**：
   - `bm25_stopwords_file`：指定停用词表文件路径
   - 停用词表包含常见无意义词汇，过滤后可以提高检索准确性和效率
   - 默认使用项目根目录下的 `stopwords.txt` 文件

## 使用方法

### 1. 启用BM25检索

将 `use_bm25` 设置为 `True`：

```env
use_bm25=True
use_hybrid=False
use_bm25_only=False
```

### 2. 单独使用BM25检索

将 `use_bm25_only` 设置为 `True`：

```env
use_bm25=True
use_bm25_only=True
use_hybrid=False
```

### 3. 启用混合检索

将 `use_hybrid` 设置为 `True`：

```env
use_bm25=True
use_hybrid=True
use_bm25_only=False
hybrid_alpha=0.5  # 向量检索权重50%，BM25检索权重50%
```

### 4. 调节权重比例

- `hybrid_alpha=0.7`：向量检索权重70%，BM25检索权重30%
- `hybrid_alpha=0.3`：向量检索权重30%，BM25检索权重70%
- `hybrid_alpha=1.0`：只使用向量检索
- `hybrid_alpha=0.0`：只使用BM25检索

> **注意**：如果同时设置了 `use_bm25_only=True`，则会忽略混合检索设置，直接使用纯BM25检索。

## 示例代码

### 基本使用

```python
# 初始化BM25检索器
from pipeline.ingestion import build_bm25_index, load_bm25_index
from pipeline.rag import BM25Retriever

# 构建或加载BM25索引
bm25_docs, bm25_metadata = load_bm25_index("bm25_index.json")
if bm25_docs is None:
    data = read_data("./data")
    bm25_docs, bm25_metadata = build_bm25_index(data, "bm25_index.json")

bm25_retriever = BM25Retriever(
    documents=bm25_docs,
    metadata_list=bm25_metadata,
    similarity_top_k=3
)

# 执行检索
results = bm25_retriever._retrieve("查询内容")
```

### 混合检索

```python
from pipeline.rag import HybridRetriever

# 初始化混合检索器
hybrid_retriever = HybridRetriever(
    vector_retriever=vector_retriever,
    bm25_retriever=bm25_retriever,
    alpha=0.5,  # 向量检索权重
    similarity_top_k=4
)

# 执行混合检索
results = hybrid_retriever._retrieve("查询内容")
```

### 在生成答案时使用

```python
from pipeline.rag import generation_with_knowledge_retrieval

# 单独使用BM25检索
response, nodes, prompt = await generation_with_knowledge_retrieval(
    query_str="查询内容",
    retriever=vector_retriever,
    llm=llm,
    bm25_retriever=bm25_retriever,
    use_bm25_only=True
)

# 使用混合检索
response, nodes, prompt = await generation_with_knowledge_retrieval(
    query_str="查询内容",
    retriever=vector_retriever,
    llm=llm,
    bm25_retriever=bm25_retriever,
    use_hybrid=True,
    hybrid_alpha=0.5
)

# 使用增强的BM25检索器（自定义权重和停用词）
from pipeline.rag import BM25Retriever

bm25_retriever_enhanced = BM25Retriever(
    documents=bm25_docs,
    metadata_list=bm25_metadata,
    similarity_top_k=3,
    title_weight=3.0,  # 提高标题权重
    content_weight=1.0,
    stopwords_file="stopwords.txt"  # 使用停用词过滤
)

# 使用增强的BM25检索器生成答案
response, nodes, prompt = await generation_with_knowledge_retrieval(
    query_str="查询内容",
    retriever=vector_retriever,
    llm=llm,
    bm25_retriever=bm25_retriever_enhanced,
    use_bm25_only=True
)
```

## 性能特点

### BM25检索的优势
- **关键词匹配**：对精确关键词匹配效果更好
- **计算效率**：比向量检索计算量小
- **可解释性**：检索结果更容易理解和调试

### 向量检索的优势
- **语义理解**：能理解查询的语义含义
- **泛化能力**：对同义词和相关概念有更好的处理

### 混合检索的优势
- **综合性能**：结合两种方法的优点
- **灵活性**：可以根据任务需求调节权重
- **鲁棒性**：对不同类型的查询都有较好表现

## 使用建议

1. **关键词丰富的查询**：使用BM25或提高BM25权重
2. **语义复杂的查询**：使用向量检索或提高向量检索权重
3. **通用场景**：使用混合检索，权重设为0.5
4. **调试阶段**：可以分别测试两种方法的效果

## 示例脚本

我们提供了两个示例脚本：

### 1. 基本BM25示例
```bash
python bm25_example.py
```

这个脚本会展示：
- 纯BM25检索结果
- 纯向量检索结果  
- 混合检索结果
- 使用单独BM25检索生成答案
- 使用混合检索生成答案

### 2. 增强BM25功能测试
```bash
python test_bm25_enhanced.py
```

这个脚本会测试新添加的增强功能：
- 标题权重调节效果
- 停用词过滤效果
- 不同配置下的检索结果对比

## 注意事项

1. BM25索引需要先构建，首次使用时会自动构建
2. 索引文件默认保存在 `bm25_index.json`
3. 如果文档数据更新，需要重新构建BM25索引
4. 混合检索会增加一定的计算开销，但通常能提升检索质量