# Query Transform 模块使用指南

## 概述

Query Transform 模块提供了多种query转换策略，用于改进RAG系统的检索效果。支持以下策略：

- **HyDE (Hypothetical Document Embeddings)**: 生成假设答案，基于答案进行检索
- **Rewrite**: 将query改写成更清晰、更具体的检索query
- **Expand**: 生成相关的同义词和技术术语
- **Multi-Query**: 生成多个相关query用于检索

## 安装和配置

### 1. 环境配置

更新 `.env` 文件，添加以下配置：

```env
# Query转换配置
QUERY_TRANSFORM_STRATEGY=hyde
# 可选策略: hyde, rewrite, expand, none

# API配置
API_BASE_URL=http://localhost:9090/v1
API_KEY=your_api_key_here
LLM_MODEL=Qwen3-14B
EMBED_MODEL=bge-m3

# 数据目录和query文件
DATA_DIR=data_test
QUERY_FILE=question_head3.jsonl
```

### 2. 策略说明

#### HyDE (Hypothetical Document Embeddings)
- **原理**: 先生成假设答案，然后基于答案进行检索
- **适用场景**: 当query比较模糊或需要上下文理解时
- **优势**: 能够更好地理解query意图，提高检索相关性

#### Query Rewrite
- **原理**: 将query改写成更清晰、更具体的检索query
- **适用场景**: 当query表述不够精确或包含口语化表达时
- **优势**: 提高检索的精确度

#### Query Expansion
- **原理**: 生成相关的同义词和技术术语
- **适用场景**: 当query可能使用不同的术语表达相同概念时
- **优势**: 提高检索的召回率

#### Multi-Query Generation
- **原理**: 生成多个相关query，从不同角度进行检索
- **适用场景**: 复杂query或需要多角度理解的问题
- **优势**: 综合多种检索角度，提高整体效果

## 使用方法

### 1. 在main.py中使用

```python
from custom.query_transform import QueryTransformer, MultiQueryTransformer

# 初始化转换器
query_transformer = QueryTransformer(llm)
multi_query_transformer = MultiQueryTransformer(llm)

# 获取配置策略
transform_strategy = config.get("QUERY_TRANSFORM_STRATEGY", "hyde")

# 转换query
if transform_strategy == "none":
    transformed_query = original_query
else:
    transformed_query = await query_transformer.transform_query(
        original_query, strategy=transform_strategy
    )
```

### 2. 单独测试

运行测试脚本：
```bash
python test_query_transform.py
```

## 性能考虑

1. **延迟**: 每个query转换会增加LLM调用时间，建议根据实际需求选择策略
2. **成本**: 频繁的LLM调用可能增加API成本
3. **缓存**: 考虑对转换结果进行缓存以提高性能

## 自定义扩展

您可以在 `custom/query_transform.py` 中添加新的转换策略：

```python
class CustomQueryTransformer(QueryTransformer):
    async def custom_strategy(self, query: str) -> str:
        # 实现自定义策略
        pass
```

## 故障排除

1. **API连接问题**: 检查API_BASE_URL和API_KEY配置
2. **策略不生效**: 确认QUERY_TRANSFORM_STRATEGY配置正确
3. **性能问题**: 考虑使用更简单的策略或增加超时设置

## 版本历史

- v1.0: 初始版本，支持HyDE、Rewrite、Expand、Multi-Query策略