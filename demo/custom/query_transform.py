from typing import List, Optional
from llama_index.core.llms.llm import LLM
from llama_index.core import QueryBundle, PromptTemplate


class QueryTransformer:
    """Query转换器，支持多种query改写策略"""
    
    def __init__(self, llm: LLM):
        self.llm = llm
    
    async def transform_query(self, query: str, strategy: str = "hyde") -> str:
        """
        根据指定策略转换query
        
        Args:
            query: 原始query
            strategy: 转换策略，支持 "hyde", "rewrite", "expand"
        
        Returns:
            转换后的query
        """
        if strategy == "hyde":
            return await self.hyde_transform(query)
        elif strategy == "rewrite":
            return await self.rewrite_query(query)
        elif strategy == "expand":
            return await self.expand_query(query)
        else:
            return query
    
    async def hyde_transform(self, query: str) -> str:
        """HyDE策略：生成假设答案，然后基于答案进行检索"""
        hyde_prompt = PromptTemplate(
            """基于以下问题，生成一个假设性的答案。这个答案应该包含相关的技术细节和解决方案。
            
            问题：{query}
            
            假设答案："""
        )
        
        fmt_prompt = hyde_prompt.format(query=query)
        response = await self.llm.acomplete(fmt_prompt)
        return str(response)
    
    async def rewrite_query(self, query: str) -> str:
        """Query改写策略：将query改写成更清晰、更具体的检索query"""
        rewrite_prompt = PromptTemplate(
            """请将以下技术问题改写成更适合文档检索的query形式，保持技术术语的准确性：
            
            原始问题：{query}
            
            改写后的query："""
        )
        
        fmt_prompt = rewrite_prompt.format(query=query)
        response = await self.llm.acomplete(fmt_prompt)
        return str(response)
    
    async def expand_query(self, query: str) -> str:
        """Query扩展策略：生成相关的同义词和技术术语"""
        expand_prompt = PromptTemplate(
            """请为以下技术问题生成相关的同义词、技术术语和扩展query，用于改进文档检索效果：
            
            原始问题：{query}
            
            扩展后的query（包含相关术语）："""
        )
        
        fmt_prompt = expand_prompt.format(query=query)
        response = await self.llm.acomplete(fmt_prompt)
        return str(response)


class MultiQueryTransformer:
    """多query生成器，生成多个相关query用于检索"""
    
    def __init__(self, llm: LLM):
        self.llm = llm
    
    async def generate_queries(self, query: str, num_queries: int = 3) -> List[str]:
        """
        为原始query生成多个相关query
        
        Args:
            query: 原始query
            num_queries: 要生成的query数量
        
        Returns:
            query列表
        """
        multi_query_prompt = PromptTemplate(
            """请为以下技术问题生成{num_queries}个相关的检索query，这些query应该从不同角度表达相同的问题：
            
            原始问题：{query}
            
            相关query（每行一个）："""
        )
        
        fmt_prompt = multi_query_prompt.format(query=query, num_queries=num_queries)
        response = await self.llm.acomplete(fmt_prompt)
        
        # 解析LLM返回的多行response
        queries = str(response).strip().split('\n')
        queries = [q.strip() for q in queries if q.strip()]
        
        # 确保返回指定数量的query
        if len(queries) > num_queries:
            queries = queries[:num_queries]
        elif len(queries) < num_queries:
            # 如果生成的query不足，用原始query填充
            queries.extend([query] * (num_queries - len(queries)))
        
        return queries