from llama_index.core import PromptTemplate
from transformers import HybridCache


QA_TEMPLATE = """\
    上下文信息如下：
    ----------
    {context_str}
    ----------
    请你基于上下文信息而不是自己的知识，回答以下问题，可以分点作答，如果上下文信息没有相关知识，可以回答不确定，不要复述上下文信息：
    {query_str}

    回答：\
    """

QA_TEMPLATE_2 = """\
    上下文信息如下：
    ----------
    {context_str}
    ----------
    请你基于上下文信息而不是自己的知识，回答以下问题，可以分点作答，如果上下文信息没有相关知识，可以回答不确定，不要复述上下文信息，
    如果上下文中有相关知识，请尽可能提取上下文中的信息回答，不要自己再添加任何解释，也不要做任何的缩减，例如把一些词汇变成缩略语等等：
    {query_str}

    回答：\
    """


SUMMARY_EXTRACT_TEMPLATE = """\
    这是这一小节的内容：
    {context_str}
    请用中文总结本节的关键主题和实体。

    总结：\
    """


HYDE_TEMPLATE = """\
    请回答以下问题：
    {query_str}

    回答：\
    """


HYDE_TEMPLATE_V2 = """\
    请回答以下问题, 不用给太多解释, 直接回答：
    {query_str}

    回答：\
    """

REWRITE_TEMPLATE = """\
    请将以下技术问题改写成更适合文档检索的query形式，保持技术术语的准确性, 不要添加任何解释：
    {query_str}

    回答：\
    """

EXPAND_TEMPLATE = """\
    请为以下技术问题生成相关的同义词、技术术语和扩展query，用于改进文档检索效果， 不要添加任何解释：
    {query_str}
            
    扩展后的query（包含相关术语）：\
    """