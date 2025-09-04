from openai import OpenAI

# client = OpenAI(
#   base_url="http://10.254.222.172:9090/v1", 
#   api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281"
# )

# client = OpenAI(
#   base_url="http://172.21.111.30:3006/v1", 
#   api_key="sk-y8F8vm4SxBUy8MZC9fB7D1F29943429e98C3F64f858532C0"
# )

# # for i in range(10):
# response = client.embeddings.create(
# model="bge-m3",
# input=["你好"],
# )

# print(f"embedding:")
# print(response.data[0].embedding[:5])


# response = client.chat.completions.create(
#   temperature=1,
#   top_p=1,
#   max_tokens=4096,
#   model="Qwen3-14B",
#   messages=[
#     {"role": "user", "content": "请介绍一下你自己"}
#   ],
# )
# print(response.choices[0].message.content)



from llama_index.llms.openai_like import OpenAILike

# llm = OpenAILike(
#     model="Qwen3-14B", 
#     api_base="http://10.254.222.172:9090/v1",
#     api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281",
#     is_chat_model=True,
# )

# llm = OpenAILike(
#     model="qwen2.5-14b", 
#     api_base="http://172.21.111.30:3005/v1",
#     api_key="sk-y8F8vm4SxBUy8MZC9fB7D1F29943429e98C3F64f858532C0",
#     is_chat_model=True,
# )

# response = llm.complete("请介绍一下你自己")
# print(str(response))

# curl http://10.254.222.172:9090/v1/embeddings \
# -H "Content-Type: application/json" \
# -H "Authorization: Bearer gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281" \
# -d '{
#   "model": "bge-m3",
#   "input": ["你好"]
# }'

from llama_index.postprocessor.cohere_rerank import CohereRerank

rerank_model = CohereRerank(
    model="bge-rerank",
    base_url="http://10.254.222.172:9090/v1",
    api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281",
    max_retries=10, # Number of retries on server timeouts
    timeout=60.0, # Timeout for each API call
)

