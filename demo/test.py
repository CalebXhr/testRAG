from openai import OpenAI

client = OpenAI(
  base_url="http://10.254.222.172:9090/v1", 
  api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281"
)

# response = client.embeddings.create(
#   model="bge-m3",
#   input=["你好"],
# )

# print(response.data[0].embedding)


response = client.chat.completions.create(
  temperature=1,
  top_p=1,
  max_tokens=4096,
  model="Qwen3-14B",
  messages=[
    {"role": "user", "content": "请介绍一下你自己"}
  ],
)
print(response.choices[0].message.content)

# curl http://10.254.222.172:9090/v1/embeddings \
# -H "Content-Type: application/json" \
# -H "Authorization: Bearer gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281" \
# -d '{
#   "model": "bge-m3",
#   "input": ["你好"]
# }'