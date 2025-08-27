from openai import OpenAI

client = OpenAI(
  base_url="http://10.254.222.172:9090/v1", 
  api_key="gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281"
)

response = client.embeddings.create(
  model="bge-m3",
  input=["你好"],
)

print(response.data[0].embedding)


# curl http://10.254.222.172:9090/v1/embeddings \
# -H "Content-Type: application/json" \
# -H "Authorization: Bearer gpustack_61da936d2d80a42e_28069e55d2f8948c9c59267c652c5281" \
# -d '{
#   "model": "bge-m3",
#   "input": ["你好"]
# }'