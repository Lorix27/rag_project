import json
import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI(
    api_key=os.getenv("EMBEDDING_API_KEY", os.getenv("LLM_API_KEY")),
    base_url=os.getenv("EMBEDDING_BASE_URL", os.getenv("LLM_BASE_URL")),
)
embedding_model = os.getenv("EMBEDDING_MODEL")
document_prefix = os.getenv("DOCUMENT_PREFIX", "")


with open("corpus.json", encoding="utf-8") as file:
    records = json.load(file)


for record in records:
    response = client.embeddings.create(
        model=embedding_model,
        input=document_prefix + record["text"],
    )
    record["embedding"] = response.data[0].embedding
    print(record["id"], "готово")


with open("index.json", "w", encoding="utf-8") as file:
    json.dump(records, file, ensure_ascii=False)


print("Записей:", len(records))
print("Размерности:", {len(record["embedding"]) for record in records})