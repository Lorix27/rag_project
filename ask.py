import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

llm_client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"))

embedding_client = OpenAI(
    api_key=os.getenv("EMBEDDING_API_KEY", os.getenv("LLM_API_KEY")),
    base_url=os.getenv("EMBEDDING_BASE_URL", os.getenv("LLM_BASE_URL")),
)
embedding_model = os.getenv("EMBEDDING_MODEL")
llm_model = os.getenv("LLM_MODEL")
query_prefix = os.getenv("QUERY_PREFIX", "")

instructions = (
    "Отвечай на русском языке кратко. "
    "Если в запросе есть фрагменты документов, отвечай только по ним "
    "и ссылайся на них в виде [F01]. Если сведений не хватает, прямо напиши, каких именно. "
    "Если фрагментов нет, отвечай по своим знаниям."
)



def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))



def ask_model(text):
    response = llm_client.responses.create(
        model=llm_model,
        instructions=instructions,
        input=text,
        temperature=0,
        max_output_tokens=2000,
    )
    return response.output_text


with open("index.json", encoding="utf-8") as file:
    records = json.load(file)

question = input("Введите вопрос: ")


response = embedding_client.embeddings.create(model=embedding_model, input=query_prefix + question)
question_vector = response.data[0].embedding


results = []
for record in records:
    score = cosine_similarity(question_vector, record["embedding"])
    results.append((score, record))


results.sort(key=lambda item: item[0], reverse=True)
top_three = results[:3]

report = "Вопрос: " + question + "\n\n"
context = ""
for score, record in top_three:
    report += f'{record["id"]}  оценка {score:.3f}\n{record["source"]}\n{record["text"]}\n\n'
    context += f'[{record["id"]}] {record["text"]}\n'
print(report)

rag_prompt = f"Фрагменты:\n{context}\nВопрос: {question}"
print("--- Запрос с RAG ---")
print(rag_prompt)

answers = "--- С RAG ---\n" + ask_model(rag_prompt) + "\n\n"
answers += "--- Без RAG ---\n" + ask_model(question) + "\n"
print(answers)


with open("results.txt", "a", encoding="utf-8") as file:
    file.write(report + answers + "\n==========\n\n")