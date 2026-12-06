import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env.ollama")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY", "ollama"),
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
)

model = os.getenv("LLM_MODEL", "qwen2.5:3b")
embedding_model = os.getenv("EMBEDDING_MODEL", "bge-m3")

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": "Ответь одним коротким предложением: что такое словарь в Python?",
        }
    ],
)

print("Chat:", response.choices[0].message.content)

embedding = client.embeddings.create(
    model=embedding_model,
    input="Проверка эмбеддингов",
)

print("Embedding dimensions:", len(embedding.data[0].embedding))
