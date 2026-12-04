import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    base_url = os.getenv("BASE_URL", "http://127.0.0.1:1234/v1")
    api_key = os.getenv("API_KEY", "lm_studio")
    embed_model = os.getenv("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")
    chat_model = os.getenv("CHAT_MODEL", "qwen3-vl-8b-instruct")
    qdrant_path = os.getenv("QDRANT_PATH", "./qdrant_data")
    collection_name = os.getenv("QDRANT_COLLECTION", "documents")
    database_url = os.getenv("DATABASE_URL", "sqlite:///./palmmind.db")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    chat_history_limit = max(int(os.getenv("CHAT_HISTORY_LIMIT", "20")), 1)
    retrieval_limit = max(int(os.getenv("RETRIEVAL_LIMIT", "4")), 1)


settings = Settings()
