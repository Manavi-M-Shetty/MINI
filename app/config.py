from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    app_env: str = "development"
    app_api_key: str
    database_url: str
    redis_url: str = "redis://localhost:6379"
    chroma_path: str = "./chroma_db"
    chroma_collection: str = "documents"
    google_api_key: str
    google_chat_model: str = "gemini-3-flash-preview"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    cache_ttl_seconds: int = 3600
    top_k_retrieval: int = 20
    top_k_final: int = 5
    cache_version: str = "v500"
    groq_api_key: Optional[str] = None
    groq_model: str = "llama3-70b-8192"
    groq_temperature: float = 0.2
    groq_max_tokens: int = 800

    # Hugging Face Hosted Inference
    hf_token: Optional[str] = None
    hf_model: str = "HuggingFaceH4/zephyr-7b-beta"
    hf_provider: str = "hf-inference"
    hf_max_new_tokens: int = 800
    hf_temperature: float = 0.2
    hf_top_p: float = 0.9

    class Config:
        env_file = ".env"

settings = Settings()