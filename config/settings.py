import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project root directory
ROOT_DIR = Path(__file__).parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # OpenAI Configuration
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    
    # Model Parameters
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.3"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "1000"))
    
    # Database Configuration
    vector_db_path: str = os.getenv("VECTOR_DB_PATH", str(ROOT_DIR / "data" / "vectorstore"))
    
    # Retrieval Settings
    top_k: int = int(os.getenv("TOP_K", "5"))
    use_hybrid_search: bool = os.getenv("USE_HYBRID_SEARCH", "true").lower() == "true"
    semantic_weight: float = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))
    
    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: str = os.getenv("LOG_FILE", str(ROOT_DIR / "logs" / "app.log"))
    
    # Application
    app_name: str = "Nepal Legal RAG System"
    version: str = "1.0.0"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Create global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get application settings"""
    return settings