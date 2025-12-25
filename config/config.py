"""
Configuration Management for LLM-Based Intelligent System
Uses pydantic-settings for type-safe environment variable loading
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # Model Configuration
    model_name: str = Field(
        default="microsoft/DialoGPT-medium",
        description="HuggingFace model name or path"
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Embedding model for document vectorization"
    )
    
    # Optional API Keys
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API Key")
    hf_token: Optional[str] = Field(default=None, description="HuggingFace Token")
    
    # Vector Store Configuration
    chroma_persist_dir: str = Field(
        default="./data/chroma_db",
        description="ChromaDB persistence directory"
    )
    collection_name: str = Field(
        default="documents",
        description="ChromaDB collection name"
    )
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    debug: bool = Field(default=True, description="Debug mode")
    
    # RAG Configuration
    chunk_size: int = Field(default=1000, description="Document chunk size")
    chunk_overlap: int = Field(default=200, description="Chunk overlap")
    top_k_results: int = Field(default=5, description="Number of retrieval results")
    
    # LoRA Configuration
    lora_r: int = Field(default=8, description="LoRA rank")
    lora_alpha: int = Field(default=32, description="LoRA alpha")
    lora_dropout: float = Field(default=0.1, description="LoRA dropout")
    
    # Paths
    @property
    def base_dir(self) -> Path:
        """Get the base directory of the project"""
        return Path(__file__).parent.parent
    
    @property
    def data_dir(self) -> Path:
        """Get the data directory"""
        path = self.base_dir / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def documents_dir(self) -> Path:
        """Get the documents directory"""
        path = self.data_dir / "documents"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def models_dir(self) -> Path:
        """Get the models directory"""
        path = self.base_dir / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @property
    def chroma_path(self) -> Path:
        """Get the ChromaDB persistence path"""
        path = Path(self.chroma_persist_dir)
        if not path.is_absolute():
            path = self.base_dir / path
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the settings instance (for dependency injection)"""
    return settings
