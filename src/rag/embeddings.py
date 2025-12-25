"""
Embedding Generation Module
Handles document vectorization using sentence transformers
"""

from typing import List, Optional
from pathlib import Path
import hashlib
import json

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import settings


class EmbeddingManager:
    """
    Manages embedding generation with caching and batch processing.
    
    Features:
    - HuggingFace sentence-transformers integration
    - Batch processing for efficiency
    - LangChain compatible embeddings
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        device: str = "cpu"
    ):
        """
        Initialize the embedding manager.
        
        Args:
            model_name: HuggingFace embedding model name
            cache_dir: Directory for model cache
            device: Device for inference ('cpu' or 'cuda')
        """
        self.model_name = model_name or settings.embedding_model
        self.device = device
        self.cache_dir = cache_dir
        
        # Initialize the embedding model
        self._model: Optional[SentenceTransformer] = None
        self._langchain_embeddings: Optional[HuggingFaceEmbeddings] = None
        
        # Embedding cache
        self._embedding_cache: dict = {}
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the sentence transformer model"""
        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
        return self._model
    
    @property
    def langchain_embeddings(self) -> HuggingFaceEmbeddings:
        """Get LangChain-compatible embeddings"""
        if self._langchain_embeddings is None:
            self._langchain_embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": self.device},
                encode_kwargs={"normalize_embeddings": True}
            )
        return self._langchain_embeddings
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        return hashlib.md5(text.encode()).hexdigest()
    
    def embed_text(self, text: str, use_cache: bool = True) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            use_cache: Whether to use caching
            
        Returns:
            Embedding vector as list of floats
        """
        if use_cache:
            cache_key = self._get_cache_key(text)
            if cache_key in self._embedding_cache:
                return self._embedding_cache[cache_key]
        
        embedding = self.model.encode(text, normalize_embeddings=True).tolist()
        
        if use_cache:
            self._embedding_cache[cache_key] = embedding
        
        return embedding
    
    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts with batch processing.
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            List of embedding vectors
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True
        )
        return embeddings.tolist()
    
    def embed_documents(
        self,
        documents: List[Document],
        batch_size: int = 32
    ) -> List[List[float]]:
        """
        Generate embeddings for Document objects.
        
        Args:
            documents: List of Document objects
            batch_size: Batch size for processing
            
        Returns:
            List of embedding vectors
        """
        texts = [doc.page_content for doc in documents]
        return self.embed_texts(texts, batch_size=batch_size)
    
    def embed_query(self, query: str) -> List[float]:
        """
        Generate embedding for a query (alias for embed_text).
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector
        """
        return self.embed_text(query, use_cache=True)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return self.model.get_sentence_embedding_dimension()
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self._embedding_cache.clear()


# Global embedding manager instance
_embedding_manager: Optional[EmbeddingManager] = None


def get_embedding_manager() -> EmbeddingManager:
    """Get or create the global embedding manager"""
    global _embedding_manager
    if _embedding_manager is None:
        _embedding_manager = EmbeddingManager()
    return _embedding_manager
