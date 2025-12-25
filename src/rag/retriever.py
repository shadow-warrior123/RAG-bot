"""
RAG Retriever Module
Advanced retrieval with re-ranking and context optimization
"""

from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import settings
from .vectorstore import VectorStoreManager, get_vector_store
from .embeddings import EmbeddingManager, get_embedding_manager


class RAGRetriever:
    """
    Advanced RAG retriever with hybrid search and re-ranking.
    
    Features:
    - Dense retrieval via embeddings
    - Cross-encoder re-ranking for improved relevance
    - Context window optimization
    - Metadata filtering
    """
    
    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_reranking: bool = True,
        top_k: int = None,
        rerank_top_k: int = None
    ):
        """
        Initialize the RAG retriever.
        
        Args:
            vector_store: Vector store manager instance
            rerank_model: Cross-encoder model for re-ranking
            use_reranking: Whether to use re-ranking
            top_k: Number of initial retrieval results
            rerank_top_k: Number of results after re-ranking
        """
        self.vector_store = vector_store or get_vector_store()
        self.use_reranking = use_reranking
        self.top_k = top_k or settings.top_k_results
        self.rerank_top_k = rerank_top_k or max(3, self.top_k // 2)
        
        # Initialize re-ranker
        self._reranker: Optional[CrossEncoder] = None
        self.rerank_model = rerank_model
    
    @property
    def reranker(self) -> CrossEncoder:
        """Lazy load the cross-encoder model"""
        if self._reranker is None and self.use_reranking:
            self._reranker = CrossEncoder(self.rerank_model)
        return self._reranker
    
    def retrieve(
        self,
        query: str,
        filter: Optional[Dict[str, Any]] = None,
        use_reranking: Optional[bool] = None
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query
            filter: Optional metadata filter
            use_reranking: Override default re-ranking setting
            
        Returns:
            List of relevant documents
        """
        use_reranking = use_reranking if use_reranking is not None else self.use_reranking
        
        # Initial dense retrieval
        # Retrieve more documents if we're going to re-rank
        initial_k = self.top_k * 3 if use_reranking else self.top_k
        documents = self.vector_store.similarity_search(
            query,
            k=initial_k,
            filter=filter
        )
        
        if not documents:
            return []
        
        # Re-rank if enabled
        if use_reranking and self.reranker:
            documents = self._rerank(query, documents, self.rerank_top_k)
        else:
            documents = documents[:self.top_k]
        
        return documents
    
    def _rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int
    ) -> List[Document]:
        """
        Re-rank documents using a cross-encoder.
        
        Args:
            query: User query
            documents: Documents to re-rank
            top_k: Number of documents to return
            
        Returns:
            Re-ranked documents
        """
        if not documents:
            return []
        
        # Prepare query-document pairs
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Get re-ranking scores
        scores = self.reranker.predict(pairs)
        
        # Sort by score
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top-k with scores in metadata
        result = []
        for doc, score in scored_docs[:top_k]:
            doc.metadata['rerank_score'] = float(score)
            result.append(doc)
        
        return result
    
    def retrieve_with_scores(
        self,
        query: str,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve documents with relevance scores.
        
        Args:
            query: User query
            filter: Optional metadata filter
            
        Returns:
            List of (document, score) tuples
        """
        documents = self.retrieve(query, filter)
        
        # Extract scores from metadata
        result = []
        for doc in documents:
            score = doc.metadata.get('rerank_score', doc.metadata.get('score', 0.0))
            result.append((doc, score))
        
        return result
    
    def get_context(
        self,
        query: str,
        max_tokens: int = 2000,
        filter: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Get formatted context string for LLM input.
        
        Args:
            query: User query
            max_tokens: Approximate maximum tokens (chars / 4)
            filter: Optional metadata filter
            
        Returns:
            Formatted context string
        """
        documents = self.retrieve(query, filter)
        
        if not documents:
            return "No relevant context found."
        
        # Build context with source attribution
        context_parts = []
        char_count = 0
        max_chars = max_tokens * 4  # Approximate chars to tokens
        
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get('filename', doc.metadata.get('source', 'Unknown'))
            content = doc.page_content.strip()
            
            # Format with citation
            part = f"[Source {i}: {source}]\n{content}\n"
            
            if char_count + len(part) > max_chars:
                break
            
            context_parts.append(part)
            char_count += len(part)
        
        return "\n".join(context_parts)
    
    def format_sources(self, documents: List[Document]) -> str:
        """Format document sources for citation"""
        sources = []
        seen = set()
        
        for doc in documents:
            source = doc.metadata.get('filename', doc.metadata.get('source', 'Unknown'))
            if source not in seen:
                seen.add(source)
                sources.append(f"- {source}")
        
        return "\n".join(sources)


# Global retriever instance
_retriever: Optional[RAGRetriever] = None


def get_retriever() -> RAGRetriever:
    """Get or create the global retriever"""
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever()
    return _retriever
