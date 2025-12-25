"""
Vector Store Module
ChromaDB integration for document storage and retrieval
"""

from typing import List, Optional, Dict, Any
from pathlib import Path
import uuid

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document
from langchain_chroma import Chroma

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import settings
from .embeddings import EmbeddingManager, get_embedding_manager


class VectorStoreManager:
    """
    ChromaDB vector store management with CRUD operations.
    
    Features:
    - Persistent storage
    - Document CRUD operations
    - Similarity search
    - Metadata filtering
    """
    
    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[Path] = None,
        embedding_manager: Optional[EmbeddingManager] = None
    ):
        """
        Initialize the vector store manager.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory for persistent storage
            embedding_manager: Embedding manager instance
        """
        self.collection_name = collection_name or settings.collection_name
        self.persist_directory = persist_directory or settings.chroma_path
        self.embedding_manager = embedding_manager or get_embedding_manager()
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # LangChain Chroma wrapper
        self._langchain_chroma: Optional[Chroma] = None
    
    @property
    def langchain_vectorstore(self) -> Chroma:
        """Get LangChain-compatible vector store"""
        if self._langchain_chroma is None:
            self._langchain_chroma = Chroma(
                client=self.client,
                collection_name=self.collection_name,
                embedding_function=self.embedding_manager.langchain_embeddings
            )
        return self._langchain_chroma
    
    def add_documents(
        self,
        documents: List[Document],
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects
            ids: Optional list of document IDs
            
        Returns:
            List of document IDs
        """
        if not documents:
            return []
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        
        # Extract content and metadata
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Generate embeddings
        embeddings = self.embedding_manager.embed_texts(texts)
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        return ids
    
    def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add raw texts to the vector store.
        
        Args:
            texts: List of text strings
            metadatas: Optional metadata for each text
            ids: Optional document IDs
            
        Returns:
            List of document IDs
        """
        documents = [
            Document(
                page_content=text,
                metadata=metadatas[i] if metadatas else {}
            )
            for i, text in enumerate(texts)
        ]
        return self.add_documents(documents, ids)
    
    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Query text
            k: Number of results to return
            filter: Metadata filter
            
        Returns:
            List of similar documents
        """
        k = k or settings.top_k_results
        
        # Generate query embedding
        query_embedding = self.embedding_manager.embed_query(query)
        
        # Query collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=filter
        )
        
        # Convert to Document objects
        documents = []
        if results['documents'] and results['documents'][0]:
            for i, doc_text in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i] if results['metadatas'] else {}
                metadata['score'] = results['distances'][0][i] if results['distances'] else None
                documents.append(Document(
                    page_content=doc_text,
                    metadata=metadata
                ))
        
        return documents
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = None
    ) -> List[tuple[Document, float]]:
        """
        Search with relevance scores.
        
        Args:
            query: Query text
            k: Number of results
            
        Returns:
            List of (document, score) tuples
        """
        k = k or settings.top_k_results
        return self.langchain_vectorstore.similarity_search_with_score(query, k=k)
    
    def delete_documents(self, ids: List[str]) -> None:
        """Delete documents by ID"""
        self.collection.delete(ids=ids)
    
    def delete_by_filter(self, filter: Dict[str, Any]) -> None:
        """Delete documents matching a metadata filter"""
        self.collection.delete(where=filter)
    
    def get_document(self, id: str) -> Optional[Document]:
        """Get a single document by ID"""
        result = self.collection.get(ids=[id])
        if result['documents'] and result['documents'][0]:
            return Document(
                page_content=result['documents'][0],
                metadata=result['metadatas'][0] if result['metadatas'] else {}
            )
        return None
    
    def get_all_documents(self, limit: int = 100) -> List[Document]:
        """Get all documents (with limit)"""
        result = self.collection.get(limit=limit)
        documents = []
        if result['documents']:
            for i, doc_text in enumerate(result['documents']):
                metadata = result['metadatas'][i] if result['metadatas'] else {}
                documents.append(Document(
                    page_content=doc_text,
                    metadata=metadata
                ))
        return documents
    
    def count(self) -> int:
        """Get the number of documents in the collection"""
        return self.collection.count()
    
    def reset(self) -> None:
        """Reset the collection (delete all documents)"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self._langchain_chroma = None


# Global vector store instance
_vector_store: Optional[VectorStoreManager] = None


def get_vector_store() -> VectorStoreManager:
    """Get or create the global vector store"""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreManager()
    return _vector_store
