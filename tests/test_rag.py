"""
Test suite for RAG pipeline components
"""

import pytest
from pathlib import Path
import tempfile
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.rag.ingestion import DocumentIngestion, DocumentChunker
from src.rag.embeddings import EmbeddingManager
from src.rag.vectorstore import VectorStoreManager
from src.rag.retriever import RAGRetriever
from langchain.schema import Document


class TestDocumentIngestion:
    """Tests for document ingestion"""
    
    def test_load_text_file(self, tmp_path):
        """Test loading a text file"""
        # Create a test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("This is a test document.\nWith multiple lines.\nFor testing purposes.")
        
        ingestion = DocumentIngestion(documents_dir=tmp_path)
        documents = ingestion.load_document(test_file)
        
        assert len(documents) >= 1
        assert "test document" in documents[0].page_content.lower()
        assert documents[0].metadata["filename"] == "test.txt"
    
    def test_file_hash_computation(self, tmp_path):
        """Test that file hashes are computed consistently"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Test content")
        
        ingestion = DocumentIngestion()
        hash1 = ingestion._compute_file_hash(test_file)
        hash2 = ingestion._compute_file_hash(test_file)
        
        assert hash1 == hash2
    
    def test_duplicate_detection(self, tmp_path):
        """Test duplicate file detection"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Test content")
        
        ingestion = DocumentIngestion()
        ingestion.load_document(test_file)
        
        assert ingestion.is_duplicate(test_file)


class TestDocumentChunker:
    """Tests for document chunking"""
    
    def test_chunk_documents(self):
        """Test document chunking"""
        documents = [
            Document(
                page_content="This is a long document. " * 100,
                metadata={"source": "test"}
            )
        ]
        
        chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
        chunks = chunker.chunk_documents(documents)
        
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.page_content) <= 200 + 50  # Allow some flexibility
            assert "chunk_index" in chunk.metadata
    
    def test_chunk_text(self):
        """Test raw text chunking"""
        text = "This is a test. " * 100
        
        chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk_text(text, metadata={"source": "raw"})
        
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.metadata["source"] == "raw"


class TestEmbeddingManager:
    """Tests for embedding generation"""
    
    @pytest.fixture
    def embedding_manager(self):
        return EmbeddingManager()
    
    def test_embed_text(self, embedding_manager):
        """Test single text embedding"""
        embedding = embedding_manager.embed_text("Hello world")
        
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert all(isinstance(x, float) for x in embedding)
    
    def test_embed_texts_batch(self, embedding_manager):
        """Test batch embedding"""
        texts = ["Hello", "World", "Test"]
        embeddings = embedding_manager.embed_texts(texts)
        
        assert len(embeddings) == 3
        assert all(len(e) == len(embeddings[0]) for e in embeddings)
    
    def test_embedding_dimension(self, embedding_manager):
        """Test embedding dimension is consistent"""
        dim = embedding_manager.get_embedding_dimension()
        embedding = embedding_manager.embed_text("Test")
        
        assert len(embedding) == dim


class TestVectorStore:
    """Tests for vector store operations"""
    
    @pytest.fixture
    def vector_store(self, tmp_path):
        return VectorStoreManager(
            collection_name="test_collection",
            persist_directory=tmp_path / "chroma"
        )
    
    def test_add_documents(self, vector_store):
        """Test adding documents"""
        documents = [
            Document(page_content="Test document 1", metadata={"source": "test1"}),
            Document(page_content="Test document 2", metadata={"source": "test2"})
        ]
        
        ids = vector_store.add_documents(documents)
        
        assert len(ids) == 2
        assert vector_store.count() == 2
    
    def test_similarity_search(self, vector_store):
        """Test similarity search"""
        documents = [
            Document(page_content="Python is a programming language", metadata={"topic": "python"}),
            Document(page_content="Machine learning is great", metadata={"topic": "ml"})
        ]
        
        vector_store.add_documents(documents)
        results = vector_store.similarity_search("programming", k=1)
        
        assert len(results) == 1
        assert "programming" in results[0].page_content.lower()
    
    def test_delete_documents(self, vector_store):
        """Test document deletion"""
        documents = [
            Document(page_content="Test", metadata={})
        ]
        
        ids = vector_store.add_documents(documents)
        assert vector_store.count() == 1
        
        vector_store.delete_documents(ids)
        assert vector_store.count() == 0


class TestRAGRetriever:
    """Tests for RAG retriever"""
    
    @pytest.fixture
    def retriever(self, tmp_path):
        vector_store = VectorStoreManager(
            collection_name="test_retriever",
            persist_directory=tmp_path / "chroma"
        )
        
        # Add test documents
        documents = [
            Document(page_content="Python is a programming language created by Guido van Rossum.", metadata={"topic": "python"}),
            Document(page_content="Machine learning uses algorithms to learn from data.", metadata={"topic": "ml"}),
            Document(page_content="Deep learning is a subset of machine learning using neural networks.", metadata={"topic": "dl"})
        ]
        vector_store.add_documents(documents)
        
        return RAGRetriever(vector_store=vector_store, use_reranking=False)
    
    def test_retrieve(self, retriever):
        """Test basic retrieval"""
        results = retriever.retrieve("What is Python?")
        
        assert len(results) > 0
        assert any("python" in doc.page_content.lower() for doc in results)
    
    def test_get_context(self, retriever):
        """Test context generation"""
        context = retriever.get_context("machine learning")
        
        assert isinstance(context, str)
        assert len(context) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
