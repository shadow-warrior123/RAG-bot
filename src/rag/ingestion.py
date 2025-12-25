"""
Document Ingestion & Chunking Module
Handles loading and splitting documents for RAG pipeline
"""

import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader
)
from langchain_core.documents import Document

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import settings


@dataclass
class DocumentMetadata:
    """Metadata for an ingested document"""
    filename: str
    file_path: str
    file_type: str
    file_hash: str
    chunk_count: int
    total_chars: int


class DocumentIngestion:
    """
    Multi-format document loader supporting PDF, DOCX, TXT, and Markdown files.
    
    Features:
    - Automatic file type detection
    - Metadata extraction
    - File deduplication via hashing
    """
    
    SUPPORTED_EXTENSIONS = {
        '.pdf': PyPDFLoader,
        '.docx': Docx2txtLoader,
        '.txt': TextLoader,
        '.md': UnstructuredMarkdownLoader
    }
    
    def __init__(self, documents_dir: Optional[Path] = None):
        """
        Initialize the document ingestion system.
        
        Args:
            documents_dir: Directory for document storage
        """
        self.documents_dir = documents_dir or settings.documents_dir
        self.processed_hashes: set = set()
    
    def _compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA-256 hash of a file for deduplication"""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()
    
    def _get_loader(self, file_path: Path):
        """Get the appropriate loader for a file type"""
        ext = file_path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {ext}")
        return self.SUPPORTED_EXTENSIONS[ext](str(file_path))
    
    def load_document(self, file_path: str | Path) -> List[Document]:
        """
        Load a single document from file path.
        
        Args:
            file_path: Path to the document
            
        Returns:
            List of Document objects with content and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        # Compute hash for deduplication
        file_hash = self._compute_file_hash(file_path)
        
        # Load document
        loader = self._get_loader(file_path)
        documents = loader.load()
        
        # Enhance metadata
        for doc in documents:
            doc.metadata.update({
                "source": str(file_path),
                "filename": file_path.name,
                "file_type": file_path.suffix.lower(),
                "file_hash": file_hash
            })
        
        self.processed_hashes.add(file_hash)
        return documents
    
    def load_directory(self, directory: Optional[Path] = None) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            directory: Directory to scan (defaults to documents_dir)
            
        Returns:
            List of all loaded documents
        """
        directory = directory or self.documents_dir
        all_documents = []
        
        for ext in self.SUPPORTED_EXTENSIONS.keys():
            for file_path in directory.glob(f"*{ext}"):
                try:
                    docs = self.load_document(file_path)
                    all_documents.extend(docs)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        return all_documents
    
    def is_duplicate(self, file_path: Path) -> bool:
        """Check if a document has already been processed"""
        file_hash = self._compute_file_hash(file_path)
        return file_hash in self.processed_hashes


class DocumentChunker:
    """
    Smart document chunking with configurable strategies.
    
    Features:
    - Recursive text splitting for better semantic boundaries
    - Configurable chunk size and overlap
    - Metadata preservation
    """
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize the document chunker.
        
        Args:
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks
            separators: Custom separators for splitting
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        # Default separators prioritize semantic boundaries
        self.separators = separators or [
            "\n\n",  # Paragraphs
            "\n",    # Lines
            ". ",    # Sentences
            " ",     # Words
            ""       # Characters
        ]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of chunked documents with preserved metadata
        """
        chunks = self.text_splitter.split_documents(documents)
        
        # Add chunk-specific metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_size"] = len(chunk.page_content)
        
        return chunks
    
    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[Document]:
        """
        Split raw text into chunks.
        
        Args:
            text: Raw text to chunk
            metadata: Optional metadata to attach
            
        Returns:
            List of Document chunks
        """
        texts = self.text_splitter.split_text(text)
        
        return [
            Document(
                page_content=t,
                metadata={
                    **(metadata or {}),
                    "chunk_index": i,
                    "chunk_size": len(t)
                }
            )
            for i, t in enumerate(texts)
        ]


def ingest_documents(
    file_paths: Optional[List[str | Path]] = None,
    directory: Optional[Path] = None,
    chunk: bool = True
) -> List[Document]:
    """
    High-level function to ingest and optionally chunk documents.
    
    Args:
        file_paths: Specific files to ingest
        directory: Directory to scan for documents
        chunk: Whether to chunk the documents
        
    Returns:
        List of processed Document objects
    """
    ingestion = DocumentIngestion()
    chunker = DocumentChunker()
    
    documents = []
    
    if file_paths:
        for path in file_paths:
            docs = ingestion.load_document(path)
            documents.extend(docs)
    
    if directory:
        docs = ingestion.load_directory(directory)
        documents.extend(docs)
    
    if not file_paths and not directory:
        # Default: load from configured documents directory
        documents = ingestion.load_directory()
    
    if chunk:
        documents = chunker.chunk_documents(documents)
    
    return documents
