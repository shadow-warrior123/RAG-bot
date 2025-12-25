"""
FastAPI Routes
API endpoints for the LLM-based Intelligent System
"""

import os
import uuid
import asyncio
from pathlib import Path
from typing import Optional, List
from datetime import datetime

from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks, Query
from fastapi.responses import StreamingResponse

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import settings
from src.rag.ingestion import DocumentIngestion, DocumentChunker
from src.rag.vectorstore import get_vector_store
from src.rag.retriever import get_retriever
from src.agents.graph import IntelligentAgent, get_agent
from src.agents.memory import get_memory, clear_session

from .schemas import (
    ChatRequest, ChatResponse, StreamChatRequest,
    DocumentUploadResponse, DocumentInfo, DocumentListResponse,
    DocumentDeleteRequest, DocumentDeleteResponse,
    QueryRequest, QueryResponse, QueryResult,
    HealthResponse, SystemSettings, UpdateSettingsRequest,
    ErrorResponse
)


router = APIRouter()

# Store for tracking uploaded documents
document_registry: dict = {}


# ===================
# Chat Endpoints
# ===================

@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Send a message to the AI agent",
    responses={500: {"model": ErrorResponse}}
)
async def chat(request: ChatRequest):
    """
    Send a message to the intelligent agent and receive a response.
    
    The agent uses:
    - RAG for document context (if enabled)
    - Multi-step reasoning via LangGraph
    - Tool invocation for calculations, searches, etc.
    - Conversation memory for context
    """
    try:
        # Get or create session
        session_id = request.session_id or str(uuid.uuid4())
        
        # Get agent
        agent = get_agent(session_id)
        agent.retrieval_enabled = request.use_rag
        
        # Get response
        response = agent.chat(request.message)
        
        # Get conversation history for sources
        memory = get_memory(session_id)
        
        return ChatResponse(
            response=response,
            session_id=session_id,
            sources=None,  # Would extract from retrieval
            tool_calls=None,  # Would extract from agent state
            timestamp=datetime.now()
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/chat/stream",
    tags=["Chat"],
    summary="Stream a response from the AI agent"
)
async def stream_chat(request: StreamChatRequest):
    """
    Stream a response from the agent token by token.
    Uses Server-Sent Events (SSE) for real-time streaming.
    """
    session_id = request.session_id or str(uuid.uuid4())
    agent = get_agent(session_id)
    
    async def generate():
        try:
            for chunk in agent.stream_chat(request.message):
                yield f"data: {chunk}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: Error: {str(e)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream"
    )


@router.delete(
    "/chat/session/{session_id}",
    tags=["Chat"],
    summary="Clear a chat session"
)
async def clear_chat_session(session_id: str):
    """Clear conversation history for a session."""
    clear_session(session_id)
    return {"message": f"Session {session_id} cleared"}


# ===================
# Document Endpoints
# ===================

@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    tags=["Documents"],
    summary="Upload a document for RAG"
)
async def upload_document(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload a document to be indexed for RAG retrieval.
    
    Supported formats:
    - PDF (.pdf)
    - Word Documents (.docx)
    - Text files (.txt)
    - Markdown (.md)
    """
    # Validate file type
    allowed_extensions = {'.pdf', '.docx', '.txt', '.md'}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    try:
        # Save file
        document_id = str(uuid.uuid4())
        file_path = settings.documents_dir / f"{document_id}_{file.filename}"
        
        content = await file.read()
        file_size = len(content)
        
        with open(file_path, "wb") as f:
            f.write(content)
        
        # Ingest and index document
        ingestion = DocumentIngestion()
        chunker = DocumentChunker()
        vector_store = get_vector_store()
        
        # Load and chunk
        documents = ingestion.load_document(file_path)
        chunks = chunker.chunk_documents(documents)
        
        # Add chunk IDs with document ID prefix
        chunk_ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        
        # Add metadata
        for chunk in chunks:
            chunk.metadata["document_id"] = document_id
            chunk.metadata["original_filename"] = file.filename
        
        # Add to vector store
        vector_store.add_documents(chunks, ids=chunk_ids)
        
        # Register document
        document_registry[document_id] = {
            "filename": file.filename,
            "file_path": str(file_path),
            "file_type": file_ext,
            "chunk_count": len(chunks),
            "upload_time": datetime.now().isoformat()
        }
        
        return DocumentUploadResponse(
            success=True,
            message="Document uploaded and indexed successfully",
            document_id=document_id,
            filename=file.filename,
            chunks_created=len(chunks),
            file_size=file_size
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
    summary="List all indexed documents"
)
async def list_documents():
    """List all documents that have been uploaded and indexed."""
    documents = []
    for doc_id, info in document_registry.items():
        documents.append(DocumentInfo(
            document_id=doc_id,
            filename=info["filename"],
            file_type=info["file_type"],
            chunk_count=info["chunk_count"],
            upload_time=datetime.fromisoformat(info["upload_time"])
        ))
    
    return DocumentListResponse(
        total_documents=len(documents),
        documents=documents
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    tags=["Documents"],
    summary="Delete an indexed document"
)
async def delete_document(document_id: str):
    """Delete a document and its chunks from the index."""
    if document_id not in document_registry:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        # Delete from vector store
        vector_store = get_vector_store()
        vector_store.delete_by_filter({"document_id": document_id})
        
        # Delete file
        info = document_registry[document_id]
        file_path = Path(info["file_path"])
        if file_path.exists():
            file_path.unlink()
        
        # Remove from registry
        del document_registry[document_id]
        
        return DocumentDeleteResponse(
            success=True,
            message="Document deleted successfully"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ===================
# Query Endpoints
# ===================

@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["Query"],
    summary="Direct RAG query"
)
async def direct_query(request: QueryRequest):
    """
    Perform a direct RAG query without agent processing.
    Returns the most relevant document chunks.
    """
    try:
        retriever = get_retriever()
        documents = retriever.retrieve(
            request.query,
            filter=request.filter
        )
        
        results = []
        for doc in documents[:request.top_k]:
            results.append(QueryResult(
                content=doc.page_content,
                source=doc.metadata.get("filename", "Unknown"),
                score=doc.metadata.get("rerank_score", doc.metadata.get("score", 0.0)),
                metadata=doc.metadata
            ))
        
        return QueryResponse(
            query=request.query,
            results=results,
            total_results=len(results)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ===================
# System Endpoints
# ===================

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check"
)
async def health_check():
    """Check the health of the system and its components."""
    from src import __version__
    
    # Check components
    components = {}
    
    # Vector store
    try:
        vs = get_vector_store()
        components["vector_store"] = f"healthy ({vs.count()} documents)"
    except:
        components["vector_store"] = "unhealthy"
    
    # RAG
    try:
        retriever = get_retriever()
        components["retriever"] = "healthy"
    except:
        components["retriever"] = "unhealthy"
    
    return HealthResponse(
        status="healthy",
        version=__version__,
        components=components
    )


@router.get(
    "/settings",
    response_model=SystemSettings,
    tags=["System"],
    summary="Get system settings"
)
async def get_settings():
    """Get current system configuration."""
    return SystemSettings(
        model_name=settings.model_name,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k_results=settings.top_k_results,
        rag_enabled=True,
        reranking_enabled=True
    )


@router.get(
    "/stats",
    tags=["System"],
    summary="Get system statistics"
)
async def get_stats():
    """Get system usage statistics."""
    vs = get_vector_store()
    
    return {
        "total_documents": len(document_registry),
        "total_chunks": vs.count(),
        "active_sessions": len(document_registry),  # Would track separately
        "uptime": "N/A"  # Would track separately
    }
