"""
Pydantic Schemas for API Request/Response Models
Type-safe data validation for the FastAPI endpoints
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


# ===================
# Chat Schemas
# ===================

class ChatRequest(BaseModel):
    """Request schema for chat endpoint"""
    message: str = Field(..., description="User's message or question")
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
    use_rag: bool = Field(True, description="Whether to use RAG for context retrieval")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "What are the key points in the uploaded document?",
                "session_id": "user-session-123",
                "use_rag": True
            }
        }


class ChatResponse(BaseModel):
    """Response schema for chat endpoint"""
    response: str = Field(..., description="Agent's response")
    session_id: str = Field(..., description="Session ID for continuation")
    sources: Optional[List[str]] = Field(None, description="Source documents used")
    tool_calls: Optional[List[Dict[str, Any]]] = Field(None, description="Tools used during response generation")
    timestamp: datetime = Field(default_factory=datetime.now)


class StreamChatRequest(BaseModel):
    """Request schema for streaming chat endpoint"""
    message: str = Field(..., description="User's message")
    session_id: Optional[str] = Field(None, description="Session ID")


# ===================
# Document Schemas
# ===================

class DocumentUploadResponse(BaseModel):
    """Response schema for document upload"""
    success: bool
    message: str
    document_id: str
    filename: str
    chunks_created: int
    file_size: int


class DocumentInfo(BaseModel):
    """Information about an indexed document"""
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    upload_time: datetime


class DocumentListResponse(BaseModel):
    """Response schema for listing documents"""
    total_documents: int
    documents: List[DocumentInfo]


class DocumentDeleteRequest(BaseModel):
    """Request to delete a document"""
    document_id: str


class DocumentDeleteResponse(BaseModel):
    """Response for document deletion"""
    success: bool
    message: str


# ===================
# Query Schemas
# ===================

class QueryRequest(BaseModel):
    """Direct RAG query request"""
    query: str = Field(..., description="Search query")
    top_k: Optional[int] = Field(5, description="Number of results to return")
    filter: Optional[Dict[str, Any]] = Field(None, description="Metadata filters")


class QueryResult(BaseModel):
    """Single query result"""
    content: str
    source: str
    score: float
    metadata: Dict[str, Any]


class QueryResponse(BaseModel):
    """Response for direct RAG query"""
    query: str
    results: List[QueryResult]
    total_results: int


# ===================
# Health Schemas
# ===================

class HealthResponse(BaseModel):
    """Health check response"""
    status: str = "healthy"
    version: str
    components: Dict[str, str]


# ===================
# Settings Schemas
# ===================

class SystemSettings(BaseModel):
    """System settings response"""
    model_name: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k_results: int
    rag_enabled: bool
    reranking_enabled: bool


class UpdateSettingsRequest(BaseModel):
    """Request to update settings"""
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    top_k_results: Optional[int] = None
    reranking_enabled: Optional[bool] = None


# ===================
# Error Schemas
# ===================

class ErrorResponse(BaseModel):
    """Standard error response"""
    error: str
    detail: Optional[str] = None
    status_code: int
