"""
FastAPI Application Entry Point
LLM-Based Intelligent System with RAG & LangGraph
"""

import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config import settings
from src.api.routes import router


# Application metadata
APP_TITLE = "LLM-Based Intelligent System"
APP_DESCRIPTION = """
## 🚀 Intelligent Document QA System with RAG & Agentic Workflows

This API provides:
- **Chat**: Conversational AI with multi-step reasoning
- **RAG**: Context-aware retrieval from uploaded documents
- **Tools**: Calculator, web search, document search
- **Memory**: Persistent conversation history

### Architecture
- **LangGraph**: Agentic workflows with state management
- **ChromaDB**: Vector storage for document embeddings
- **LoRA**: Fine-tuned models for domain-specific tasks

### Quick Start
1. Upload documents via `/documents/upload`
2. Start chatting via `/chat`
3. Query documents directly via `/query`
"""
APP_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    print("=" * 60)
    print(f"Starting {APP_TITLE} v{APP_VERSION}")
    print("=" * 60)
    
    # Ensure directories exist
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Documents directory: {settings.documents_dir}")
    print(f"Vector store: {settings.chroma_path}")
    print(f"Model: {settings.model_name}")
    print(f"Embedding model: {settings.embedding_model}")
    
    yield
    
    # Shutdown
    print("Shutting down...")


# Create FastAPI application
app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(router, prefix="/api/v1")


# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": APP_TITLE,
        "version": APP_VERSION,
        "documentation": "/docs",
        "health": "/api/v1/health"
    }


def main():
    """Run the application with uvicorn"""
    uvicorn.run(
        "src.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        workers=1
    )


if __name__ == "__main__":
    main()
