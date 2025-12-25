# LLM-Based Intelligent System with RAG & LangGraph

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-teal.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)

**A production-ready intelligent document QA system showcasing modern AI/ML engineering**

[Features](#-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start) • [API](#-api-reference) • [Training](#-lora-fine-tuning)

</div>

---

## 🎯 Features

### 📚 Retrieval-Augmented Generation (RAG)
- Multi-format document ingestion (PDF, DOCX, TXT, Markdown)
- Semantic chunking with configurable overlap
- ChromaDB vector storage with persistent indexing
- Cross-encoder re-ranking for improved relevance

### 🤖 LangGraph Agentic Workflows
- Multi-step reasoning with state management
- Tool invocation (calculator, document search, web search)
- Conversation memory with windowed history
- Conditional routing and error handling

### 🧠 LoRA Fine-tuning
- Parameter-efficient fine-tuning with PEFT
- 4-bit/8-bit quantization support
- Preset configurations (minimal, small, medium, large)
- Training pipeline with early stopping

### 🚀 Production Deployment
- FastAPI with async endpoints
- Docker multi-stage builds
- GPU support configuration
- Health checks and monitoring

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client Layer                              │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐  │
│  │  Gradio UI   │  │  REST Client  │  │   Swagger Docs       │  │
│  └──────────────┘  └───────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       FastAPI Layer                              │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐  │
│  │  /chat       │  │  /documents   │  │   /query             │  │
│  └──────────────┘  └───────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    LangGraph Agent                               │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐  │
│  │  Reasoning   │──│  Tool Exec    │──│   Response Gen       │  │
│  │    Node      │  │    Node       │  │      Node            │  │
│  └──────────────┘  └───────────────┘  └──────────────────────┘  │
│                              │                                   │
│  ┌───────────────────────────┼───────────────────────────────┐  │
│  │                      Tools                                 │  │
│  │  📚 RAG Search  │  🔢 Calculator  │  🌐 Web Search        │  │
│  └────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      RAG Pipeline                                │
│  ┌──────────────┐  ┌───────────────┐  ┌──────────────────────┐  │
│  │  Ingestion   │──│  Embeddings   │──│   ChromaDB           │  │
│  │  & Chunking  │  │  (MiniLM)     │  │   Vector Store       │  │
│  └──────────────┘  └───────────────┘  └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Model Layer                                │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │        LLM (HuggingFace) + LoRA Adapter                  │   │
│  │        Quantization: 4-bit / 8-bit / FP16                │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker (optional)
- CUDA GPU (optional, for faster inference)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/llm-intelligent-system.git
cd llm-intelligent-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your settings
# Optional: Add OpenAI API key or HuggingFace token
```

### Run the API

```bash
# Development mode
python -m src.main

# Or with uvicorn directly
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

### Run the Demo UI

```bash
python ui/app.py
```

### Docker Deployment

```bash
# Production
docker-compose up -d

# Development (with hot reload)
docker-compose --profile dev up

# With GPU support
docker-compose --profile gpu up
```

---

## 📖 API Reference

### Chat Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/chat` | Send message to agent |
| POST | `/api/v1/chat/stream` | Stream response (SSE) |
| DELETE | `/api/v1/chat/session/{id}` | Clear session |

### Document Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/documents/upload` | Upload document |
| GET | `/api/v1/documents` | List documents |
| DELETE | `/api/v1/documents/{id}` | Delete document |

### Query Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/query` | Direct RAG query |

### Example Request

```python
import requests

# Upload a document
with open("document.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/documents/upload",
        files={"file": f}
    )

# Chat with the agent
response = requests.post(
    "http://localhost:8000/api/v1/chat",
    json={
        "message": "Summarize the key points from the document",
        "use_rag": True
    }
)
print(response.json()["response"])
```

---

## 🎓 LoRA Fine-tuning

### Training

```bash
# Basic training with a dataset
python training/train_lora.py \
    --model "microsoft/DialoGPT-medium" \
    --train-file "data/train.json" \
    --output "./models/my_adapter" \
    --epochs 3 \
    --lora-preset medium

# Training with HuggingFace dataset
python training/train_lora.py \
    --dataset "squad" \
    --output "./models/squad_adapter" \
    --lora-preset small
```

### LoRA Presets

| Preset | Rank (r) | Alpha | Parameters |
|--------|----------|-------|------------|
| minimal | 4 | 8 | ~0.1% |
| small | 8 | 16 | ~0.2% |
| medium | 16 | 32 | ~0.5% |
| large | 32 | 64 | ~1.0% |
| full | 64 | 128 | ~2.0% |

---

## 📁 Project Structure

```
llm-intelligent-system/
├── config/
│   └── config.py           # Configuration management
├── src/
│   ├── main.py             # FastAPI entry point
│   ├── rag/
│   │   ├── ingestion.py    # Document loading
│   │   ├── embeddings.py   # Embedding generation
│   │   ├── vectorstore.py  # ChromaDB operations
│   │   └── retriever.py    # RAG retrieval
│   ├── agents/
│   │   ├── graph.py        # LangGraph workflow
│   │   ├── nodes.py        # Agent nodes
│   │   ├── tools.py        # Custom tools
│   │   └── memory.py       # Conversation memory
│   ├── models/
│   │   ├── llm.py          # LLM wrapper
│   │   └── lora_config.py  # LoRA configuration
│   └── api/
│       ├── routes.py       # API endpoints
│       └── schemas.py      # Pydantic models
├── training/
│   └── train_lora.py       # LoRA training script
├── ui/
│   └── app.py              # Gradio demo
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 🛠️ Technology Stack

| Category | Technology |
|----------|------------|
| **LLM Framework** | LangChain, LangGraph |
| **Vector Database** | ChromaDB |
| **Embeddings** | sentence-transformers |
| **Fine-tuning** | PEFT (LoRA) |
| **API** | FastAPI, Uvicorn |
| **UI** | Gradio |
| **Deployment** | Docker, Docker Compose |

---

## 📊 Resume Highlights

This project demonstrates:

| Skill | Evidence |
|-------|----------|
| **RAG Architecture** | Custom retrieval pipeline with semantic chunking and cross-encoder re-ranking |
| **Agentic AI** | LangGraph StateGraph with multi-step reasoning, conditional routing, and tool invocation |
| **MLOps** | LoRA fine-tuning with PEFT, quantization (4-bit/8-bit), training pipeline |
| **API Development** | Production FastAPI with async endpoints, streaming, Pydantic validation |
| **DevOps** | Docker multi-stage builds, GPU support, health checks |
| **Software Engineering** | Clean architecture, typed Python, modular design |

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with ❤️ using LangChain, LangGraph, ChromaDB, and FastAPI
</div>
