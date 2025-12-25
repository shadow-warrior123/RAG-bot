"""
Gradio Demo Interface
Interactive UI for the LLM-Based Intelligent System
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

import gradio as gr
from typing import List, Generator
import uuid

from config import settings
from src.agents.graph import IntelligentAgent, get_agent
from src.agents.memory import get_memory, clear_session
from src.rag.ingestion import DocumentIngestion, DocumentChunker
from src.rag.vectorstore import get_vector_store


# =====================
# Global State
# =====================
_current_session_id = str(uuid.uuid4())


def get_session_id():
    global _current_session_id
    return _current_session_id


def reset_session():
    global _current_session_id
    if _current_session_id:
        clear_session(_current_session_id)
    _current_session_id = str(uuid.uuid4())
    return "🔄 Session reset"


# =====================
# Chat Function
# =====================

def chat_fn(message: str, history: List[dict]) -> str:
    """
    Process a chat message and return response.
    Uses ChatInterface which handles the format automatically.
    """
    if not message.strip():
        return "Please enter a message."
    
    try:
        session_id = get_session_id()
        agent = get_agent(session_id)
        agent.retrieval_enabled = True  # Enable RAG by default
        
        response = agent.chat(message)
        return response
    
    except Exception as e:
        return f"Error: {str(e)}"


# =====================
# Document Functions
# =====================

def upload_document(file) -> str:
    """Upload and index a document."""
    if file is None:
        return "❌ No file selected"
    
    try:
        file_path = Path(file.name)
        
        # Load document
        ingestion = DocumentIngestion()
        documents = ingestion.load_document(file_path)
        
        # Chunk
        chunker = DocumentChunker()
        chunks = chunker.chunk_documents(documents)
        
        # Add to vector store
        vector_store = get_vector_store()
        
        # Add document ID metadata
        doc_id = str(uuid.uuid4())
        for chunk in chunks:
            chunk.metadata["document_id"] = doc_id
        
        vector_store.add_documents(chunks)
        
        return f"✅ Successfully indexed: {file_path.name}\n📄 Created {len(chunks)} chunks"
    
    except Exception as e:
        return f"❌ Error: {str(e)}"


def list_documents() -> str:
    """List all indexed documents"""
    try:
        vector_store = get_vector_store()
        count = vector_store.count()
        return f"📚 Total indexed chunks: {count}"
    except Exception as e:
        return f"❌ Error: {str(e)}"


def clear_documents() -> str:
    """Clear all indexed documents"""
    try:
        vector_store = get_vector_store()
        vector_store.reset()
        return "🗑️ All documents cleared"
    except Exception as e:
        return f"❌ Error: {str(e)}"


# =====================
# Build Interface
# =====================

def create_demo() -> gr.Blocks:
    """Create the Gradio demo interface"""
    
    with gr.Blocks(
        title="LLM Intelligent System",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate"
        )
    ) as demo:
        
        # Header
        gr.Markdown(
            """
            # 🤖 LLM-Based Intelligent System
            ### RAG + LangGraph Agentic Workflow
            
            **Instructions:**
            1. First, upload your documents in the **📄 Documents** tab
            2. Then chat with the AI in the **💬 Chat** tab - it will use your documents!
            """
        )
        
        with gr.Tabs():
            # =====================
            # Chat Tab
            # =====================
            with gr.TabItem("💬 Chat"):
                gr.ChatInterface(
                    fn=chat_fn,
                    title="Chat with AI",
                    description="Ask questions about your uploaded documents",
                    examples=[
                        "What is machine learning?",
                        "Explain reinforcement learning",
                        "What are the types of neural networks?",
                        "Calculate: 25 * 4 + 10"
                    ]
                )
                
                with gr.Row():
                    reset_btn = gr.Button("🔄 Reset Session", size="sm")
                    reset_status = gr.Textbox(label="", show_label=False, interactive=False)
                
                reset_btn.click(reset_session, outputs=[reset_status])
            
            # =====================
            # Documents Tab
            # =====================
            with gr.TabItem("📄 Documents"):
                gr.Markdown("### Upload Documents for RAG")
                
                with gr.Row():
                    with gr.Column():
                        file_upload = gr.File(
                            label="Upload Document",
                            file_types=[".pdf", ".docx", ".txt", ".md"]
                        )
                        upload_btn = gr.Button("📤 Upload & Index", variant="primary")
                        upload_status = gr.Textbox(
                            label="Upload Status",
                            interactive=False,
                            lines=3
                        )
                    
                    with gr.Column():
                        gr.Markdown("""
                        #### Supported Formats
                        - 📕 PDF (`.pdf`)
                        - 📘 Word (`.docx`)
                        - 📝 Text (`.txt`)
                        - 📋 Markdown (`.md`)
                        
                        #### How it works
                        1. Upload your document
                        2. System chunks and embeds the content
                        3. Ask questions in the Chat tab
                        """)
                
                gr.Markdown("---")
                
                with gr.Row():
                    list_btn = gr.Button("📋 List Documents")
                    clear_docs_btn = gr.Button("🗑️ Clear All", variant="stop")
                
                docs_status = gr.Textbox(
                    label="Document Status",
                    interactive=False
                )
                
                # Document handlers
                upload_btn.click(
                    upload_document,
                    inputs=[file_upload],
                    outputs=[upload_status]
                )
                
                list_btn.click(list_documents, outputs=[docs_status])
                clear_docs_btn.click(clear_documents, outputs=[docs_status])
            
            # =====================
            # Settings Tab
            # =====================
            with gr.TabItem("⚙️ Settings"):
                gr.Markdown("### System Configuration")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown(f"""
                        #### Current Settings
                        - **Model**: `{settings.model_name}`
                        - **Embedding**: `{settings.embedding_model}`
                        - **Chunk Size**: {settings.chunk_size}
                        - **Top-K Results**: {settings.top_k_results}
                        """)
                    
                    with gr.Column():
                        gr.Markdown("""
                        #### Features
                        - ✅ RAG Retrieval (ChromaDB)
                        - ✅ Re-ranking
                        - ✅ Multi-step Reasoning
                        - ✅ Tool Invocation
                        - ✅ Conversation Memory
                        """)
                
                gr.Markdown("""
                ---
                ### About
                This demo showcases:
                - **RAG Pipeline**: Document → Chunks → Embeddings → ChromaDB
                - **LangGraph Agent**: Multi-step reasoning with tool use
                - **Tools**: RAG Search, Calculator, Summarize
                """)
        
        gr.Markdown(
            """
            ---
            Built with LangChain, LangGraph, ChromaDB, and Gradio
            """
        )
    
    return demo


# =====================
# Main Entry Point
# =====================

def main():
    """Launch the Gradio demo"""
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()
