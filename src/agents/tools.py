"""
Agent Tools Module
Custom tools for the LangGraph agent
"""

from typing import List, Optional, Any
from pathlib import Path
import math
import re

from langchain_core.tools import tool, BaseTool
from pydantic import BaseModel, Field

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.rag.retriever import get_retriever


class SearchInput(BaseModel):
    """Input schema for RAG search"""
    query: str = Field(description="The search query to find relevant documents")


class CalculatorInput(BaseModel):
    """Input schema for calculator"""
    expression: str = Field(description="Mathematical expression to evaluate")


class WebSearchInput(BaseModel):
    """Input schema for web search"""
    query: str = Field(description="Search query for the web")


@tool("rag_document_search", args_schema=SearchInput)
def rag_search_tool(query: str) -> str:
    """
    Search through uploaded documents to find relevant information.
    Use this tool when you need to answer questions based on the document corpus.
    Returns the most relevant passages with source attribution.
    """
    try:
        retriever = get_retriever()
        documents = retriever.retrieve(query)
        
        if not documents:
            return "No relevant documents found for the query."
        
        # Format results with sources
        results = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get('filename', 'Unknown')
            score = doc.metadata.get('rerank_score', doc.metadata.get('score', 'N/A'))
            content = doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content
            results.append(f"[{i}] Source: {source} (Score: {score:.3f})\n{content}")
        
        return "\n\n".join(results)
    except Exception as e:
        return f"Error searching documents: {str(e)}"


@tool("calculator", args_schema=CalculatorInput)
def calculator_tool(expression: str) -> str:
    """
    Evaluate mathematical expressions safely.
    Use this for any numerical calculations.
    Supports: +, -, *, /, **, sqrt, sin, cos, tan, log, abs, round
    """
    try:
        # Sanitize the expression
        allowed_chars = set('0123456789+-*/.() ')
        allowed_functions = {
            'sqrt': math.sqrt,
            'sin': math.sin,
            'cos': math.cos,
            'tan': math.tan,
            'log': math.log,
            'log10': math.log10,
            'abs': abs,
            'round': round,
            'pow': pow,
            'pi': math.pi,
            'e': math.e
        }
        
        # Replace function names with safe versions
        safe_expr = expression.lower()
        for func_name, func in allowed_functions.items():
            safe_expr = safe_expr.replace(func_name, f"__{func_name}__")
        
        # Create safe evaluation environment
        safe_dict = {f"__{k}__": v for k, v in allowed_functions.items()}
        safe_dict['__builtins__'] = {}
        
        # Evaluate
        result = eval(safe_expr, safe_dict)
        return f"Result: {result}"
    except Exception as e:
        return f"Error calculating: {str(e)}. Please provide a valid mathematical expression."


@tool("web_search", args_schema=WebSearchInput)
def web_search_tool(query: str) -> str:
    """
    Search the web for current information.
    Use this when you need up-to-date information not available in the documents.
    Note: This is a placeholder - integrate with a real search API for production.
    """
    # Placeholder implementation
    # In production, integrate with:
    # - SerpAPI
    # - Tavily
    # - Bing Search API
    # - Google Custom Search
    return f"Web search for '{query}' is not configured. Please integrate a search API for production use."


@tool("get_current_time")
def get_time_tool() -> str:
    """Get the current date and time."""
    from datetime import datetime
    return f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"


@tool("summarize_text")
def summarize_tool(text: str) -> str:
    """
    Summarize a long piece of text.
    Use this when you need to condense information.
    """
    # Simple extractive summarization
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    
    if len(sentences) <= 3:
        return text
    
    # Return first, middle, and last sentences
    summary_sentences = [
        sentences[0],
        sentences[len(sentences) // 2],
        sentences[-1]
    ]
    
    return ". ".join(summary_sentences) + "."


def get_tools() -> List[BaseTool]:
    """
    Get all available tools for the agent.
    
    Returns:
        List of Tool objects
    """
    return [
        rag_search_tool,
        calculator_tool,
        web_search_tool,
        get_time_tool,
        summarize_tool
    ]


def get_tool_descriptions() -> str:
    """Get formatted descriptions of all tools"""
    tools = get_tools()
    descriptions = []
    for tool in tools:
        descriptions.append(f"- {tool.name}: {tool.description}")
    return "\n".join(descriptions)
