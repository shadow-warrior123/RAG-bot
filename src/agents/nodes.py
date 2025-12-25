"""
Agent Nodes Module
Individual processing nodes for the LangGraph workflow
"""

from typing import Dict, List, Any, Optional, Literal
from pathlib import Path

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import BaseTool

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from .tools import get_tools
from .memory import ConversationMemory, get_memory


# Node type hints
NodeOutput = Dict[str, Any]


def reasoning_node(state: Dict[str, Any]) -> NodeOutput:
    """
    Multi-step reasoning node.
    Analyzes the query and decides what actions to take.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with reasoning results
    """
    query = state.get("query", "")
    messages = state.get("messages", [])
    context = state.get("context", "")
    iteration = state.get("iteration", 0)
    
    # Get memory
    session_id = state.get("session_id", "default")
    memory = get_memory(session_id)
    
    # Build reasoning prompt
    tools = get_tools()
    tool_descriptions = "\n".join([f"- {t.name}: {t.description}" for t in tools])
    
    reasoning_prompt = f"""You are an intelligent assistant that can reason through complex queries step by step.

Available Tools:
{tool_descriptions}

Conversation Context:
{memory.get_full_context() if len(memory) > 0 else "No previous conversation."}

{"Retrieved Context:" + chr(10) + context if context else "No document context available."}

Current Query: {query}

Think through this step by step:
1. What is the user asking?
2. Do I need to use any tools to answer this?
3. What information do I need?
4. How should I structure my response?

Based on your reasoning, decide:
- If you need to use a tool, specify which tool and the input
- If you can answer directly, provide the answer
- If you need more information, ask clarifying questions

Provide your thought process and decision."""

    # In a real implementation, this would call the LLM
    # For now, we'll use simple keyword matching to demonstrate the flow
    thought_process = analyze_query(query, tools)
    
    return {
        **state,
        "thought_process": thought_process,
        "reasoning_prompt": reasoning_prompt,
        "iteration": iteration + 1,
        "next_action": thought_process.get("action", "respond")
    }


def tool_executor_node(state: Dict[str, Any]) -> NodeOutput:
    """
    Executes tools based on the reasoning node's decision.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with tool results
    """
    thought_process = state.get("thought_process", {})
    tool_name = thought_process.get("tool_name")
    tool_input = thought_process.get("tool_input", "")
    
    if not tool_name:
        return {
            **state,
            "tool_result": None,
            "tool_error": "No tool specified"
        }
    
    # Get the tool
    tools = get_tools()
    tool_map = {t.name: t for t in tools}
    
    if tool_name not in tool_map:
        return {
            **state,
            "tool_result": None,
            "tool_error": f"Unknown tool: {tool_name}"
        }
    
    # Execute the tool
    try:
        tool = tool_map[tool_name]
        result = tool.invoke(tool_input)
        return {
            **state,
            "tool_result": result,
            "tool_error": None,
            "tool_history": state.get("tool_history", []) + [{
                "tool": tool_name,
                "input": tool_input,
                "result": result
            }]
        }
    except Exception as e:
        return {
            **state,
            "tool_result": None,
            "tool_error": str(e)
        }


def response_node(state: Dict[str, Any]) -> NodeOutput:
    """
    Generates the final response to the user.
    Synthesizes all gathered information into a coherent answer.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with final response
    """
    query = state.get("query", "")
    thought_process = state.get("thought_process", {})
    tool_result = state.get("tool_result")
    tool_history = state.get("tool_history", [])
    context = state.get("context", "")
    
    # Get memory
    session_id = state.get("session_id", "default")
    memory = get_memory(session_id)
    
    # Build response synthesis prompt
    synthesis_prompt = f"""Based on the following information, provide a helpful response to the user.

Original Query: {query}

{"Tool Results:" + chr(10) + format_tool_history(tool_history) if tool_history else ""}

{"Document Context:" + chr(10) + context if context else ""}

Thinking: {thought_process.get("reasoning", "")}

Provide a clear, informative, and helpful response. If you used information from documents, cite the sources. If calculations were performed, show the work."""

    # Generate response (placeholder - would use LLM in production)
    response = generate_response(query, thought_process, tool_result, context, tool_history)
    
    # Update memory
    memory.add_human_message(query)
    memory.add_ai_message(response)
    
    return {
        **state,
        "response": response,
        "synthesis_prompt": synthesis_prompt,
        "complete": True
    }


def analyze_query(query: str, tools: List[BaseTool]) -> Dict[str, Any]:
    """
    Simple query analysis to determine what action to take.
    In production, this would use an LLM.
    
    Args:
        query: User query
        tools: Available tools
        
    Returns:
        Analysis results with recommended action
    """
    query_lower = query.lower()
    
    # Check for calculation requests
    calc_keywords = ['calculate', 'compute', 'what is', 'how much', '+', '-', '*', '/', 'sum', 'multiply']
    if any(kw in query_lower for kw in calc_keywords) and any(c.isdigit() for c in query):
        # Extract potential expression
        import re
        numbers = re.findall(r'[\d\.\+\-\*\/\(\)\s]+', query)
        expression = ''.join(numbers).strip()
        
        return {
            "action": "use_tool",
            "tool_name": "calculator",
            "tool_input": expression if expression else query,
            "reasoning": "Query contains mathematical expression"
        }
    
    # Check for document search requests
    doc_keywords = ['document', 'file', 'search', 'find', 'look up', 'what does', 'according to', 'in the']
    if any(kw in query_lower for kw in doc_keywords):
        return {
            "action": "use_tool",
            "tool_name": "rag_document_search",
            "tool_input": query,
            "reasoning": "Query is about document content"
        }
    
    # Check for time requests
    time_keywords = ['time', 'date', 'today', 'now', 'current']
    if any(kw in query_lower for kw in time_keywords):
        return {
            "action": "use_tool",
            "tool_name": "get_current_time",
            "tool_input": "",
            "reasoning": "Query is about current time"
        }
    
    # Check for web search requests
    web_keywords = ['latest', 'news', 'current events', 'recent', 'update']
    if any(kw in query_lower for kw in web_keywords):
        return {
            "action": "use_tool",
            "tool_name": "web_search",
            "tool_input": query,
            "reasoning": "Query requires up-to-date information"
        }
    
    # Default: try document search first, then respond directly
    return {
        "action": "use_tool",
        "tool_name": "rag_document_search",
        "tool_input": query,
        "reasoning": "Attempting to find relevant context in documents"
    }


def format_tool_history(tool_history: List[Dict]) -> str:
    """Format tool execution history for the response prompt"""
    if not tool_history:
        return ""
    
    parts = []
    for entry in tool_history:
        parts.append(f"Tool: {entry['tool']}")
        parts.append(f"Input: {entry['input']}")
        parts.append(f"Result: {entry['result']}")
        parts.append("---")
    
    return "\n".join(parts)


def generate_response(
    query: str,
    thought_process: Dict,
    tool_result: Any,
    context: str,
    tool_history: List[Dict]
) -> str:
    """
    Generate a response based on all gathered information.
    In production, this would use an LLM.
    
    Args:
        query: Original query
        thought_process: Reasoning results
        tool_result: Latest tool result
        context: Document context
        tool_history: History of tool executions
        
    Returns:
        Generated response
    """
    # Build response based on available information
    response_parts = []
    
    # Include tool results
    if tool_history:
        for entry in tool_history:
            if entry['tool'] == 'rag_document_search':
                response_parts.append(f"Based on the documents:\n\n{entry['result']}")
            elif entry['tool'] == 'calculator':
                response_parts.append(f"Calculation: {entry['result']}")
            elif entry['tool'] == 'get_current_time':
                response_parts.append(entry['result'])
            elif entry['tool'] == 'web_search':
                response_parts.append(f"Web search: {entry['result']}")
    
    if response_parts:
        return "\n\n".join(response_parts)
    else:
        return f"I understand you're asking about: {query}. However, I couldn't find specific information in the available documents. Could you please provide more context or upload relevant documents?"


def should_continue(state: Dict[str, Any]) -> Literal["tools", "respond", "end"]:
    """
    Routing function to determine the next step in the workflow.
    
    Args:
        state: Current agent state
        
    Returns:
        Next node to execute
    """
    if state.get("complete"):
        return "end"
    
    next_action = state.get("next_action", "respond")
    iteration = state.get("iteration", 0)
    
    # Prevent infinite loops
    if iteration >= 5:
        return "respond"
    
    if next_action == "use_tool":
        return "tools"
    else:
        return "respond"
