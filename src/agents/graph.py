"""
LangGraph Agent Workflow
Defines the agentic workflow graph with multi-step reasoning
"""

from typing import Dict, List, Any, Optional, TypedDict, Annotated
from pathlib import Path
import operator

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from .nodes import reasoning_node, tool_executor_node, response_node, should_continue
from .memory import ConversationMemory, get_memory
from src.rag.retriever import get_retriever


class AgentState(TypedDict):
    """
    State schema for the LangGraph agent.
    
    Attributes:
        query: User's input query
        messages: Conversation history
        context: Retrieved document context
        thought_process: Reasoning chain
        tool_result: Result from tool execution
        tool_history: History of tool calls
        response: Final generated response
        iteration: Current reasoning iteration
        next_action: Determined next action
        complete: Whether processing is complete
        session_id: Session identifier for memory
        error: Any error that occurred
    """
    query: str
    messages: List[Dict[str, str]]
    context: str
    thought_process: Dict[str, Any]
    tool_result: Optional[str]
    tool_history: List[Dict[str, Any]]
    response: str
    iteration: int
    next_action: str
    complete: bool
    session_id: str
    error: Optional[str]


def create_agent_graph(
    with_memory: bool = True,
    retrieval_enabled: bool = True
) -> StateGraph:
    """
    Create the LangGraph agent workflow.
    
    The workflow follows this pattern:
    1. reasoning_node: Analyze query and decide on action
    2. tool_executor_node: Execute tools if needed
    3. response_node: Generate final response
    
    Args:
        with_memory: Whether to use conversation memory
        retrieval_enabled: Whether to enable RAG retrieval
        
    Returns:
        Compiled StateGraph
    """
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("reasoning", reasoning_node)
    workflow.add_node("tools", tool_executor_node)
    workflow.add_node("respond", response_node)
    
    # Set entry point
    workflow.set_entry_point("reasoning")
    
    # Add conditional edges from reasoning
    workflow.add_conditional_edges(
        "reasoning",
        should_continue,
        {
            "tools": "tools",
            "respond": "respond",
            "end": END
        }
    )
    
    # Tools always go back to reasoning for multi-step
    workflow.add_edge("tools", "reasoning")
    
    # Respond goes to end
    workflow.add_edge("respond", END)
    
    # Compile with optional memory checkpointing
    if with_memory:
        memory_saver = MemorySaver()
        return workflow.compile(checkpointer=memory_saver)
    else:
        return workflow.compile()


class IntelligentAgent:
    """
    High-level agent interface wrapping the LangGraph workflow.
    
    Features:
    - Easy-to-use chat interface
    - Automatic context retrieval
    - Session management
    - Error handling
    """
    
    def __init__(
        self,
        session_id: Optional[str] = None,
        retrieval_enabled: bool = True,
        with_memory: bool = True
    ):
        """
        Initialize the intelligent agent.
        
        Args:
            session_id: Unique session identifier
            retrieval_enabled: Whether to use RAG
            with_memory: Whether to persist conversation
        """
        self.session_id = session_id or "default"
        self.retrieval_enabled = retrieval_enabled
        self.with_memory = with_memory
        
        # Create the graph
        self.graph = create_agent_graph(
            with_memory=with_memory,
            retrieval_enabled=retrieval_enabled
        )
        
        # Get retriever if enabled
        self.retriever = get_retriever() if retrieval_enabled else None
        
        # Get memory
        self.memory = get_memory(self.session_id)
    
    def _get_initial_context(self, query: str) -> str:
        """Retrieve initial context for a query"""
        if not self.retriever:
            return ""
        
        try:
            return self.retriever.get_context(query, max_tokens=2000)
        except Exception as e:
            print(f"Error retrieving context: {e}")
            return ""
    
    def chat(self, query: str) -> str:
        """
        Send a message to the agent and get a response.
        
        Args:
            query: User's question or message
            
        Returns:
            Agent's response
        """
        # Get initial context
        context = self._get_initial_context(query)
        
        # Create initial state
        initial_state: AgentState = {
            "query": query,
            "messages": [],
            "context": context,
            "thought_process": {},
            "tool_result": None,
            "tool_history": [],
            "response": "",
            "iteration": 0,
            "next_action": "",
            "complete": False,
            "session_id": self.session_id,
            "error": None
        }
        
        # Run the graph
        try:
            config = {"configurable": {"thread_id": self.session_id}}
            result = self.graph.invoke(initial_state, config)
            return result.get("response", "I couldn't generate a response.")
        except Exception as e:
            return f"An error occurred: {str(e)}"
    
    def stream_chat(self, query: str):
        """
        Stream a response from the agent.
        
        Args:
            query: User's question
            
        Yields:
            Response chunks
        """
        context = self._get_initial_context(query)
        
        initial_state: AgentState = {
            "query": query,
            "messages": [],
            "context": context,
            "thought_process": {},
            "tool_result": None,
            "tool_history": [],
            "response": "",
            "iteration": 0,
            "next_action": "",
            "complete": False,
            "session_id": self.session_id,
            "error": None
        }
        
        config = {"configurable": {"thread_id": self.session_id}}
        
        for event in self.graph.stream(initial_state, config):
            for node_name, state in event.items():
                if node_name == "respond" and state.get("response"):
                    yield state["response"]
    
    def reset(self) -> None:
        """Reset the conversation"""
        self.memory.clear()
    
    def get_history(self) -> List[Dict[str, str]]:
        """Get conversation history"""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.memory.get_messages()
        ]


# Global agent instance
_agent: Optional[IntelligentAgent] = None


def get_agent(session_id: Optional[str] = None) -> IntelligentAgent:
    """Get or create an agent instance"""
    global _agent
    
    if _agent is None or (session_id and session_id != _agent.session_id):
        _agent = IntelligentAgent(session_id=session_id)
    
    return _agent


def quick_chat(query: str, session_id: str = "default") -> str:
    """Quick helper function for one-off chats"""
    agent = get_agent(session_id)
    return agent.chat(query)
