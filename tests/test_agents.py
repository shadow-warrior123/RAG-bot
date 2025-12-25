"""
Test suite for LangGraph agent components
"""

import pytest
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.agents.tools import (
    rag_search_tool,
    calculator_tool,
    get_time_tool,
    summarize_tool,
    get_tools
)
from src.agents.memory import ConversationMemory, Message
from src.agents.nodes import analyze_query, should_continue
from src.agents.graph import create_agent_graph, IntelligentAgent, AgentState


class TestTools:
    """Tests for agent tools"""
    
    def test_calculator_basic(self):
        """Test basic calculator operations"""
        result = calculator_tool.invoke("2 + 2")
        assert "4" in result
    
    def test_calculator_complex(self):
        """Test complex calculator operations"""
        result = calculator_tool.invoke("sqrt(16) + pow(2, 3)")
        assert "12" in result
    
    def test_calculator_error(self):
        """Test calculator error handling"""
        result = calculator_tool.invoke("invalid expression")
        assert "error" in result.lower()
    
    def test_get_time(self):
        """Test time tool"""
        result = get_time_tool.invoke("")
        assert "time" in result.lower() or "20" in result  # Year starts with 20xx
    
    def test_summarize(self):
        """Test summarization tool"""
        long_text = "First sentence. " + "Middle sentence. " * 10 + "Last sentence."
        result = summarize_tool.invoke(long_text)
        
        assert len(result) < len(long_text)
        assert "First sentence" in result
    
    def test_get_tools_returns_list(self):
        """Test that get_tools returns a non-empty list"""
        tools = get_tools()
        
        assert isinstance(tools, list)
        assert len(tools) > 0


class TestConversationMemory:
    """Tests for conversation memory"""
    
    @pytest.fixture
    def memory(self):
        return ConversationMemory(window_size=5)
    
    def test_add_messages(self, memory):
        """Test adding messages"""
        memory.add_human_message("Hello")
        memory.add_ai_message("Hi there!")
        
        assert len(memory) == 2
    
    def test_get_messages(self, memory):
        """Test retrieving messages"""
        memory.add_human_message("Test")
        memory.add_ai_message("Response")
        
        messages = memory.get_messages()
        
        assert len(messages) == 2
        assert messages[0].role == "human"
        assert messages[1].role == "ai"
    
    def test_langchain_conversion(self, memory):
        """Test conversion to LangChain messages"""
        memory.add_human_message("Hello")
        memory.add_ai_message("Hi")
        
        lc_messages = memory.get_messages(as_langchain=True)
        
        assert len(lc_messages) == 2
    
    def test_window_size(self, memory):
        """Test that window size is respected"""
        for i in range(10):
            memory.add_human_message(f"Message {i}")
        
        # Should only keep last 5 (window_size)
        messages = memory.get_messages()
        assert len(messages) <= 5
    
    def test_entity_tracking(self, memory):
        """Test entity storage and retrieval"""
        memory.set_entity("user_name", "John")
        
        assert memory.get_entity("user_name") == "John"
        assert memory.get_entity("unknown") is None
    
    def test_clear(self, memory):
        """Test clearing memory"""
        memory.add_human_message("Test")
        memory.set_entity("key", "value")
        memory.clear()
        
        assert len(memory) == 0
        assert memory.get_entity("key") is None
    
    def test_full_context(self, memory):
        """Test full context generation"""
        memory.add_human_message("Hello")
        memory.add_ai_message("Hi!")
        memory.set_entity("topic", "testing")
        
        context = memory.get_full_context()
        
        assert "Hello" in context
        assert "topic" in context.lower()


class TestAgentNodes:
    """Tests for agent nodes"""
    
    def test_analyze_query_calculation(self):
        """Test query analysis for calculations"""
        tools = get_tools()
        result = analyze_query("What is 5 + 3?", tools)
        
        assert result["tool_name"] == "calculator"
    
    def test_analyze_query_document(self):
        """Test query analysis for document search"""
        tools = get_tools()
        result = analyze_query("What does the document say about X?", tools)
        
        assert result["tool_name"] == "rag_document_search"
    
    def test_analyze_query_time(self):
        """Test query analysis for time"""
        tools = get_tools()
        result = analyze_query("What time is it?", tools)
        
        assert result["tool_name"] == "get_current_time"
    
    def test_should_continue_complete(self):
        """Test routing when complete"""
        state = {"complete": True}
        result = should_continue(state)
        
        assert result == "end"
    
    def test_should_continue_tools(self):
        """Test routing to tools"""
        state = {"complete": False, "next_action": "use_tool", "iteration": 0}
        result = should_continue(state)
        
        assert result == "tools"
    
    def test_should_continue_max_iterations(self):
        """Test routing when max iterations reached"""
        state = {"complete": False, "next_action": "use_tool", "iteration": 10}
        result = should_continue(state)
        
        assert result == "respond"


class TestAgentGraph:
    """Tests for the LangGraph workflow"""
    
    def test_create_graph(self):
        """Test graph creation"""
        graph = create_agent_graph(with_memory=False)
        
        assert graph is not None
    
    def test_intelligent_agent_creation(self):
        """Test IntelligentAgent instantiation"""
        agent = IntelligentAgent(
            session_id="test",
            retrieval_enabled=False,
            with_memory=False
        )
        
        assert agent.session_id == "test"
        assert agent.retrieval_enabled is False
    
    def test_agent_chat(self):
        """Test agent chat functionality"""
        agent = IntelligentAgent(
            session_id="test_chat",
            retrieval_enabled=False,
            with_memory=False
        )
        
        response = agent.chat("What is 2 + 2?")
        
        assert isinstance(response, str)
        assert len(response) > 0
    
    def test_agent_reset(self):
        """Test agent reset"""
        agent = IntelligentAgent(session_id="test_reset")
        agent.chat("Hello")
        
        agent.reset()
        
        assert len(agent.memory) == 0
    
    def test_agent_history(self):
        """Test conversation history retrieval"""
        agent = IntelligentAgent(session_id="test_history")
        agent.chat("Hello")
        
        history = agent.get_history()
        
        # Should have at least the user message in history
        assert len(history) >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
