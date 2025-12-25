"""
Conversation Memory Module
Handles conversation history and long-term memory for the agent
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage


@dataclass
class Message:
    """Represents a single message in the conversation"""
    role: str  # 'human', 'ai', 'system'
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_langchain_message(self) -> BaseMessage:
        """Convert to LangChain message format"""
        if self.role == 'human':
            return HumanMessage(content=self.content)
        elif self.role == 'ai':
            return AIMessage(content=self.content)
        else:
            return SystemMessage(content=self.content)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'role': self.role,
            'content': self.content,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Message':
        """Create from dictionary"""
        return cls(
            role=data['role'],
            content=data['content'],
            timestamp=datetime.fromisoformat(data['timestamp']),
            metadata=data.get('metadata', {})
        )


class ConversationMemory:
    """
    Manages conversation history with windowed and summary-based memory.
    
    Features:
    - Sliding window for recent context
    - Summary-based long-term memory
    - Entity tracking
    - Persistence support
    """
    
    def __init__(
        self,
        window_size: int = 10,
        max_tokens: int = 4000,
        session_id: Optional[str] = None
    ):
        """
        Initialize conversation memory.
        
        Args:
            window_size: Number of recent messages to keep in full
            max_tokens: Approximate token limit for context
            session_id: Unique session identifier
        """
        self.window_size = window_size
        self.max_tokens = max_tokens
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Message storage
        self.messages: List[Message] = []
        
        # Summary of older conversations
        self.summary: str = ""
        
        # Extracted entities
        self.entities: Dict[str, str] = {}
        
        # Context variables
        self.context_vars: Dict[str, Any] = {}
    
    def add_message(
        self,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Add a message to the conversation"""
        message = Message(
            role=role,
            content=content,
            metadata=metadata or {}
        )
        self.messages.append(message)
        
        # Update summary if we exceed window size
        if len(self.messages) > self.window_size * 2:
            self._update_summary()
    
    def add_human_message(self, content: str, **metadata) -> None:
        """Add a human message"""
        self.add_message('human', content, metadata)
    
    def add_ai_message(self, content: str, **metadata) -> None:
        """Add an AI message"""
        self.add_message('ai', content, metadata)
    
    def add_system_message(self, content: str, **metadata) -> None:
        """Add a system message"""
        self.add_message('system', content, metadata)
    
    def get_messages(self, as_langchain: bool = False) -> List:
        """
        Get recent messages within the window.
        
        Args:
            as_langchain: Return as LangChain message objects
            
        Returns:
            List of messages
        """
        recent = self.messages[-self.window_size:]
        
        if as_langchain:
            return [m.to_langchain_message() for m in recent]
        return recent
    
    def get_full_context(self) -> str:
        """
        Get the full conversation context including summary.
        
        Returns:
            Formatted context string
        """
        parts = []
        
        # Add summary if available
        if self.summary:
            parts.append(f"Previous conversation summary:\n{self.summary}\n")
        
        # Add entities if available
        if self.entities:
            entity_str = ", ".join(f"{k}: {v}" for k, v in self.entities.items())
            parts.append(f"Known entities: {entity_str}\n")
        
        # Add recent messages
        parts.append("Recent conversation:")
        for msg in self.get_messages():
            role_prefix = "Human" if msg.role == 'human' else "Assistant"
            parts.append(f"{role_prefix}: {msg.content}")
        
        return "\n".join(parts)
    
    def _update_summary(self) -> None:
        """
        Update the summary with older messages.
        This is a simple implementation - in production, use an LLM for summarization.
        """
        # Get messages outside the window
        old_messages = self.messages[:-self.window_size]
        
        if not old_messages:
            return
        
        # Simple extractive summary
        summary_parts = []
        for msg in old_messages:
            # Keep first 100 chars of each message
            preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
            summary_parts.append(f"[{msg.role}] {preview}")
        
        self.summary = "Earlier discussion covered:\n" + "\n".join(summary_parts[-5:])
        
        # Remove old messages
        self.messages = self.messages[-self.window_size:]
    
    def set_entity(self, name: str, value: str) -> None:
        """Store an entity for tracking"""
        self.entities[name] = value
    
    def get_entity(self, name: str) -> Optional[str]:
        """Get a stored entity"""
        return self.entities.get(name)
    
    def set_context(self, key: str, value: Any) -> None:
        """Set a context variable"""
        self.context_vars[key] = value
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """Get a context variable"""
        return self.context_vars.get(key, default)
    
    def clear(self) -> None:
        """Clear all memory"""
        self.messages.clear()
        self.summary = ""
        self.entities.clear()
        self.context_vars.clear()
    
    def save(self, file_path: Path) -> None:
        """Save memory to a JSON file"""
        data = {
            'session_id': self.session_id,
            'messages': [m.to_dict() for m in self.messages],
            'summary': self.summary,
            'entities': self.entities,
            'context_vars': self.context_vars
        }
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, file_path: Path) -> None:
        """Load memory from a JSON file"""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        self.session_id = data['session_id']
        self.messages = [Message.from_dict(m) for m in data['messages']]
        self.summary = data.get('summary', '')
        self.entities = data.get('entities', {})
        self.context_vars = data.get('context_vars', {})
    
    def __len__(self) -> int:
        """Return the number of messages"""
        return len(self.messages)
    
    def __repr__(self) -> str:
        return f"ConversationMemory(session={self.session_id}, messages={len(self)})"


# Session-based memory storage
_memory_sessions: Dict[str, ConversationMemory] = {}


def get_memory(session_id: Optional[str] = None) -> ConversationMemory:
    """Get or create a memory instance for a session"""
    if session_id is None:
        session_id = "default"
    
    if session_id not in _memory_sessions:
        _memory_sessions[session_id] = ConversationMemory(session_id=session_id)
    
    return _memory_sessions[session_id]


def clear_session(session_id: str) -> None:
    """Clear a specific session's memory"""
    if session_id in _memory_sessions:
        del _memory_sessions[session_id]
