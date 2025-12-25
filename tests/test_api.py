"""
Test suite for FastAPI endpoints
"""

import pytest
from pathlib import Path
import sys
import tempfile
import io

sys.path.append(str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from src.main import app


@pytest.fixture
def client():
    """Create a test client"""
    return TestClient(app)


class TestRootEndpoint:
    """Tests for root endpoint"""
    
    def test_root(self, client):
        """Test root endpoint returns API info"""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "documentation" in data


class TestHealthEndpoint:
    """Tests for health check endpoint"""
    
    def test_health_check(self, client):
        """Test health check returns healthy status"""
        response = client.get("/api/v1/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "components" in data


class TestChatEndpoints:
    """Tests for chat endpoints"""
    
    def test_chat_basic(self, client):
        """Test basic chat functionality"""
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "What is 2 + 2?",
                "use_rag": False
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "response" in data
        assert "session_id" in data
    
    def test_chat_with_session(self, client):
        """Test chat with session ID"""
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "Hello",
                "session_id": "test-session-123",
                "use_rag": False
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "test-session-123"
    
    def test_clear_session(self, client):
        """Test clearing a session"""
        # First create a session
        client.post(
            "/api/v1/chat",
            json={"message": "Hello", "session_id": "to-clear"}
        )
        
        # Then clear it
        response = client.delete("/api/v1/chat/session/to-clear")
        
        assert response.status_code == 200
        assert "cleared" in response.json()["message"].lower()


class TestDocumentEndpoints:
    """Tests for document endpoints"""
    
    def test_list_documents_empty(self, client):
        """Test listing documents when empty"""
        response = client.get("/api/v1/documents")
        
        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data
        assert "documents" in data
    
    def test_upload_invalid_type(self, client):
        """Test uploading invalid file type"""
        files = {
            "file": ("test.xyz", io.BytesIO(b"content"), "application/octet-stream")
        }
        response = client.post("/api/v1/documents/upload", files=files)
        
        assert response.status_code == 400
        assert "unsupported" in response.json()["detail"].lower()
    
    def test_upload_text_file(self, client):
        """Test uploading a text file"""
        content = b"This is a test document for RAG indexing."
        files = {
            "file": ("test.txt", io.BytesIO(content), "text/plain")
        }
        response = client.post("/api/v1/documents/upload", files=files)
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["filename"] == "test.txt"
        assert data["chunks_created"] >= 1
    
    def test_delete_nonexistent_document(self, client):
        """Test deleting a document that doesn't exist"""
        response = client.delete("/api/v1/documents/nonexistent-id")
        
        assert response.status_code == 404


class TestQueryEndpoints:
    """Tests for query endpoints"""
    
    def test_direct_query(self, client):
        """Test direct RAG query"""
        response = client.post(
            "/api/v1/query",
            json={
                "query": "test query",
                "top_k": 3
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "query" in data
        assert "results" in data
        assert "total_results" in data


class TestSettingsEndpoints:
    """Tests for settings endpoints"""
    
    def test_get_settings(self, client):
        """Test getting system settings"""
        response = client.get("/api/v1/settings")
        
        assert response.status_code == 200
        data = response.json()
        assert "model_name" in data
        assert "embedding_model" in data
        assert "chunk_size" in data
    
    def test_get_stats(self, client):
        """Test getting system statistics"""
        response = client.get("/api/v1/stats")
        
        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data
        assert "total_chunks" in data


class TestErrorHandling:
    """Tests for error handling"""
    
    def test_not_found(self, client):
        """Test 404 for unknown endpoints"""
        response = client.get("/api/v1/unknown")
        
        assert response.status_code == 404
    
    def test_invalid_json(self, client):
        """Test handling of invalid JSON"""
        response = client.post(
            "/api/v1/chat",
            content="not valid json",
            headers={"Content-Type": "application/json"}
        )
        
        assert response.status_code == 422  # Validation error


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
