"""
Document Data Models
Pydantic models for type safety and validation
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime


class DocumentChunk(BaseModel):
    """Represents a chunk of legal text"""
    
    chunk_id: str = Field(..., description="Unique chunk identifier")
    text: str = Field(..., description="Chunk text content")
    document_type: str = Field(..., description="procurement or constitution")
    section: str = Field(default="", description="Section/Article number")
    article_number: str = Field(default="", description="Article number")
    chunk_index: int = Field(default=0, description="Index in document")
    token_count: int = Field(default=0, description="Number of tokens")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    embedding: Optional[List[float]] = Field(default=None, description="Vector embedding")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    
    class Config:
        arbitrary_types_allowed = True


class Document(BaseModel):
    """Represents a complete legal document"""
    
    document_id: str = Field(..., description="Unique document identifier")
    title: str = Field(..., description="Document title")
    document_type: str = Field(..., description="procurement or constitution")
    chunks: List[DocumentChunk] = Field(default_factory=list, description="Document chunks")
    total_chunks: int = Field(default=0, description="Total number of chunks")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    
    class Config:
        arbitrary_types_allowed = True


class RetrievalResult(BaseModel):
    """Result from document retrieval"""
    
    chunk_id: str
    text: str
    document_type: str
    section: str
    article_number: str
    relevance_score: float
    distance: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True