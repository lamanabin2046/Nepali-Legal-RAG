"""
Query and Response Data Models
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime


class Query(BaseModel):
    """User query model"""
    
    question: str = Field(..., description="User's question")
    document_type: Optional[str] = Field(None, description="Filter by document type")
    top_k: int = Field(default=5, description="Number of results to retrieve")
    use_hybrid: bool = Field(default=True, description="Use hybrid search")
    include_citations: bool = Field(default=True, description="Include citation markers")
    temperature: float = Field(default=0.3, description="Response temperature")
    
    class Config:
        arbitrary_types_allowed = True


class Source(BaseModel):
    """Source reference in response"""
    
    id: str = Field(..., description="Citation marker like [1]")
    document_type: str
    section: str
    article: str
    relevance_score: float
    text: Optional[str] = None
    
    class Config:
        arbitrary_types_allowed = True


class Response(BaseModel):
    """RAG system response"""
    
    answer: str = Field(..., description="Generated answer")
    sources: List[Source] = Field(default_factory=list, description="Source references")
    context_used: str = Field(default="", description="Context sent to LLM")
    num_sources: int = Field(default=0, description="Number of sources used")
    processing_time: float = Field(default=0.0, description="Time taken in seconds")
    query: str = Field(..., description="Original question")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        arbitrary_types_allowed = True