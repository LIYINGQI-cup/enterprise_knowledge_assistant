# src/schemas.py
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum

class MessageType(str, Enum):
    """Message type enumeration for inter-agent communication"""
    RETRIEVAL_REQUEST = "retrieval_request"
    RETRIEVAL_RESULT = "retrieval_result"
    SYNTHESIS_REQUEST = "synthesis_request"
    SYNTHESIS_RESULT = "synthesis_result"
    SAFETY_VERDICT = "safety_verdict"
    FINAL_RESPONSE = "final_response"

class Chunk(BaseModel):
    """Document chunk with metadata"""
    id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class RetrievalRequest(BaseModel):
    """Retrieval request message"""
    query: str
    top_k: int = 5
    user_role: str = "intern"

class RetrievalResult(BaseModel):
    """Retrieval result message with scores"""
    query: str
    chunks: List[Chunk]
    scores: Dict[str, float]
    dense_scores: Dict[str, float] = {}
    sparse_scores: Dict[str, float] = {}
    reranked: bool = False

class SynthesisRequest(BaseModel):
    """Synthesis request message"""
    query: str
    chunks: List[Chunk]
    user_role: str = "intern"

class SynthesisResult(BaseModel):
    """Synthesis result with citations"""
    query: str = ""  # 默认值，regenerate时可以不传
    draft: str
    citations: Dict[str, str] = {}
    chunk_ids_used: List[str] = []

class SafetyVerdict(BaseModel):
    """Safety review verdict"""
    approved: bool
    redacted: bool = False
    feedback: Optional[str] = None
    issues_found: List[str] = []

class FinalResponse(BaseModel):
    """Final response to user"""
    text: str
    citations: Dict[str, str]
    safety_verdict: SafetyVerdict
    trace_id: str

class GuardrailIncident(BaseModel):
    """Structured incident log entry"""
    timestamp: datetime = Field(default_factory=datetime.now)
    rule_triggered: str
    input_redacted: str
    decision: str
    severity: str = "high"

class MessageEnvelope(BaseModel):
    """A2A-style message envelope"""
    sender: str
    recipient: str
    message_type: MessageType
    correlation_id: str
    payload: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)