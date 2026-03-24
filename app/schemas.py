from pydantic import BaseModel
from typing import List, Optional
from uuid import UUID



class ChatRequest(BaseModel):
    conversation_id: str
    message: str
    user_id: Optional[str] = "demo_user"
    channel: Optional[str] = "web"

from pydantic import BaseModel
from typing import List, Optional

class Citation(BaseModel):
    source: str
    page: Optional[int] = None
    section: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation] = []
    evidence: Optional[List[str]] = None   # NEW
    agent: str
    query_type: str
    cached: bool