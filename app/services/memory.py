# app/services/memory.py
from sqlalchemy.orm import Session
from uuid import UUID, uuid4, uuid5, NAMESPACE_URL
from typing import List, Dict, Any, Optional, Union

from app.models import Conversation, Message
from app.schemas import Citation

CitationLike = Union[Citation, Dict[str, Any]]


class MemoryService:
    def __init__(self, db: Session):
        self.db = db

    def _citation_to_dict(self, c: CitationLike) -> Dict[str, Any]:
        if isinstance(c, dict):
            return c
        # pydantic v2
        if hasattr(c, "model_dump"):
            return c.model_dump()
        # pydantic v1
        if hasattr(c, "dict"):
            return c.dict()
        return {"source": str(c), "page": None, "section": None}

    def _normalize_conversation_id(self, conversation_id: str) -> UUID:
        try:
            return UUID(conversation_id)
        except Exception:
            # Stable mapping for non-UUID inputs (so history works)
            return uuid5(NAMESPACE_URL, conversation_id)

    def get_or_create_conversation(self, conversation_id: str, user_id: str, channel: str) -> Conversation:
        convo_uuid = self._normalize_conversation_id(conversation_id)

        conv = self.db.query(Conversation).filter(Conversation.id == convo_uuid).first()
        if not conv:
            conv = Conversation(id=convo_uuid, user_id=user_id, channel=channel)
            self.db.add(conv)
            self.db.commit()
            self.db.refresh(conv)
        return conv

    def save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[List[CitationLike]] = None,
        query_type: Optional[str] = None,
        agent_name: Optional[str] = None,
        cached: bool = False,
    ):
        conversation_uuid = self._normalize_conversation_id(conversation_id)

        msg = Message(
            conversation_id=conversation_uuid,
            role=role,
            content=content,
            citations=[self._citation_to_dict(c) for c in citations] if citations else None,
            query_type=query_type,
            agent_name=agent_name,
            cached=cached,
        )
        self.db.add(msg)
        self.db.commit()

    def get_recent_history(self, conversation_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        conversation_uuid = self._normalize_conversation_id(conversation_id)
        messages = (
            self.db.query(Message)
            .filter(Message.conversation_id == conversation_uuid)
            .order_by(Message.created_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "role": msg.role,
                "content": msg.content,
                "citations": msg.citations,
                "query_type": msg.query_type,
                "agent_name": msg.agent_name,
                "cached": msg.cached,
                "created_at": msg.created_at.isoformat(),
            }
            for msg in reversed(messages)
        ]