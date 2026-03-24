# app/services/orchestrator.py
from __future__ import annotations
 
import re
from sqlalchemy.orm import Session
 
from app.services.memory import MemoryService
from app.services.classifier import classifier
from app.agents.registry import get_agent
from app.services.rag import rag_pipeline, FALLBACK
from app.schemas import ChatRequest, ChatResponse
 
 
def _looks_like_fallback(ans: str) -> bool:
    if not ans:
        return True
    t = ans.strip().lower()
    t = t.replace("couldn’t", "couldn't")  # normalize curly apostrophe
    t = re.sub(r"\s+", " ", t).rstrip(" >\t\r\n")
    fb = FALLBACK.strip().lower()
    return t == fb or t.startswith(fb)
 
 
class Orchestrator:
    def __init__(self, db: Session):
        self.memory = MemoryService(db)
 
    def process_request(self, request: ChatRequest) -> ChatResponse:
        _conv = self.memory.get_or_create_conversation(
            request.conversation_id, request.user_id, request.channel
        )
 
        query_type = classifier.classify(request.message)
        agent = get_agent(query_type)
 
        self.memory.save_message(request.conversation_id, "user", request.message)
 
        rag_response = rag_pipeline.run(request.message, agent)
 
        # Always retry with GeneralAgent when answer looks like fallback
        if _looks_like_fallback(rag_response.get("answer", "")) and agent.name != "general":
            rag2 = rag_pipeline.run(request.message, get_agent("general"))
            if not _looks_like_fallback(rag2.get("answer", "")):
                rag_response = rag2
                query_type = "general"
                agent = get_agent("general")
 
        rag_response["query_type"] = query_type
 
        self.memory.save_message(
            request.conversation_id,
            "assistant",
            rag_response.get("answer", ""),
            citations=rag_response.get("citations"),
            query_type=query_type,
            agent_name=agent.name,
            cached=bool(rag_response.get("cached")),
        )
 
        return ChatResponse(**rag_response)
 
 
# keep your current pattern used by routes: orch = orchestrator(db)
orchestrator = Orchestrator