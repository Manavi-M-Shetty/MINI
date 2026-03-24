from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from app.db import get_db
from app.auth import authenticate
from app.services.orchestrator import orchestrator
from app.services.memory import MemoryService
from app.schemas import ChatRequest, ChatResponse

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, req: Request, db: Session = Depends(get_db)):
    authenticate(req)
    orch = orchestrator(db)
    return orch.process_request(request)

@router.get("/history/{conversation_id}")
def get_history(conversation_id: str, req: Request, db: Session = Depends(get_db)):
    authenticate(req)
    memory = MemoryService(db)
    return memory.get_recent_history(conversation_id)