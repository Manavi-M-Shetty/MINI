from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routes.chat import router as chat_router
from app.db import create_tables

app = FastAPI(title="Internal Chatbot")

@app.on_event("startup")
def startup_event():
    create_tables()

app.include_router(chat_router, prefix="/api")

@app.get("/api/health")
def health():
    return {"status": "ok"}

# Serve frontend at /
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")