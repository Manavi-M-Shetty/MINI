from fastapi import HTTPException, Request
from app.config import settings

def authenticate(request: Request):
    api_key = request.headers.get("x-api-key")
    if api_key != settings.app_api_key:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return True