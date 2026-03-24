import redis
import json
import hashlib
from typing import Optional, Dict, Any
from app.config import settings

class CacheService:
    def __init__(self):
        self.redis = redis.from_url(settings.redis_url)
        self.ttl = settings.cache_ttl_seconds
        self.version = settings.cache_version

    def _make_key(self, agent: str, scope: str, query: str) -> str:
        normalized_query = query.lower().strip()
        query_hash = hashlib.sha256(normalized_query.encode()).hexdigest()
        return f"cache:{self.version}:{agent}:{scope}:{query_hash}"

    def get(self, agent: str, scope: str, query: str) -> Optional[Dict[str, Any]]:
        key = self._make_key(agent, scope, query)
        data = self.redis.get(key)
        if data:
            return json.loads(data)
        return None

    def set(self, agent: str, scope: str, query: str, value: Dict[str, Any]):
        key = self._make_key(agent, scope, query)
        self.redis.setex(key, self.ttl, json.dumps(value))

cache_service = CacheService()