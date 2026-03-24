from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class BaseAgent:
    name: str
    description: str
    prompt_instructions: str = ""
    retrieval_where: Optional[Dict[str, Any]] = None
    allowed_doc_types: List[str] = field(default_factory=list)
    top_k_retrieval: int = 25
    top_k_final: int = 6

    # If None => no absolute cutoff; only use relative "best_score - margin"
    min_rerank_score: Optional[float] = None