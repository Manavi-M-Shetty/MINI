from app.agents.base import BaseAgent

# Log analysis agent for diagnostics and monitoring
LogAgent = BaseAgent(
    name="log_analysis",
    description="Handles log analysis, diagnostics, events, and monitoring queries",
    prompt_instructions=(
        "Use ONLY information from the provided context. "
        "Focus on explaining log entries, error events, traces, and diagnostics. "
        "If the context does not contain the information, respond with: "
        "'I couldn't find that in the internal company documents.' "
        "Always cite sources [1], [2], etc. when referencing logs or traces."
    ),
    retrieval_where=None,
    allowed_doc_types=["txt", "log"],
    top_k_retrieval=40,
    top_k_final=8,
    min_rerank_score=None,
)