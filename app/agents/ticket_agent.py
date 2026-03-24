from app.agents.base import BaseAgent

# Ticket and issue resolution agent
TicketAgent = BaseAgent(
    name="ticket",
    description="Handles ticket, bug, issue, and troubleshooting queries",
    prompt_instructions=(
        "Use ONLY information from the provided context to help resolve the issue. "
        "Focus on troubleshooting steps, error codes, and known solutions. "
        "If the context does not contain a solution, respond with: "
        "'I couldn't find that in the internal company documents.' "
        "Always cite sources [1], [2], etc. when referencing troubleshooting steps."
    ),
    retrieval_where=None,
    allowed_doc_types=["pdf", "docx"],
    top_k_retrieval=35,
    top_k_final=8,
    min_rerank_score=0.0,
)