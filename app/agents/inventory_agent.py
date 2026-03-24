from app.agents.base import BaseAgent

# Inventory agent for location and asset queries
InventoryAgent = BaseAgent(
    name="inventory",
    description="Handles inventory, asset location, stock, and asset queries",
    prompt_instructions=(
        "Use ONLY information from the provided context. "
        "Focus on accurate asset locations, stock levels, and inventory status. "
        "If the context does not contain the information, respond with: "
        "'I couldn't find that in the internal company documents.' "
        "Always cite sources [1], [2], etc. for inventory data."
    ),
    retrieval_where=None,
    allowed_doc_types=["pdf", "xlsx"],
    top_k_retrieval=30,
    top_k_final=6,
    min_rerank_score=0.0,
)
