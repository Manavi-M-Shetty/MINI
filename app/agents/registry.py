"""Agent registry for RAG pipeline.

Maps query_type strings to agent configurations.
"""
from app.agents.base import BaseAgent
from app.agents.general_agent import GeneralAgent
from app.agents.product_info_agent import ProductInfoAgent
from app.agents.inventory_agent import InventoryAgent
from app.agents.ticket_agent import TicketAgent
from app.agents.log_agent import LogAgent


# Central registry of all agents
AGENTS: dict[str, BaseAgent] = {
    "general": GeneralAgent,
    "product_info": ProductInfoAgent,
    "inventory": InventoryAgent,
    "ticket": TicketAgent,
    "log_analysis": LogAgent,
}


def get_agent(query_type: str) -> BaseAgent:
    """Get agent by query_type, fallback to general."""
    return AGENTS.get(query_type, AGENTS["general"])
