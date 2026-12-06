# NOTE: no `from __future__ import annotations` here on purpose: Pydantic AI inspects the real
# type hints of tool functions to build their JSON schema.
"""Real-LLM path (LLM_MODE=live): thin Pydantic AI adapter. Imported lazily; unused in mock mode.

The agent is constructed with ONLY the tools in its allow-list, and each tool still goes through
ToolRegistry.call(), so the allow-list is enforced twice (registration + runtime check).
"""
from docflow.agents.tools import ALLOWED_TOOLS, ToolRegistry


def make_tools(registry: ToolRegistry, agent_name: str) -> list:
    allowed = ALLOWED_TOOLS.get(agent_name, frozenset())
    tools = []
    if "kg_find_vendor" in allowed:
        def kg_find_vendor(name: str) -> dict | None:
            """Find a vendor in the knowledge graph by (possibly OCR-noisy) name."""
            return registry.call(agent_name, "kg_find_vendor", name=name)
        tools.append(kg_find_vendor)
    if "kg_get_po" in allowed:
        def kg_get_po(po_number: str) -> dict | None:
            """Return the purchase order master record for a PO number, or null."""
            return registry.call(agent_name, "kg_get_po", po_number=po_number)
        tools.append(kg_get_po)
    if "history_lookup" in allowed:
        def history_lookup(vendor_id: str, invoice_number: str) -> dict | None:
            """Return the paid-invoice record if this vendor already had this invoice number, else null."""
            return registry.call(agent_name, "history_lookup", vendor_id=vendor_id, invoice_number=invoice_number)
        tools.append(history_lookup)
    return tools


def run_pydantic_agent(model: str, output_type, system_prompt: str, user_prompt: str, tools=None):
    from pydantic_ai import Agent  # lazy import

    agent = Agent(
        model,
        output_type=output_type,
        system_prompt=system_prompt,
        tools=tools or [],
        model_settings={"temperature": 0},
    )
    return agent.run_sync(user_prompt).output
