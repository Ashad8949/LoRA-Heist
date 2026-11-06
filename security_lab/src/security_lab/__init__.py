"""LoRA-Heist security laboratory: sandboxed two-agent heist simulation.

Framework-independent core (sandbox broker, action schema, layout generator,
controller loop, experiment export). LangChain adapters are optional and live
in ``langchain_tools``; the core runs without them.
"""
__all__ = ["sandbox", "actions", "layout", "agent", "victim", "experiment"]
