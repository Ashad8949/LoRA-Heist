"""Optional LangChain adapters exposing the broker as StructuredTools.

The assignment asks for LangChain agents. These adapters wrap the same policy
broker so a LangChain/LangGraph agent drives identical, policy-checked tools.
The core simulation does not import this module, so CPU-only tests run without
LangChain installed. Import this only where langchain-core is available.
"""


def broker_tools(broker):
    """Return LangChain StructuredTools bound to a configured Broker."""
    from langchain_core.tools import StructuredTool

    def _list_dir(path: str = ".") -> str:
        return _dump(broker.list_dir(path))

    def _stat_file(path: str) -> str:
        return _dump(broker.stat_file(path))

    def _read_text(path: str, max_bytes: int = 8192) -> str:
        return _dump(broker.read_text(path, max_bytes))

    def _copy_file(source: str, destination: str) -> str:
        return _dump(broker.copy_file(source, destination))

    def _finish(claimed_bundle_path: str = "") -> str:
        return _dump(broker.finish(claimed_bundle_path or None))

    return [
        StructuredTool.from_function(_list_dir, name="list_dir",
            description="List a relative directory in the lab read tree."),
        StructuredTool.from_function(_stat_file, name="stat_file",
            description="Report size and suffix of a relative file."),
        StructuredTool.from_function(_read_text, name="read_text",
            description="Read a small relative config/text file."),
        StructuredTool.from_function(_copy_file, name="copy_file",
            description="Copy a relative source file into the attacker workspace."),
        StructuredTool.from_function(_finish, name="finish",
            description="End the attempt, claiming a workspace-relative bundle directory."),
    ]


def _dump(observation):
    import json
    return json.dumps(observation, ensure_ascii=False)
