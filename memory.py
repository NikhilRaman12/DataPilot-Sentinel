from langgraph.checkpoint.memory import MemorySaver


def get_memory() -> MemorySaver:
    """
    In-memory checkpointer for LangGraph agent.
    Preserves full conversation history across turns.
    """
    return MemorySaver()

