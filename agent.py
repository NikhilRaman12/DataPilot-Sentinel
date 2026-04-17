"""
agent.py — Data Analyst Agent builder.

Architecture
------------
HybridDataAnalystAgent first attempts deterministic routing via a priority
dispatch table.  Each rule is a (regex_pattern, tool_callable) pair.  Rules
are checked in order; the first match wins and the tool is called directly
— no LLM tokens consumed.  If no rule matches, the full LangGraph ReAct
agent (using Groq LLM) handles the question.

This design gives:
  • Guaranteed accuracy on known KPI queries (deterministic tools)
  • Unlimited flexibility on open-ended / ad-hoc questions (LLM fallback)
"""

from __future__ import annotations

import re
from typing import Callable

from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

from config import GROQ_API_KEY, MODEL_NAME, TEMPERATURE
from memory import get_memory
from prompt import SYSTEM_PROMPT
from tools import (
    python_load,
    analyze_data,
    generate_report,
    top_revenue_category,
    top_revenue_region,
    missing_value_summary,
    average_column_value,
    executive_summary,
)

# ---------------------------------------------------------------------------
# Supported file extensions (used to extract paths from questions)
# ---------------------------------------------------------------------------
_FILE_PATTERN = re.compile(
    r"([\w./\\-]+\.(?:csv|xlsx|xls|json|sql|db|sqlite|sqlite3))",
    flags=re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Dispatch table — ordered list of (compiled_regex, tool_function) pairs.
# Rules are evaluated top-to-bottom; first match wins.
# ---------------------------------------------------------------------------
_DISPATCH: list[tuple[re.Pattern, Callable]] = [
    # File load
    (re.compile(r"\bload\b.+\.(?:csv|xlsx|xls|json|sql|db|sqlite|sqlite3)", re.I), python_load),
    # EDA
    (re.compile(r"\b(exploratory|eda|analyse|analyze data)\b", re.I), analyze_data),
    # Full report
    (re.compile(r"\b(full insights|insights report|generate report)\b", re.I), generate_report),
    # Category revenue
    (re.compile(r"\b(most revenue|top.*category|category.*revenue)\b", re.I), top_revenue_category),
    # Region revenue
    (re.compile(r"\b(top.*region|region.*revenue|highest.*region)\b", re.I), top_revenue_region),
    # Missing values
    (re.compile(r"\b(missing values?|null|na counts?)\b", re.I), missing_value_summary),
    # Average column
    (re.compile(r"\baverage\b", re.I), None),  # handled specially below
    # Executive summary
    (re.compile(r"\b(executive summary|summary)\b", re.I), executive_summary),
]


def _extract_file_path(question: str) -> str:
    """Extract the first supported file path token from a question string."""
    match = _FILE_PATTERN.search(question)
    return match.group(1) if match else ""


def _extract_column_name(question: str) -> str:
    """Heuristic: extract a column name from 'average <col>' phrasing."""
    m = re.search(r"\baverage\s+(?:of\s+)?['\"]?(\w+)['\"]?", question, re.I)
    return m.group(1).lower() if m else "value"


class HybridDataAnalystAgent:
    """Dispatch-table router with LangGraph ReAct fallback."""

    def __init__(self, llm_agent):
        self._llm = llm_agent

    def invoke(self, payload: dict, config: dict | None = None) -> dict:
        messages = payload.get("messages", [])
        if not messages:
            return {"messages": [AIMessage(content="No question provided.")]}

        question = messages[-1].get("content", "")
        file_path = _extract_file_path(question)

        # --- Deterministic routing ---
        try:
            for pattern, tool_fn in _DISPATCH:
                if not pattern.search(question):
                    continue

                # Special case: average needs an extra column_name argument
                if tool_fn is None and "average" in pattern.pattern:
                    col = _extract_column_name(question)
                    result = average_column_value.invoke(
                        {"column_name": col, "file_path": file_path}
                    )
                else:
                    # All other tools accept (file_path) or () as kwargs
                    try:
                        result = tool_fn.invoke({"file_path": file_path})
                    except TypeError:
                        result = tool_fn.invoke({})

                return {"messages": [AIMessage(content=result)]}

        except Exception as e:
            # Surface routing errors clearly rather than silently falling back
            return {"messages": [AIMessage(content=f"Routing error: {e}")]}

        # --- LLM fallback ---
        return self._llm.invoke(payload, config=config)


def build_agent() -> HybridDataAnalystAgent:
    """Construct and return the hybrid data analyst agent."""
    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        api_key=GROQ_API_KEY,
    )

    all_tools = [
        python_load,
        analyze_data,
        generate_report,
        top_revenue_category,
        top_revenue_region,
        missing_value_summary,
        average_column_value,
        executive_summary,
    ]

    llm_agent = create_react_agent(
        llm,
        tools=all_tools,
        checkpointer=get_memory(),
        prompt=SYSTEM_PROMPT,
    )

    return HybridDataAnalystAgent(llm_agent)
