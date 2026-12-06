"""Phase 4 study module: the same assistant built with LangChain's STANDARD agent and memory classes.

The production assistant (agent.py) runs its own tool loop and keeps memory in the database, because it
needs confirmation steps, per-intent tool limits and persistence across restarts. This module shows the
equivalent built from LangChain's ready-made parts, so you can compare the two:

    create_agent(...)   LangChain's agent loop (built on LangGraph): model -> tools -> model -> ...
    InMemorySaver       LangGraph's checkpointer = conversation memory, keyed by a thread_id

Only READ tools are given to it (no booking or cancelling), so no confirmation step is needed here.

Try it:
    from langchain_standard_agent import build_agent, ask
    agent = build_agent()                       # needs your LLM key in .env
    print(ask(agent, "demo-1", "Show flights from Delhi to Mumbai"))
    print(ask(agent, "demo-1", "Which one is cheapest?"))   # remembers the previous turn
"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

import agent as skyassist          # reuse the existing tools instead of rewriting them
from rag import get_llm, text_of

READ_ONLY_TOOLS = [skyassist.search_flights, skyassist.policy_lookup, skyassist.get_booking]

INSTRUCTIONS = (
    "You are SkyAssist, an airline assistant. Use search_flights for flights and policy_lookup for airline "
    "policy; answer policy questions only from its results. To look up a booking you need both the booking "
    "id and its email. You cannot book or cancel here. Keep answers short.")


def build_agent(model=None, checkpointer=None):
    """`model` and `checkpointer` can be replaced (tests pass a scripted model)."""
    return create_agent(
        model or get_llm(),
        tools=READ_ONLY_TOOLS,
        system_prompt=INSTRUCTIONS,
        checkpointer=checkpointer or InMemorySaver(),
    )


def ask(agent, thread_id: str, question: str) -> str:
    """One turn. The same thread_id continues the same conversation (that is the memory)."""
    result = agent.invoke({"messages": [{"role": "user", "content": question}]},
                          config={"configurable": {"thread_id": thread_id}})
    return text_of(result["messages"][-1].content).strip()
