"""Phase 7: multi-agent supervisor.

A message that touches several topics is handled by small specialist agents instead of one agent that
holds every tool:

    planner.py  ->  flight agent  ->  policy agent  ->  booking agent  ->  composer
                    (search)          (policy docs)     (queues actions)    (one final answer)

Each specialist only gets the tools for its own job, sees what the earlier specialists found, and
works until it has an answer (or runs out of steps). The composer then merges the findings into ONE
reply. This module is pure orchestration: agent.py passes in the pieces that touch the database
(`execute`) and the memory trimming (`fit`), which keeps the two files from importing each other."""
import logging
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from intent import BOOKING, FLIGHT, POLICY
from rag import text_of

log = logging.getLogger("skyassist.multiagent")


@dataclass(frozen=True)
class Specialist:
    key: str
    title: str
    role: str
    tools: tuple


SPECIALISTS = {
    FLIGHT: Specialist(
        FLIGHT, "Flight search agent",
        "You are the flight search specialist. Only search flights and report what you found: "
        "how many, the cheapest and the earliest.",
        ("search_flights",)),
    POLICY: Specialist(
        POLICY, "Policy agent",
        "You are the airline policy specialist. Only answer from policy_lookup and keep the [n] source "
        "markers right after the facts they support.",
        ("policy_lookup",)),
    BOOKING: Specialist(
        BOOKING, "Booking agent",
        "You are the booking specialist. Only handle booking, looking up or cancelling a booking. "
        "If the customer's flight, passenger names, email or booking id are missing, say exactly what "
        "is missing instead of guessing.",
        ("search_flights", "get_booking", "request_booking", "request_cancellation")),
}

ADDENDUM = (
    "\n\nYou are one specialist in a team. Do ONLY your own part of the customer's request; the other "
    "specialists handle the rest. When you are finished, reply with a short factual summary of what "
    "you found or queued, written for your teammate who writes the final message. Do not greet the "
    "customer and do not mention other specialists.")

COMPOSER_SYSTEM = (
    "You are SkyAssist, a friendly airline assistant. Several specialists each handled part of the "
    "customer's request. Write ONE short, friendly reply that combines their findings.\n"
    "- Use only facts in the findings. Never invent flights, prices or policy.\n"
    "- Keep any [n] source markers exactly as written, right after the fact they support.\n"
    "- Flight cards are shown to the customer automatically: do not list the flights, give a one-line "
    "summary instead.\n"
    "- If something was queued, tell the customer to review it and press Confirm; a booking then "
    "needs payment.\n"
    "- If a specialist says something is missing, ask the customer for it.\n"
    "- No closing lines such as 'feel free to ask'.")


@dataclass
class SpecialistResult:
    key: str
    title: str
    text: str
    messages: list          # AI tool-call + tool-result messages, in order, to be saved in chat memory


def run_specialist(spec: Specialist, task: str, *, base_system: str, history: list, user_message: str,
                   findings: list, llm_for, execute, fit, today: str, max_steps: int) -> SpecialistResult:
    """Run one specialist's tool loop. Returns its summary text and the messages to remember."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", base_system + "\n\n" + spec.role + ADDENDUM), MessagesPlaceholder("history")])
    brief = f"{user_message}\n\n[Your part of the request: {task}]"
    if findings:
        brief += "\n[Findings so far from teammates:\n" + "\n".join(f"- {t}: {x}" for t, x in findings) + "]"
    local: list = [HumanMessage(brief)]            # only seen by this specialist, never saved
    final = None
    for _ in range(max_steps):
        visible = fit(history + local) or local
        ai = (prompt | llm_for(spec.tools)).invoke({"today": today, "history": visible})
        if not ai.tool_calls:
            final = ai
            break
        local.append(ai)
        for tc in ai.tool_calls:
            local.append(ToolMessage(execute(tc, spec.tools), tool_call_id=tc["id"]))
    text = text_of(final.content).strip() if final is not None else ""
    if not text:
        text = "Could not finish this part of the request."
    return SpecialistResult(spec.key, spec.title, text, local[1:])


def compose(llm, user_message: str, findings: list) -> str:
    """One final answer from the specialists' findings."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", COMPOSER_SYSTEM), ("human", "Customer request:\n{request}\n\nSpecialist findings:\n{findings}")])
    body = "\n\n".join(f"{title}: {text}" for title, text in findings)
    out = (prompt | llm).invoke({"request": user_message, "findings": body})
    return text_of(out.content).strip() or "Done."
