"""Phase 7: planning.

When one message touches several topics ("find flights to Goa AND tell me the baggage allowance"),
the assistant first writes a short plan: one task per specialist agent (see multiagent.py).

Two ways to build the plan:
  * rules (free, deterministic): one default task per topic found by intent.domains()
  * LLM (optional): writes a task wording specific to this message. Its output is validated, any topic
    it forgets is added back, and if it fails or returns nonsense we fall back to the rules plan.

Order is always flight search -> policy -> booking, because booking only queues an action for the
customer to confirm and should come last."""
import json
import logging
import re
from dataclasses import dataclass

from intent import BOOKING, FLIGHT, POLICY

log = logging.getLogger("skyassist.planner")

AGENT_ORDER = (FLIGHT, POLICY, BOOKING)

DEFAULT_TASKS = {
    FLIGHT: "Find the flights that match the customer's request.",
    POLICY: "Look up the airline policy the customer asked about.",
    BOOKING: "Handle the booking, cancellation or booking lookup the customer asked for.",
}

PLAN_PROMPT = (
    "You split a customer's airline request into tasks for specialist agents.\n"
    "Available agents: {agents}.\n"
    "- flight_search: finds flights\n"
    "- policy: answers airline policy questions (baggage, refunds, check-in, delays)\n"
    "- booking: books, looks up or cancels a booking (the customer confirms afterwards)\n\n"
    'Reply with ONE JSON object only, like {"steps": [{"agent": "flight_search", "task": "..."}]}.\n'
    "Use each agent at most once and write each task as one short sentence.\n\n"
    "Customer message: {message}")


@dataclass(frozen=True)
class Step:
    agent: str
    task: str


@dataclass(frozen=True)
class Plan:
    steps: tuple
    source: str            # "rules" | "llm"

    def as_list(self) -> list[dict]:
        return [dict(agent=s.agent, task=s.task) for s in self.steps]


def rule_plan(domains) -> Plan:
    steps = tuple(Step(a, DEFAULT_TASKS[a]) for a in AGENT_ORDER if a in domains)
    return Plan(steps, "rules")


def parse_llm_plan(text: str, domains) -> Plan | None:
    """Turn the LLM's reply into a valid Plan, or None if it cannot be trusted."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        raw = json.loads(m.group(0)).get("steps")
    except (ValueError, AttributeError):
        return None
    if not isinstance(raw, list):
        return None
    tasks: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        agent, task = item.get("agent"), item.get("task")
        if agent in domains and agent not in tasks and isinstance(task, str) and task.strip():
            tasks[agent] = task.strip()[:200]
    if not tasks:
        return None
    for a in domains:                      # never drop a topic the customer asked about
        tasks.setdefault(a, DEFAULT_TASKS[a])
    return Plan(tuple(Step(a, tasks[a]) for a in AGENT_ORDER if a in tasks), "llm")


def make_plan(message: str, domains, llm_factory=None) -> Plan:
    domains = {d for d in domains if d in AGENT_ORDER}
    if llm_factory is not None and len(domains) >= 2:
        try:
            prompt = (PLAN_PROMPT.replace("{agents}", ", ".join(a for a in AGENT_ORDER if a in domains))
                      .replace("{message}", message[:500]))
            out = llm_factory().invoke(prompt)
            content = out.content if isinstance(out.content, str) else "".join(
                b.get("text", "") if isinstance(b, dict) else str(b) for b in out.content)
            plan = parse_llm_plan(content, domains)
            if plan:
                return plan
        except Exception as exc:           # planning trouble must never block a customer
            log.warning("LLM planning failed, using the rules plan: %s", exc)
    return rule_plan(domains)
