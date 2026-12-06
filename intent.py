"""Phase 6: intent classification and query routing.

Every chat message is classified BEFORE the agent runs:
  flight_search | policy | booking | mixed | chitchat | off_topic
and the route decides what happens next:
  * chitchat / off_topic  -> a fixed reply, no agent and no LLM call (cheaper, safer)
  * flight_search / policy / booking -> the agent only gets the tools that intent needs
  * mixed (several topics, or a follow-up like "the second one") -> all tools

Cheap keyword rules run first (free, instant, testable). Only a message with no keyword at all and no
conversation history yet is sent to the LLM classifier. If anything is unsure the route is `mixed`,
which behaves exactly like the old agent, so routing can narrow behaviour but never break it."""
import json
import logging
import re
from dataclasses import dataclass

log = logging.getLogger("skyassist.intent")

FLIGHT, POLICY, BOOKING, MIXED, CHITCHAT, OFF_TOPIC = (
    "flight_search", "policy", "booking", "mixed", "chitchat", "off_topic")
INTENTS = (FLIGHT, POLICY, BOOKING, MIXED, CHITCHAT, OFF_TOPIC)

ALL_TOOLS = ("search_flights", "policy_lookup", "get_booking", "request_booking", "request_cancellation")
TOOLS_FOR = {
    FLIGHT: ("search_flights",),
    POLICY: ("policy_lookup",),
    BOOKING: ("search_flights", "get_booking", "request_booking", "request_cancellation"),
    MIXED: ALL_TOOLS,
}

REPLIES = {
    CHITCHAT: "Hi! I can search flights, book or cancel tickets, and answer questions about baggage, "
              "check-in, refunds and other airline policies. What would you like to do?",
    OFF_TOPIC: "Sorry, I can only help with flights, bookings and SkyAssist airline policies. "
               "Is there something about your trip I can help with?",
}

_RULES = {
    FLIGHT: re.compile(
        r"\b((?<!my )flights?|fly|flying|depart\w*|arriv\w*|cheapest|fares?|seats? available|schedule|"
        r"from \w+ to \w+|nonstop)\b", re.I),
    POLICY: re.compile(
        r"\b(baggage|luggage|cabin bag|check-?in|boarding|polic(y|ies)|rules?|allowance|"
        r"cancellation (charges?|fees?|rules?|policy)|refund (policy|timeline|time)|delays?|delayed|"
        r"pets?|dogs?|cats?|animals?|refunds?|infants?|wheelchair|special assistance|meals?|wi-?fi|skymiles|loyalty|"
        r"unaccompanied|pregnan\w+|power ?banks?)\b", re.I),
    BOOKING: re.compile(
        r"(\bbook(ing|ings|ed)?\b|\bcancel\b|\bmy (ticket|reservation)\b|booking id|"
        r"\bpassenger (name|details)\b|\bchange (the )?name\b|\bpay(ment)?\b|#\d+)", re.I),
}
_CHITCHAT = re.compile(
    r"^\s*(hi+|hello+|hey+|hola|namaste|thanks?( you)?|thank u|ok(ay)?|bye|goodbye|"
    r"good (morning|afternoon|evening)|how are you\??)\W*$", re.I)
_OFF_TOPIC = re.compile(
    r"\b(poem|joke|recipe|bitcoin|crypto|stock (market|price)|homework|essay|write (a |some )?(code|script)|"
    r"python (code|script)|song lyrics|movie|football|cricket score|who (won|is the president)|"
    r"capital of|horoscope|translate)\b", re.I)


@dataclass(frozen=True)
class Route:
    intent: str
    source: str            # "rules" | "llm" | "history" | "default" | "disabled"
    tools: tuple = ALL_TOOLS
    domains: tuple = ()    # which of flight_search / policy / booking the keywords matched (Phase 7)

    @property
    def reply(self) -> str | None:
        return REPLIES.get(self.intent)


def _route(intent: str, source: str, domains: tuple = ()) -> Route:
    return Route(intent, source, TOOLS_FOR.get(intent, ()), domains)


def domains(message: str) -> set[str]:
    """Which topics (flight_search, policy, booking) the message's keywords touch."""
    return {k for k, rx in _RULES.items() if rx.search(message)}


def classify_by_rules(message: str) -> str | None:
    """Return an intent, or None when no keyword matches at all."""
    if _CHITCHAT.match(message):
        return CHITCHAT
    hits = domains(message)
    if not hits:
        return OFF_TOPIC if _OFF_TOPIC.search(message) else None
    if len(hits) == 1:
        return next(iter(hits))
    if hits == {FLIGHT, BOOKING}:      # "book the second flight": the booking tools can also search
        return BOOKING
    return MIXED


LLM_PROMPT = (
    "Classify the customer message for an airline assistant. Reply with ONE JSON object only, "
    'like {"intent": "policy"}. Allowed intents:\n'
    "- flight_search: looking for flights, times, prices\n"
    "- policy: questions about airline rules (baggage, check-in, refunds, delays, pets, meals, loyalty)\n"
    "- booking: book, view, change or cancel a booking\n"
    "- mixed: needs more than one of the above\n"
    "- chitchat: greeting or thanks\n"
    "- off_topic: nothing to do with flying with this airline\n\n"
    "Message: {message}")


def parse_llm_intent(text: str) -> str | None:
    m = re.search(r"\{.*?\}", text or "", re.S)
    if not m:
        return None
    try:
        value = json.loads(m.group(0)).get("intent")
    except (ValueError, AttributeError):
        return None
    return value if value in INTENTS else None


def classify_by_llm(message: str, llm) -> str | None:
    try:
        out = llm.invoke(LLM_PROMPT.replace("{message}", message[:500]))
        content = out.content if isinstance(out.content, str) else "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in out.content)
        return parse_llm_intent(content)
    except Exception as exc:                 # classifier trouble must never block a customer
        log.warning("intent LLM failed, falling back to mixed: %s", exc)
        return None


def route(message: str, has_history: bool = False, llm_factory=None) -> Route:
    """Decide how to handle a message. `llm_factory` is only called for keyword-free first messages."""
    label = classify_by_rules(message)
    if label:
        return _route(label, "rules", tuple(sorted(domains(message))))
    if has_history:                          # "the second one", "yes, my email is ..." -> context decides
        return _route(MIXED, "history")
    if llm_factory is not None:
        label = classify_by_llm(message, llm_factory())
        if label:
            return _route(label, "llm")
    return _route(MIXED, "default")
