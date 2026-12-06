"""Phase 7: planning and the multi-agent supervisor."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent
import intent
import planner
from db import Booking
from tests.conftest import make_flight
from tests.fakes import ScriptedLLM, call

S1 = "session-multi-1"
FLIGHT, POLICY, BOOKING = intent.FLIGHT, intent.POLICY, intent.BOOKING
BOTH = "Find flights from Delhi to Mumbai and tell me the baggage allowance"


# ---------------------------------------------------------------- planner
def test_rule_plan_orders_flight_policy_booking():
    plan = planner.rule_plan({BOOKING, FLIGHT, POLICY})
    assert [s.agent for s in plan.steps] == [FLIGHT, POLICY, BOOKING] and plan.source == "rules"


def test_domains_found_by_intent_rules():
    assert intent.domains(BOTH) == {FLIGHT, POLICY}
    r = intent.route(BOTH)
    assert r.intent == intent.MIXED and r.source == "rules" and set(r.domains) == {FLIGHT, POLICY}


def test_parse_llm_plan_accepts_valid_json_and_fills_missing_topics():
    text = 'Plan: {"steps": [{"agent": "policy", "task": "Check baggage rules."}]}'
    plan = planner.parse_llm_plan(text, {FLIGHT, POLICY})
    assert plan.source == "llm" and [s.agent for s in plan.steps] == [FLIGHT, POLICY]
    assert plan.steps[1].task == "Check baggage rules."
    assert plan.steps[0].task == planner.DEFAULT_TASKS[FLIGHT]       # the LLM forgot flights: added back


def test_parse_llm_plan_rejects_nonsense():
    assert planner.parse_llm_plan("no json here", {FLIGHT, POLICY}) is None
    assert planner.parse_llm_plan('{"steps": "oops"}', {FLIGHT, POLICY}) is None
    assert planner.parse_llm_plan('{"steps": [{"agent": "hacker", "task": "x"}]}', {FLIGHT, POLICY}) is None
    assert planner.parse_llm_plan('{"steps": [{"agent": "policy", "task": "  "}]}', {FLIGHT, POLICY}) is None


def test_make_plan_uses_llm_then_falls_back():
    good = lambda: ScriptedLLM(script=[AIMessage(
        '{"steps": [{"agent": "flight_search", "task": "Delhi to Mumbai."}, {"agent": "policy", "task": "Baggage."}]}')])
    assert planner.make_plan(BOTH, {FLIGHT, POLICY}, good).source == "llm"
    bad = lambda: ScriptedLLM(script=[AIMessage("sorry")])
    assert planner.make_plan(BOTH, {FLIGHT, POLICY}, bad).source == "rules"
    broken = lambda: ScriptedLLM(script=[])                          # raises when called
    assert planner.make_plan(BOTH, {FLIGHT, POLICY}, broken).source == "rules"
    assert planner.make_plan(BOTH, {FLIGHT, POLICY}, None).source == "rules"


def test_single_topic_never_calls_the_planner_llm():
    never = lambda: pytest.fail("planner LLM must not run for one topic")
    assert planner.make_plan("flights", {FLIGHT}, never).source == "rules"


# ---------------------------------------------------------------- supervisor flow
@pytest.fixture
def team(monkeypatch):
    fake = ScriptedLLM()
    monkeypatch.setattr(agent, "_agent_llm", fake)
    monkeypatch.setattr(agent.settings, "intent_routing_enabled", True)
    monkeypatch.setattr(agent.settings, "intent_use_llm", False)
    monkeypatch.setattr(agent.settings, "planning_use_llm", False)
    monkeypatch.setattr(agent.settings, "multi_agent_enabled", True)
    sources = [{"n": 1, "file": "baggage.md", "section": "Cabin baggage", "score": 0.5, "snippet": "7 kg"}]
    monkeypatch.setattr(agent, "retrieve_policy", lambda q, k=None: ("[1] cabin bag 7 kg", sources))
    return fake


def test_two_topics_run_two_specialists_and_one_composed_answer(db, team):
    make_flight(db, flight_no="SA101")
    team.script = [
        call("search_flights", dict(origin="Delhi", destination="Mumbai"), "f1"),
        AIMessage("1 flight, SA101, INR 5000."),                        # flight agent summary
        call("policy_lookup", dict(question="baggage allowance"), "p1"),
        AIMessage("Cabin bag up to 7 kg [1]."),                         # policy agent summary
        AIMessage("I found SA101 for you. Cabin bags can weigh up to 7 kg [1]."),   # composer
    ]
    r = agent.chat(S1, BOTH)
    assert r["answer"] == "I found SA101 for you. Cabin bags can weigh up to 7 kg [1]."
    assert [p["agent"] for p in r["plan"]] == [FLIGHT, POLICY]
    assert r["tools"] == ["search_flights", "policy_lookup"]
    assert r["flights"][0]["flight_no"] == "SA101"
    assert [s["cited"] for s in r["sources"]] == [True]
    # memory keeps the tool calls so a follow-up like "book the first one" still works,
    # and every tool call has its result (a valid conversation for the model)
    hist = agent.load_history(S1)
    assert [type(m).__name__ for m in hist] == [
        "HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert hist[1].tool_calls[0]["name"] == "search_flights" and hist[-1].content == r["answer"]


def test_later_specialist_sees_earlier_findings(db, team):
    make_flight(db, flight_no="SA101")
    team.script = [AIMessage("Found SA101."), AIMessage("Bags: 7 kg."), AIMessage("Final.")]
    agent.chat(S1, BOTH)
    policy_call = team.seen[1]                                         # second LLM call = policy agent
    brief = [m for m in policy_call if isinstance(m, HumanMessage)][-1].content
    assert "Found SA101." in brief and "Your part of the request" in brief
    composer_call = team.seen[2]
    assert "Found SA101." in str(composer_call[-1].content) and "Bags: 7 kg." in str(composer_call[-1].content)


def test_specialist_cannot_use_another_specialists_tool(db, team):
    f = make_flight(db, flight_no="SA101")
    team.script = [
        call("request_booking", dict(flight_id=f.id, passenger_names=["Asha Rao"], email="asha@example.com")),
        AIMessage("Could not do that."),                                # flight agent tried to book!
        AIMessage("Bags: 7 kg."), AIMessage("Final.")]
    r = agent.chat(S1, BOTH)
    tool_msgs = [m for m in agent.load_history(S1) if isinstance(m, ToolMessage)]
    assert "not available" in tool_msgs[0].content
    assert r["pending"] == [] and db.query(Booking).count() == 0


def test_booking_agent_queues_action_for_confirmation(db, team):
    f = make_flight(db, flight_no="SA101")
    msg = "Book flight 1 for Asha Rao, asha@example.com and what is the refund policy"
    assert intent.domains(msg) == {FLIGHT, POLICY, BOOKING}
    team.script = [
        AIMessage("Flight SA101 is available."),                        # flight agent, no tool needed
        AIMessage("Refund: fare minus INR 500 [1]."),                   # policy agent
        call("request_booking", dict(flight_id=f.id, passenger_names=["Asha Rao"], email="asha@example.com")),
        AIMessage("Queued the booking for confirmation."),              # booking agent
        AIMessage("I queued your booking, please press Confirm and then pay. Refund: fare minus INR 500 [1]."),
    ]
    r = agent.chat(S1, msg)
    assert [p["agent"] for p in r["plan"]] == [FLIGHT, POLICY, BOOKING]
    assert len(r["pending"]) == 1 and "SA101" in r["pending"][0]["summary"]
    assert db.query(Booking).count() == 0                               # nothing booked until Confirm


def test_specialist_that_runs_out_of_steps_does_not_crash_the_turn(db, team, monkeypatch):
    monkeypatch.setattr(agent.settings, "agent_max_steps", 1)
    make_flight(db, flight_no="SA101")
    team.script = [call("search_flights", {}, "a"), AIMessage("Bags: 7 kg."), AIMessage("Final answer.")]
    r = agent.chat(S1, BOTH)
    assert r["answer"] == "Final answer."
    hist = agent.load_history(S1)
    assert isinstance(hist[2], ToolMessage)                             # the tool call still has its result


def test_multi_agent_can_be_switched_off(db, team, monkeypatch):
    monkeypatch.setattr(agent.settings, "multi_agent_enabled", False)
    team.script = [AIMessage("One agent answered.")]
    r = agent.chat(S1, BOTH)
    assert r["answer"] == "One agent answered." and r["plan"] == [] and len(team.seen) == 1


def test_llm_plan_wording_reaches_the_specialist(db, team, monkeypatch):
    monkeypatch.setattr(agent.settings, "planning_use_llm", True)
    team.script = [
        AIMessage('{"steps": [{"agent": "flight_search", "task": "Delhi to Mumbai flights."}, '
                  '{"agent": "policy", "task": "Baggage allowance."}]}'),    # planner
        AIMessage("Found one."), AIMessage("7 kg."), AIMessage("Final.")]
    r = agent.chat(S1, BOTH)
    brief = [m for m in team.seen[1] if isinstance(m, HumanMessage)][-1].content    # flight agent's brief
    assert "Delhi to Mumbai flights." in brief
    assert r["plan"][0]["task"] == "Delhi to Mumbai flights."


def test_single_topic_still_uses_one_agent(db, team):
    make_flight(db, flight_no="SA101")
    team.script = [call("search_flights", dict(origin="Delhi", destination="Mumbai")), AIMessage("Found SA101.")]
    r = agent.chat(S1, "show me flights from Delhi to Mumbai")
    assert r["plan"] == [] and r["tools"] == ["search_flights"]
