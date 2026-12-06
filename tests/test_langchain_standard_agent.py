from langchain_core.messages import AIMessage, HumanMessage

import langchain_standard_agent as lsa
from tests.conftest import make_flight
from tests.fakes import ScriptedLLM, call


def test_standard_agent_uses_tools_and_remembers_the_thread(db):
    make_flight(db, flight_no="SA101")
    fake = ScriptedLLM(script=[
        call("search_flights", dict(origin="Delhi", destination="Mumbai")),
        AIMessage("Found SA101."),
        AIMessage("SA101 is the only one."),
    ])
    agent = lsa.build_agent(model=fake)
    assert lsa.ask(agent, "t1", "Show flights from Delhi to Mumbai") == "Found SA101."
    assert lsa.ask(agent, "t1", "Which one is cheapest?") == "SA101 is the only one."
    second_call = fake.seen[2]                                           # the third model call = turn 2
    assert any(isinstance(m, HumanMessage) and "Delhi to Mumbai" in m.content for m in second_call)


def test_threads_have_separate_memory(db):
    fake = ScriptedLLM(script=[AIMessage("Hello A."), AIMessage("Hello B.")])
    agent = lsa.build_agent(model=fake)
    lsa.ask(agent, "thread-a", "I am Asha")
    lsa.ask(agent, "thread-b", "Hi")
    assert not any("Asha" in str(m.content) for m in fake.seen[1])


def test_has_no_write_tools():
    names = {t.name for t in lsa.READ_ONLY_TOOLS}
    assert names == {"search_flights", "policy_lookup", "get_booking"}
