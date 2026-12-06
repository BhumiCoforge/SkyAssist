# SkyAssist learning guide

Read in this order. Each step says what to look for. Run `pytest` any time: it shows how each piece is meant to behave.

## 1. The data and the rules (Phases 1-2)
1. `db.py` - the tables (flights, customers, bookings, payments, refunds) and how SQLite is configured.
2. `schemas.py` - Pydantic models: how incoming requests are validated.
3. `services.py` - the business rules: booking, seat counting, cancellation refunds, name-change policy.
4. `routers/bookings.py`, `routers/flights.py` - the REST endpoints, kept thin. Try them at http://127.0.0.1:8000/docs
5. `payments.py` - payment orders, verification, refunds. Read `expire_pending_booking` and `cancel_paid_booking`: they show how to avoid two requests overwriting each other.

## 2. AI building blocks (Phases 3-5)
6. `rag.py` - documents -> chunks -> embeddings -> FAISS -> retrieval -> cited answer. The relevance threshold is tuned with `evals/run_eval.py`.
7. `agent.py` - tools (`search_flights`, `policy_lookup`...), memory saved in the database, the human-in-the-loop Confirm step.
8. `langchain_standard_agent.py` - the same idea using LangChain's ready-made `create_agent` + memory. Compare it with `agent.py`.

## 3. Routing and teams of agents (Phases 6-7)
9. `intent.py` - decides what a message is about, using cheap keyword rules first and the LLM only if needed. Test it: `python evals/run_intent_eval.py`.
10. `planner.py` - splits a multi-topic message into one task per specialist.
11. `multiagent.py` - the specialists (flight, policy, booking) and the composer that writes one answer.
12. `mcp_server.py` - the same tools offered to any MCP client (`python mcp_server.py`).

## 4. Safety and quality
- `ratelimit.py` - limits requests per IP.
- `tests/` - 120+ tests. `tests/fakes.py` has the scripted fake LLM that makes agent tests fast and free.
- `phase1_practice/` - Student, Employee, Library, Banking systems. Look at how `Employee.monthly_pay()` and `Account.available()` behave differently per subclass: that is polymorphism.

## Ideas to try once you understand it
- Change `RAG_MIN_SCORE` in `.env` and re-run `python evals/run_eval.py` to see retrieval change.
- Add a new keyword to `intent.py`, add a row to `evals/intent_golden.json`, and re-run the eval.
- Set `MULTI_AGENT_ENABLED=false` and compare the answer to a message like "Find flights to Goa and tell me the baggage allowance".
- Read the log line `plan (rules): [...]` while you send a multi-topic message.

## Not built yet (be honest about these when presenting)
MySQL support, a Razorpay webhook, login, long-term memory across sessions, more than one knowledge domain.
