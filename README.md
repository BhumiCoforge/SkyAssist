# SkyAssist: AI-Powered Airline Support and Flight Booking Assistant

A website where customers search flights, book and manage tickets, pay at checkout, and chat with an AI assistant that answers airline policy questions from documents and performs actions after the customer confirms.

## Modules

| # | Module | Where |
|---|---|---|
| 1 | Flight management (search by route, date, price, seats; CRUD) | `main.py`, `services.py` |
| 2 | Booking management (book, view, update passengers, cancel with refund) | `main.py`, `services.py`, `payments.py`, `db.py` |
| 3 | AI chatbot (natural language, remembers the conversation) | `agent.py` |
| 4 | RAG airline support (chunking, embeddings, FAISS, cited answers) | `rag.py`, `docs/` |
| 5 | AI agent with confirmation workflow | `agent.py` |
| 6 | Payments (Razorpay test mode or a local demo checkout) and refunds | `payments.py` |
| 7 | Intent classification and query routing (Phase 6) | `intent.py`, `evals/run_intent_eval.py` |
| 8 | Rate limiting | `ratelimit.py` |
| 9 | Planning for multi-topic requests (Phase 7) | `planner.py` |
| 10 | Multi-agent supervisor: flight, policy and booking specialists (Phase 7) | `multiagent.py`, `agent.py` |
| 11 | MCP server exposing the read-only tools (Phase 7) | `mcp_server.py` |
| 12 | Phase 1 practice projects: Student, Employee, Library, Banking (OOP, polymorphism, JSON) | `phase1_practice/` |
| 13 | The same assistant built with LangChain's standard agent and memory classes (study module) | `langchain_standard_agent.py` |
| UI | Home, results, booking, payment, confirmation, chat, my bookings | `frontend/index.html` |

## How a request flows

1. The customer types a message and the browser calls `POST /chat`.
2. `intent.py` classifies the message (`flight_search`, `policy`, `booking`, `mixed`, `chitchat`, `off_topic`). Greetings and off-topic messages get a fixed reply with no LLM call. Every other intent only exposes the tools it needs.
3. A message about one topic goes to a single agent that decides which of its tools to call.
   A message about several topics ("find flights to Goa and tell me the baggage allowance") gets a short
   plan from `planner.py`, then one specialist per step (flight search, policy, booking) in `multiagent.py`.
   Each specialist only has its own tools and sees what the earlier ones found, and a composer writes one reply.
4. `search_flights` reads the SQLite database through SQLAlchemy. `policy_lookup` retrieves chunks from the FAISS index built from `docs/`.
5. The LLM combines the results into one answer. The frontend shows flight cards and policy sources inside the chat.
6. `request_booking` and `request_cancellation` only create a pending action. The customer presses Confirm in the chat (`POST /chat/confirm/{id}`).
7. After Confirm, a booking holds the seats and opens checkout. It becomes `CONFIRMED` only after payment. A cancellation runs the same refund code as the website.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # Mac/Linux: cp .env.example .env
# open .env, set your LLM key, and add PAYMENT_PROVIDER=demo for local development
uvicorn main:app --reload
```

- Website: http://127.0.0.1:8000
- API docs (Swagger, for testing): http://127.0.0.1:8000/docs

If you have an older `skyassist.db`, delete it once, because the tables changed. Sample flights for the next 45 days are created automatically on first start. The first policy question downloads the embedding model (internet needed once) and builds the index.

To use OpenAI or Gemini, install `langchain-openai` or `langchain-google-genai` and set `LLM_PROVIDER` and `LLM_MODEL` in `.env`.

### Payments

`PAYMENT_PROVIDER` decides how checkout works, and it defaults to `razorpay`:

- `razorpay`: needs `RAZORPAY_KEY_ID` (must start with `rzp_test_`) and `RAZORPAY_KEY_SECRET`. Only test keys are accepted.
- `demo`: a simulated checkout with no real payment check. Local development only. With any other setting the `/payment/demo` endpoint returns 403.

A booking is held for 15 minutes (`PAYMENT_ORDER_TTL_MINUTES`). If it is not paid in time, it is cancelled and the seats go back on sale.

### Other settings

| Setting | Default | Meaning |
|---|---|---|
| `INTENT_ROUTING_ENABLED` | `true` | `false` gives the plain agent back |
| `INTENT_USE_LLM` | `true` | Let the LLM classify keyword-free first messages |
| `MULTI_AGENT_ENABLED` | `true` | `false` makes one agent handle multi-topic messages too |
| `PLANNING_USE_LLM` | `true` | Let the LLM word the plan; the keyword plan is the fallback |
| `RATE_LIMIT_CHAT_PER_MIN` | `20` | Limit per IP for `/chat` and `/rag/ask` (0 = unlimited) |
| `RATE_LIMIT_BOOKING_PER_MIN` | `10` | Limit per IP for `POST /bookings` (0 = unlimited) |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/flights?origin=&destination=&date=YYYY-MM-DD&max_price=&passengers=` | Search flights |
| POST, GET, PUT, DELETE | `/flights`, `/flights/{id}` | Flight CRUD (admin key) |
| POST | `/bookings` | Hold seats and create a payment order (`PENDING_PAYMENT`) |
| POST | `/bookings/{id}/payment/verify` | Verify a Razorpay payment and confirm the booking |
| POST | `/bookings/{id}/payment/demo` | Simulated payment (demo mode only) |
| POST | `/bookings/{id}/payment/failure` | Record a failed payment |
| GET | `/bookings/{id}?email=` | Check a booking (needs the booking email) |
| PUT | `/bookings/{id}?email=` | Correct passenger names |
| GET | `/bookings/{id}/cancel-quote?email=` | Preview refund |
| DELETE | `/bookings/{id}?email=` | Cancel booking, issue the refund and release seats |
| POST | `/chat` | Message the AI assistant |
| POST | `/chat/confirm/{id}`, `/chat/decline/{id}` | Confirm or decline an AI action |
| POST | `/rag/ask` | Policy question and answer without the booking agent |
| POST | `/rag/rebuild` | Rebuild the index after editing `docs/` (admin key) |

### MCP server

`mcp_server.py` exposes four read-only tools (`search_flights`, `policy_lookup`, `get_booking`,
`cancellation_quote`) to any MCP client. Booking and cancelling are left out on purpose, because they need
the customer's Confirm and a payment. Run it with `python mcp_server.py`. To use it from Claude Desktop, add
this to `claude_desktop_config.json` (use your full path):

```json
{"mcpServers": {"skyassist": {"command": "python", "args": ["/full/path/to/SkyAssist-team/mcp_server.py"]}}}
```

Cancellation refunds follow `docs/refunds.md`: more than 72h before departure gives the fare minus INR 500, 24 to 72h gives 50%, under 24h gives nothing.

Passenger name changes follow the same document: a correction of up to 3 characters is free until 24 hours before departure. Full name changes are not allowed.

## Demo script

1. Home page: search Delhi to Mumbai, pick a flight, book it with two passengers, pay in the demo checkout, then open My Bookings and correct a spelling in a name.
2. Chat: "Hi, I want to book a flight from Delhi to Mumbai on 20 December. Show me flights under ₹7,000."
3. Chat: "What is the baggage allowance?" shows a cited policy answer.
4. Chat: "Book the second flight for me." Give a name and email, review the summary, press Confirm, then complete the payment.
5. Chat: "Cancel booking 1" shows the refund, then Confirm. A refund record is created.
6. Chat: "Find flights from Delhi to Goa tomorrow and tell me the cancellation charges" shows two tools in one answer.
7. Chat: "Write me a poem" gets a fixed reply with no LLM call.
8. Chat: "Find flights from Delhi to Goa and tell me the baggage allowance" shows the plan and two specialists
   in the server log (`plan (rules): ['flight_search', 'policy']`) and returns one combined answer.

## Testing

```bash
pytest                              # the full test suite
python mcp_server.py                # start the MCP server (needs: pip install mcp)
python evals/run_eval.py            # RAG retrieval quality (needs the embedding model)
python evals/run_intent_eval.py     # intent router accuracy (instant, no LLM)
```

Manual checklist:

- Book more seats than available (expect an error)
- Book with a missing name or invalid email
- Cancel twice (second attempt is rejected)
- Check that seats go down on booking and back up on cancel or payment expiry
- Restart the server and confirm bookings, chat memory and pending confirmations persist
- Ask something not covered by the policy documents (assistant should say it doesn't know)

## Known limitations

- Only SQLite is supported and tested. MySQL would need a driver, and the SQLite-specific startup migration and retry logic in `db.py` / `main.py` would need testing against it.
- Long-term memory across sessions (remembering a returning customer) is not built; chat memory is per session.
- No login. A booking is protected by its ID plus the email it was booked with.
- No Razorpay webhook yet. A customer who pays and then closes the browser before verification is not confirmed automatically.
- The rate limiter is in memory per process. With several workers, use Redis or a gateway instead.
- Policy documents and flights are sample data. Add real PDFs to `docs/` and call `/rag/rebuild`.
