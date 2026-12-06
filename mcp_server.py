"""Phase 7: MCP server. Exposes SkyAssist's read-only tools to any MCP client (Claude Desktop,
IDE assistants, other agents) over stdio.

Run it:           python mcp_server.py
Claude Desktop:   add to claude_desktop_config.json
    {"mcpServers": {"skyassist": {"command": "python", "args": ["/full/path/to/SkyAssist-team/mcp_server.py"]}}}

Only READ tools are exposed. Booking and cancelling are deliberately left out: in the chat app they
need the customer to press Confirm and then pay, and an MCP client has no such step. Looking up a
booking still needs the booking id AND the email it was booked with, exactly like the website.

Never print to stdout in this file: stdout carries the MCP protocol itself. Logs go to stderr."""
import logging
import sys

try:                                                          # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:                                           # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp.exceptions import ToolError

import services as svc
from db import Base, SessionLocal, engine, seed
from rag import retrieve_policy

logging.basicConfig(level=logging.INFO, stream=sys.stderr)

server = _Server("SkyAssist")


@server.tool()
def search_flights(origin: str = "", destination: str = "", date: str = "", max_price: float = 0,
                   passengers: int = 1) -> list[dict]:
    """Search upcoming SkyAssist flights. date is YYYY-MM-DD, prices are in INR. Leave unused fields empty."""
    try:
        with SessionLocal() as db:
            return svc.search_flights(db, origin, destination, date, max_price, passengers, limit=10)
    except svc.BookingError as e:
        raise ToolError(e.message)     # expected failure: the client sees this message


@server.tool()
def policy_lookup(question: str) -> str:
    """Look up SkyAssist airline policy text: baggage, refunds, cancellation, check-in, delays,
    special assistance, pets, meals, loyalty. Returns numbered source passages."""
    return retrieve_policy(question)[0]


@server.tool()
def get_booking(booking_id: int, email: str) -> dict:
    """Check a booking. Needs the booking id and the email address it was booked with."""
    try:
        with SessionLocal() as db:
            return svc.booking_dict(svc.get_owned_booking(db, booking_id, email))
    except svc.BookingError as e:
        raise ToolError(e.message)     # expected failure: the client sees this message


@server.tool()
def cancellation_quote(booking_id: int, email: str) -> dict:
    """Preview the refund if a booking were cancelled now. Does NOT cancel anything."""
    try:
        with SessionLocal() as db:
            return svc.refund_quote(svc.get_owned_booking(db, booking_id, email))
    except svc.BookingError as e:
        raise ToolError(e.message)     # expected failure: the client sees this message


def main() -> None:
    Base.metadata.create_all(engine)
    seed()
    server.run()          # stdio transport


if __name__ == "__main__":
    main()
