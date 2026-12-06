"""Phase 7: the MCP server. Skipped automatically if the mcp package is not installed."""
import asyncio

import pytest

pytest.importorskip("mcp")

import mcp_server  # noqa: E402
from mcp_server import ToolError  # noqa: E402
import services as svc  # noqa: E402
from tests.conftest import make_flight  # noqa: E402


def test_exposes_only_read_tools():
    names = {t.name for t in asyncio.run(mcp_server.server.list_tools())}
    assert names == {"search_flights", "policy_lookup", "get_booking", "cancellation_quote"}
    assert not names & {"request_booking", "request_cancellation", "create_booking", "cancel_booking"}


def test_search_flights_tool(db):
    make_flight(db, flight_no="SA101")
    out = mcp_server.search_flights(origin="Delhi", destination="Mumbai")
    assert out[0]["flight_no"] == "SA101"
    with pytest.raises(ToolError, match="YYYY-MM-DD"):
        mcp_server.search_flights(date="20/12/2026")


def test_booking_tools_need_the_matching_email(db):
    f = make_flight(db)
    b = svc.create_booking(db, f.id, "Asha Rao", "asha@example.com", "", [dict(name="Asha Rao")])
    assert mcp_server.get_booking(b["id"], "asha@example.com")["id"] == b["id"]
    assert mcp_server.cancellation_quote(b["id"], "asha@example.com")["refund"] > 0
    with pytest.raises(ToolError, match="No booking found"):
        mcp_server.get_booking(b["id"], "thief@example.com")
    with pytest.raises(ToolError, match="No booking found"):
        mcp_server.cancellation_quote(b["id"], "thief@example.com")
    assert svc.get_owned_booking(db, b["id"], "asha@example.com").status == "CONFIRMED"   # quote cancelled nothing


def test_policy_tool_returns_text(monkeypatch):
    monkeypatch.setattr(mcp_server, "retrieve_policy", lambda q, k=None: ("[1] cabin bag 7 kg", []))
    assert "7 kg" in mcp_server.policy_lookup("cabin bag")


def test_a_tool_can_be_called_through_the_server(db):
    make_flight(db, flight_no="SA101")
    res = asyncio.run(mcp_server.server.call_tool("search_flights", {"origin": "Delhi", "destination": "Mumbai"}))
    failed = getattr(res, "is_error", getattr(res, "isError", None))      # mcp 2.x / 1.x spelling
    assert failed is False or failed is None
    assert "SA101" in str(res)


def test_a_failing_tool_is_reported_as_an_error_not_a_crash(db):
    try:
        res = asyncio.run(mcp_server.server.call_tool("get_booking", {"booking_id": 1, "email": "x@y.com"}))
    except Exception as exc:                                              # mcp 1.x raises instead
        assert "No booking found" in str(exc)
    else:
        assert getattr(res, "is_error", getattr(res, "isError", False)) is True
        assert "No booking found" in str(res)
