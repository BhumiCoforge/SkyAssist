"""Regression tests for the smaller fixes: expiry race, stuck cancellations, rate limiting."""
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

import payments
import ratelimit
from config import settings
from db import Booking, Flight, Payment, SessionLocal
from main import app

client = TestClient(app)


def body(fid, email="asha@example.com"):
    return dict(flight_id=fid, customer=dict(name="Asha Rao", email=email, phone=""),
                passengers=[dict(name="Asha Rao")])


def test_expiry_never_overwrites_a_paid_booking(flight):
    order = client.post("/bookings", json=body(flight.id)).json()
    bid = order["booking_id"]
    with SessionLocal() as db:
        db.get(Booking, bid).payment_expires_at = datetime.now() - timedelta(seconds=1)
        db.commit()
    worker = SessionLocal()
    stale = worker.get(Booking, bid)                                   # worker has read it as PENDING
    with SessionLocal() as db:                                         # ...the customer pays in between
        db.execute(update(Booking).where(Booking.id == bid).values(status="CONFIRMED", payment_expires_at=None))
        db.query(Payment).filter_by(booking_id=bid).first().status = "PAID"
        db.commit()
        seats = db.get(Flight, flight.id).seats
    assert payments.expire_pending_booking(worker, stale) is False
    with SessionLocal() as db:
        assert db.get(Booking, bid).status == "CONFIRMED"
        assert db.get(Flight, flight.id).seats == seats               # seat was not handed back


def test_expiry_still_releases_unpaid_booking(flight):
    order = client.post("/bookings", json=body(flight.id)).json()
    with SessionLocal() as db:
        before = db.get(Flight, flight.id).seats
        b = db.get(Booking, order["booking_id"])
        assert payments.expire_pending_booking(db, b) is True
        assert db.get(Flight, flight.id).seats == before + 1
        assert db.get(Booking, b.id).status == "CANCELLED"


def test_unexpected_error_during_refund_restores_booking(flight, monkeypatch):
    order = client.post("/bookings", json=body(flight.id)).json()
    bid = order["booking_id"]
    client.post(f"/bookings/{bid}/payment/demo", json=dict(
        email="asha@example.com", payment_order_id=order["payment_order_id"], outcome="success"))
    def boom(*a, **k):
        raise RuntimeError("unexpected crash")
    monkeypatch.setattr(payments, "process_refund", boom)
    with pytest.raises(RuntimeError):
        client.delete(f"/bookings/{bid}", params={"email": "asha@example.com"})
    with SessionLocal() as db:
        assert db.get(Booking, bid).status == "CONFIRMED"             # not stuck in CANCEL_PENDING


def test_rate_limit_returns_429_with_retry_after(flight, monkeypatch):
    ratelimit.reset()
    monkeypatch.setattr(settings, "rate_limit_booking_per_min", 2)
    assert client.post("/bookings", json=body(flight.id, "a@x.com")).status_code == 201
    assert client.post("/bookings", json=body(flight.id, "b@x.com")).status_code == 201
    r = client.post("/bookings", json=body(flight.id, "c@x.com"))
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    ratelimit.reset()


def test_chat_endpoint_is_rate_limited(monkeypatch):
    ratelimit.reset()
    monkeypatch.setattr(settings, "rate_limit_chat_per_min", 1)
    sid = dict(session_id="session-abcdef", message="hi")
    client.post("/chat", json=sid)
    assert client.post("/chat", json=sid).status_code == 429
    ratelimit.reset()