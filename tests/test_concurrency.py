from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

import payments as pay
import services as svc
from db import Base, Booking, Flight


@pytest.fixture()
def temp_db(tmp_path):
    db_file = tmp_path / "test_concurrency.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 30.0},
    )

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=FULL;")
            cursor.execute("PRAGMA busy_timeout=30000;")
        finally:
            cursor.close()

    Base.metadata.create_all(engine)
    SessionTesting = sessionmaker(bind=engine, expire_on_commit=False)

    with SessionTesting() as db:
        f = Flight(
            flight_no="SA999",
            airline="SkyAir",
            origin="Delhi",
            destination="Mumbai",
            departure=datetime.now() + timedelta(days=2),
            arrival=datetime.now() + timedelta(days=2, hours=2),
            price=5000.0,
            seats=3,
        )
        db.add(f)
        db.commit()
        flight_id = f.id

    yield SessionTesting, flight_id
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_concurrent_bookings_never_overbook(temp_db):
    SessionTesting, flight_id = temp_db

    def _book_one(idx: int):
        with SessionTesting() as db:
            try:
                return svc.create_booking(
                    db=db,
                    flight_id=flight_id,
                    name=f"User {idx}",
                    email=f"user{idx}@example.com",
                    phone="9999999999",
                    passengers=[{"name": f"Pax {idx}", "age": 25}],
                )
            except svc.BookingError as exc:
                return {"error": exc.message, "status": exc.status}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_book_one, range(8)))

    successes = [r for r in results if "id" in r]
    conflicts = [r for r in results if r.get("status") == 409]

    assert len(successes) == 3
    assert len(conflicts) == 5

    with SessionTesting() as db:
        flight = db.get(Flight, flight_id)
        bookings = db.scalars(select(Booking).where(Booking.flight_id == flight_id)).all()
        assert flight.seats == 0
        assert len(bookings) == 3


def test_concurrent_payment_orders_never_overbook(temp_db, monkeypatch):
    SessionTesting, flight_id = temp_db
    monkeypatch.setattr(pay, "SessionLocal", SessionTesting)
    monkeypatch.setattr(pay.settings, "payment_provider", "demo")

    def _order_one(idx: int):
        try:
            return pay.create_booking_order(
                flight_id=flight_id,
                customer={"name": f"OrderUser {idx}", "email": f"order{idx}@example.com", "phone": "9999999999"},
                passengers=[{"name": f"OrderPax {idx}", "age": 28}],
                idempotency_key=f"concurrent-order-key-{idx}",
            )
        except pay.PaymentError as exc:
            return {"error": exc.message, "status": exc.status}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_order_one, range(8)))

    successes = [r for r in results if "booking_id" in r]
    conflicts = [r for r in results if r.get("status") == 409]

    assert len(successes) == 3
    assert len(conflicts) == 5

    with SessionTesting() as db:
        flight = db.get(Flight, flight_id)
        assert flight.seats == 0


def test_runtime_db_crash_rolls_back_and_retries_cleanly(temp_db):
    SessionTesting, flight_id = temp_db
    crashed_once = {"done": False}

    with SessionTesting() as db:
        orig_execute = db.execute

        def _flaky_execute(statement, *args, **kwargs):
            sql_text = str(statement).upper()
            if "UPDATE FLIGHTS" in sql_text and not crashed_once["done"]:
                crashed_once["done"] = True
                raise OperationalError(sql_text, {}, Exception("disk I/O crash simulated"))
            return orig_execute(statement, *args, **kwargs)

        with patch.object(db, "execute", side_effect=_flaky_execute):
            booking = svc.create_booking(
                db=db,
                flight_id=flight_id,
                name="Resilient User",
                email="resilient@example.com",
                phone="9876543210",
                passengers=[{"name": "Resilient Pax", "age": 30}],
                idempotency_key="idem-crash-test-1",
            )

        assert crashed_once["done"] is True
        assert booking["num_seats"] == 1

        duplicate = svc.create_booking(
            db=db,
            flight_id=flight_id,
            name="Resilient User",
            email="resilient@example.com",
            phone="9876543210",
            passengers=[{"name": "Resilient Pax", "age": 30}],
            idempotency_key="idem-crash-test-1",
        )
        assert duplicate["id"] == booking["id"]

        flight = db.get(Flight, flight_id)
        assert flight.seats == 2


def test_unrecoverable_db_crash_returns_503_and_preserves_seats(temp_db):
    SessionTesting, flight_id = temp_db

    with SessionTesting() as db:
        def _always_crash(statement, *args, **kwargs):
            sql_text = str(statement).upper()
            if "UPDATE FLIGHTS" in sql_text:
                raise OperationalError(sql_text, {}, Exception("fatal database I/O failure"))
            raise OperationalError(sql_text, {}, Exception("fatal database I/O failure"))

        with patch.object(db, "execute", side_effect=_always_crash):
            with pytest.raises(svc.BookingError) as exc_info:
                svc.create_booking(
                    db=db,
                    flight_id=flight_id,
                    name="Crash User",
                    email="crash@example.com",
                    phone="9876543210",
                    passengers=[{"name": "Crash Pax", "age": 29}],
                )
            assert exc_info.value.status == 503

    with SessionTesting() as db:
        flight = db.get(Flight, flight_id)
        assert flight.seats == 3