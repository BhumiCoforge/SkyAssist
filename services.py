"""Business logic shared by the REST API and the AI agent."""
import logging
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from config import settings
from db import Booking, BookingStatus, Customer, Flight, Passenger, run_with_db_retry

log = logging.getLogger("skyassist.services")

CANCEL_FEE = settings.cancel_fee

# Customers say "Bangalore", "Bombay" or "BLR"; the database stores one official name per city.
CITY_ALIASES = {
    "bombay": "Mumbai", "bom": "Mumbai",
    "new delhi": "Delhi", "del": "Delhi",
    "bangalore": "Bengaluru", "blr": "Bengaluru",
    "madras": "Chennai", "maa": "Chennai",
    "calcutta": "Kolkata", "ccu": "Kolkata",
    "hyd": "Hyderabad", "goi": "Goa", "lko": "Lucknow",
}


# Policy (docs/refunds.md): name corrections of up to 3 characters are free until 24 hours before
# departure; full name changes are not allowed.
NAME_FIX_MAX_EDITS = 3
NAME_FIX_CUTOFF_HOURS = 24


def edit_distance(a: str, b: str) -> int:
    """Number of single-character insertions, deletions or replacements to turn a into b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class BookingError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status


def normalize_city(name: str) -> str:
    name = (name or "").strip()
    return CITY_ALIASES.get(name.lower(), name)


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def flight_dict(f: Flight) -> dict:
    return dict(id=f.id, flight_no=f.flight_no, airline=f.airline, origin=f.origin,
                destination=f.destination, departure=f.departure.isoformat(),
                arrival=f.arrival.isoformat(), price=f.price, seats=f.seats)


def booking_dict(b: Booking) -> dict:
    return dict(id=b.id, status=b.status, num_seats=b.num_seats, total_price=b.total_price,
                created_at=b.created_at.isoformat(), flight=flight_dict(b.flight),
                customer=dict(name=b.customer.name, email=b.customer.email, phone=b.customer.phone),
                passengers=[dict(name=p.name, age=p.age) for p in b.passengers])


def search_flights(db: Session, origin="", destination="", date="", max_price=0, passengers=1,
                   limit: int = 20, offset: int = 0) -> list:
    q = db.query(Flight).filter(Flight.seats >= max(passengers, 1))
    if origin:
        q = q.filter(Flight.origin.ilike(normalize_city(origin)))
    if destination:
        q = q.filter(Flight.destination.ilike(normalize_city(destination)))
    if max_price:
        q = q.filter(Flight.price <= max_price)
    start = datetime.now()
    if date:
        try:
            day = datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            raise BookingError("Date must be in YYYY-MM-DD format")
        q = q.filter(Flight.departure >= max(day, start), Flight.departure < day + timedelta(days=1))
    else:
        q = q.filter(Flight.departure >= start)
    return [flight_dict(f) for f in q.order_by(Flight.departure).offset(offset).limit(limit)]


def _clean_passengers(passengers: list[dict]) -> list[dict]:
    out = [dict(name=p["name"].strip(), age=p.get("age")) for p in passengers if p.get("name", "").strip()]
    if not 1 <= len(out) <= 9:
        raise BookingError("Provide between 1 and 9 passengers with names")
    return out


def check_bookable(db: Session, flight_id: int, n: int) -> Flight:
    f = db.get(Flight, flight_id)
    if not f:
        raise BookingError(f"Flight {flight_id} not found", 404)
    if f.departure <= datetime.now():
        raise BookingError("This flight has already departed")
    if f.seats < n:
        raise BookingError(f"Only {f.seats} seat(s) left on {f.flight_no}")
    return f


def create_booking(db: Session, flight_id: int, name: str, email: str, phone: str,
                   passengers: list[dict], idempotency_key: Optional[str] = None) -> dict:
    cleaned_passengers = _clean_passengers(passengers)
    seat_count = len(cleaned_passengers)
    clean_name = name.strip()
    clean_email = normalize_email(email)
    clean_phone = phone or ""

    if idempotency_key:
        existing = db.query(Booking).filter_by(idempotency_key=idempotency_key).first()
        if existing is not None:
            return booking_dict(existing)

    def _attempt_booking() -> Booking:
        db.rollback()
        f = check_bookable(db, flight_id, seat_count)
        try:
            cust = db.query(Customer).filter_by(email=clean_email).first()
            if cust is None:
                cust = Customer(name=clean_name, email=clean_email, phone=clean_phone)
                db.add(cust)
                db.flush()
            elif clean_phone and not cust.phone:
                cust.phone = clean_phone

            # Atomic seat reservation: two concurrent requests cannot both decrement the last seats.
            res = db.execute(
                update(Flight)
                .where(Flight.id == f.id, Flight.seats >= seat_count)
                .values(seats=Flight.seats - seat_count)
            )
            if res.rowcount != 1:
                db.rollback()
                raise BookingError("Those seats were just taken. Please search again.", 409)

            b = Booking(
                flight_id=f.id,
                customer_id=cust.id,
                num_seats=seat_count,
                total_price=round(f.price * seat_count, 2),
                idempotency_key=idempotency_key,
            )
            b.passengers = [Passenger(**p) for p in cleaned_passengers]
            db.add(b)
            db.commit()
            db.refresh(b)
            db.refresh(f)
            return b
        except IntegrityError:
            db.rollback()
            if idempotency_key:
                existing_after_race = db.query(Booking).filter_by(idempotency_key=idempotency_key).first()
                if existing_after_race is not None:
                    return existing_after_race
            raise BookingError("Could not save the booking. Please try again.", 409)
        except OperationalError:
            db.rollback()
            raise
        except Exception:
            db.rollback()
            raise

    try:
        b = run_with_db_retry(_attempt_booking, on_retry=db.rollback)
    except OperationalError as exc:
        db.rollback()
        log.error("database runtime error during booking flight_id=%s: %s", flight_id, exc)
        raise BookingError(
            "Database encountered a temporary issue while booking. No seats were lost; please retry.",
            503,
        )

    log.info("booking created id=%s flight=%s seats=%s", b.id, b.flight.flight_no, b.num_seats)
    return booking_dict(b)


def get_booking(db: Session, booking_id: int) -> Booking:
    """Internal lookup with no ownership check. Customer-facing code must use get_owned_booking."""
    b = db.get(Booking, booking_id)
    if not b:
        raise BookingError(f"Booking {booking_id} not found", 404)
    return b


def get_owned_booking(db: Session, booking_id: int, email: str) -> Booking:
    """Return the booking only if `email` is the one it was booked with.
    The same error is used for 'missing' and 'wrong email' so ids cannot be guessed."""
    b = db.get(Booking, booking_id)
    if not b or not email or b.customer.email != normalize_email(email):
        raise BookingError("No booking found with that ID and email", 404)
    return b


def refund_quote(b: Booking) -> dict:
    hours = (b.flight.departure - datetime.now()).total_seconds() / 3600
    if b.status == BookingStatus.PENDING_PAYMENT.value:
        return dict(refund=0, rule="Payment not completed; no refund is due")
    if b.status == BookingStatus.CANCELLED.value:
        return dict(refund=0, rule="Already cancelled")
    if hours <= 0:
        return dict(refund=0, rule="Flight has already departed")
    if hours > 72:
        return dict(refund=max(b.total_price - CANCEL_FEE, 0),
                    rule=f"More than 72h before departure: INR {CANCEL_FEE} fee")
    if hours >= 24:
        return dict(refund=round(b.total_price * 0.5, 2), rule="24-72h before departure: 50% refund")
    return dict(refund=0, rule="Less than 24h before departure: no refund")


def cancel_booking(db: Session, booking_id: int, email: str) -> dict:
    b = get_owned_booking(db, booking_id, email)
    if b.status == BookingStatus.CANCELLED.value:
        raise BookingError("Booking is already cancelled")
    if b.flight.departure <= datetime.now():
        raise BookingError("This flight has already departed and cannot be cancelled")
    quote = refund_quote(b)

    def _do_cancel() -> None:
        db.rollback()
        try:
            res = db.execute(
                update(Booking)
                .where(Booking.id == b.id, Booking.status == BookingStatus.CONFIRMED.value)
                .values(status=BookingStatus.CANCELLED.value)
            )
            if res.rowcount != 1:
                db.rollback()
                raise BookingError("Booking is already cancelled")
            db.execute(
                update(Flight)
                .where(Flight.id == b.flight_id)
                .values(seats=Flight.seats + b.num_seats)
            )
            db.commit()
        except Exception:
            db.rollback()
            raise

    try:
        run_with_db_retry(_do_cancel, on_retry=db.rollback)
    except OperationalError as exc:
        db.rollback()
        log.error("database runtime error during cancellation booking_id=%s: %s", booking_id, exc)
        raise BookingError(
            "Database encountered a temporary issue during cancellation. Please retry.",
            503,
        )

    db.refresh(b)
    db.refresh(b.flight)
    log.info("booking cancelled id=%s refund=%s", b.id, quote["refund"])
    return dict(booking=booking_dict(b), **quote)


def update_passengers(db: Session, booking_id: int, email: str, passengers: list[dict]) -> dict:
    b = get_owned_booking(db, booking_id, email)
    if b.status != BookingStatus.CONFIRMED.value:
        raise BookingError("Only confirmed bookings can be updated")
    if b.flight.departure <= datetime.now():
        raise BookingError("This flight has already departed")
    cleaned = _clean_passengers(passengers)
    if len(cleaned) != b.num_seats:
        raise BookingError(f"This booking has {b.num_seats} passenger(s); the count cannot change")
    hours_left = (b.flight.departure - datetime.now()).total_seconds() / 3600
    if hours_left < NAME_FIX_CUTOFF_HOURS:
        raise BookingError(f"Passenger details can only be changed until {NAME_FIX_CUTOFF_HOURS} hours "
                           "before departure")
    current = [p.name for p in sorted(b.passengers, key=lambda p: p.id)]
    for old, new in zip(current, cleaned):
        if edit_distance(old.casefold(), new["name"].casefold()) > NAME_FIX_MAX_EDITS:
            raise BookingError(
                f"Full name changes are not allowed. '{old}' can only be corrected by up to "
                f"{NAME_FIX_MAX_EDITS} characters.")

    def _do_update() -> None:
        db.rollback()
        try:
            b.passengers = [Passenger(**p) for p in cleaned]
            db.commit()
        except Exception:
            db.rollback()
            raise

    try:
        run_with_db_retry(_do_update, on_retry=db.rollback)
    except OperationalError as exc:
        db.rollback()
        log.error("database runtime error updating passengers booking_id=%s: %s", booking_id, exc)
        raise BookingError(
            "Database encountered a temporary issue while updating passengers. Please retry.",
            503,
        )

    db.refresh(b)
    return booking_dict(b)