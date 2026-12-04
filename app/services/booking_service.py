import re
from datetime import date, datetime, time
from typing import Any
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import InterviewBooking
from app.services.memory_service import ChatMemory
from app.services.model_service import llm


class BookingExtraction(BaseModel):
    booking_intent: bool = Field(description="Whether the user wants to book an interview.")
    candidate_name: str | None = None
    candidate_email: str | None = None
    interview_date: str | None = Field(default=None, description="Interview date as YYYY-MM-DD.")
    interview_time: str | None = Field(default=None, description="Interview time as 24-hour HH:MM.")


_EMAIL_PATTERN = re.compile(r"^[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?(?:\.[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?)+$", re.IGNORECASE)
_DATE_FIELDS = ("candidate_name", "candidate_email", "interview_date", "interview_time")
_QUESTIONS = {
    "candidate_name": "May I know your name?",
    "candidate_email": "What is your email address?",
    "interview_date": "What date would you prefer?",
    "interview_time": "What time would you prefer?",
}


async def extract_booking(message: str, known: dict[str, Any]) -> BookingExtraction:
    extractor = llm.with_structured_output(BookingExtraction)
    return await extractor.ainvoke(
        [
            SystemMessage(
                content=(
                    "Identify whether the user intends to book an interview and extract only details "
                    "provided in their latest message. Normalize dates to YYYY-MM-DD and times to HH:MM "
                    "24-hour format. Never infer missing details. If the latest message is a reply in an "
                    "active interview booking, set booking_intent=true."
                )
            ),
            HumanMessage(content=f"Known booking details: {known}\nLatest user message: {message}"),
        ]
    )


def _parse_time(value: str) -> time:
    for pattern in ("%H:%M", "%I:%M %p", "%I %p", "%H:%M:%S"):
        try:
            return datetime.strptime(value.strip(), pattern).time()
        except ValueError:
            continue
    raise ValueError("Please provide a valid interview time, such as 10:00 AM.")


def _validate_slot(field: str, value: str) -> str:
    if field == "candidate_name":
        name = value.strip()
        if not name or len(name) > 200:
            raise ValueError("Please provide a valid name (up to 200 characters).")
        return name
    if field == "candidate_email":
        email = value.strip()
        local_part = email.rpartition("@")[0]
        if (
            not _EMAIL_PATTERN.fullmatch(email)
            or local_part.startswith(".")
            or local_part.endswith(".")
            or ".." in local_part
        ):
            raise ValueError("That email address does not appear valid. Please provide a valid email address.")
        return email.lower()
    if field == "interview_date":
        try:
            interview_date = date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValueError("Please provide a valid interview date.") from exc
        if interview_date < date.today():
            raise ValueError("The interview date must be today or later. What date would you prefer?")
        return interview_date.isoformat()
    if field == "interview_time":
        return _parse_time(value).strftime("%H:%M")
    return value


def _missing_field(booking: dict[str, Any]) -> str | None:
    return next((field for field in _DATE_FIELDS if not booking.get(field)), None)


async def handle_booking_message(
    session_id: str,
    message: str,
    memory: ChatMemory,
    db: Session,
) -> dict[str, Any] | None:
    draft = await memory.get_booking(session_id)
    if draft and draft.get("awaiting_confirmation"):
        confirmation = message.strip().lower()
        if confirmation in {"yes", "yes please", "confirm", "confirmed", "save it", "save"}:
            booking = await save_booking(db, session_id, memory, draft)
            return {
                "answer": (
                    f"Your interview booking is confirmed. Booking ID: {booking.id}. "
                    f"{booking.interview_date.isoformat()} at {booking.interview_time.strftime('%H:%M')}."
                ),
                "booking_status": "confirmed",
                "booking": {
                    "booking_id": booking.id,
                    "candidate_name": booking.candidate_name,
                    "candidate_email": booking.candidate_email,
                    "interview_date": booking.interview_date,
                    "interview_time": booking.interview_time,
                    "status": booking.status,
                },
            }
        if confirmation in {"no", "no thanks", "cancel", "do not save", "don't save"}:
            await memory.clear_booking(session_id)
            return {
                "answer": "The interview booking was not saved.",
                "booking_status": "cancelled",
                "booking": None,
            }

    booking_terms = ("book", "booking", "interview", "schedule", "reschedule")
    if not draft and not any(term in message.lower() for term in booking_terms):
        return None

    extracted = await extract_booking(message, draft or {})
    if not extracted.booking_intent:
        return None
    draft = draft or {
        "candidate_name": None,
        "candidate_email": None,
        "interview_date": None,
        "interview_time": None,
        "awaiting_confirmation": False,
    }

    validation_error = None
    for field in _DATE_FIELDS:
        value = getattr(extracted, field)
        if value:
            try:
                draft[field] = _validate_slot(field, value)
            except ValueError as exc:
                draft[field] = None
                validation_error = str(exc)
                break

    missing = _missing_field(draft)
    if missing:
        await memory.set_booking(session_id, draft)
        return {
            "answer": validation_error or _QUESTIONS[missing],
            "booking_status": "collecting",
            "booking": None,
        }

    draft["awaiting_confirmation"] = True
    await memory.set_booking(session_id, draft)
    return {
        "answer": (
            "Your booking details are complete. Please confirm before I save the booking: "
            f"{draft['candidate_name']}, {draft['candidate_email']}, "
            f"{draft['interview_date']} at {draft['interview_time']}. Reply yes to confirm or no to cancel."
        ),
        "booking_status": "awaiting_confirmation",
        "booking": None,
    }


async def save_booking(
    db: Session,
    session_id: str,
    memory: ChatMemory,
    draft: dict[str, Any],
) -> InterviewBooking:
    if not draft.get("awaiting_confirmation") or _missing_field(draft):
        raise ValueError("Complete booking details and explicit confirmation are required.")

    interview_date = date.fromisoformat(draft["interview_date"])
    interview_time = _parse_time(draft["interview_time"])
    existing = db.scalar(
        select(InterviewBooking).where(
            InterviewBooking.candidate_email == draft["candidate_email"],
            InterviewBooking.interview_date == interview_date,
            InterviewBooking.interview_time == interview_time,
        )
    )
    if existing:
        await memory.clear_booking(session_id)
        return existing

    booking = InterviewBooking(
        id=str(uuid4()),
        candidate_name=draft["candidate_name"],
        candidate_email=draft["candidate_email"],
        interview_date=interview_date,
        interview_time=interview_time,
        status="confirmed",
    )
    db.add(booking)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.scalar(
            select(InterviewBooking).where(
                InterviewBooking.candidate_email == draft["candidate_email"],
                InterviewBooking.interview_date == interview_date,
                InterviewBooking.interview_time == interview_time,
            )
        )
        if not existing:
            raise
        booking = existing
    await memory.clear_booking(session_id)
    return booking


async def confirm_booking(
    session_id: str,
    memory: ChatMemory,
    db: Session,
) -> InterviewBooking:
    draft = await memory.get_booking(session_id)
    if not draft:
        raise ValueError("No interview booking draft exists for this session.")
    return await save_booking(db, session_id, memory, draft)
