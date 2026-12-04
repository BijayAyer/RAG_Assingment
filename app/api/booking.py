from fastapi import APIRouter, Depends, HTTPException, Request
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import BookingConfirmRequest, BookingResponse
from app.services.booking_service import confirm_booking
from app.services.memory_service import ChatMemory

router = APIRouter()


def get_redis(request: Request) -> Redis:
    return request.app.state.redis


@router.post("/confirm", response_model=BookingResponse)
async def confirm_interview_booking(
    request: BookingConfirmRequest,
    redis_client: Redis = Depends(get_redis),
    db: Session = Depends(get_db),
) -> BookingResponse:
    try:
        booking = await confirm_booking(request.session_id, ChatMemory(redis_client), db)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RedisError as exc:
        raise HTTPException(status_code=503, detail="Redis chat memory is unavailable.") from exc
    return BookingResponse.model_validate(
        {
            "booking_id": booking.id,
            "candidate_name": booking.candidate_name,
            "candidate_email": booking.candidate_email,
            "interview_date": booking.interview_date,
            "interview_time": booking.interview_time,
            "status": booking.status,
        }
    )
