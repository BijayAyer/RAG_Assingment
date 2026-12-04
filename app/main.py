from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, HTTPException, Request
from openai import APIError
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.orm import Session

from app.api.booking import router as booking_router
from app.api.ingestion import router as ingestion_router
from app.config import settings
from app.database import get_db, initialize_database
from app.schemas import ChatRequest, ChatResponse
from app.services.chat_service import respond


def get_redis(request: Request) -> Redis:
    return request.app.state.redis


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    initialize_database()
    app.state.redis = Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        yield
    finally:
        await app.state.redis.aclose()


app = FastAPI(
    title="Palm Mind Document Assistant",
    description="Document-grounded conversational assistant with interview booking.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Palm Mind Document Assistant"}


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    redis_client: Redis = Depends(get_redis),
    db: Session = Depends(get_db),
) -> ChatResponse:
    try:
        result = await respond(request.message, request.session_id, redis_client, db)
    except RedisError as exc:
        raise HTTPException(status_code=503, detail="Redis chat memory is unavailable.") from exc
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"Chat processing failed: {exc}") from exc
    return ChatResponse.model_validate(result)


app.include_router(ingestion_router, prefix="/document", tags=["Document Ingestion"])
app.include_router(booking_router, prefix="/booking", tags=["Interview Booking"])
