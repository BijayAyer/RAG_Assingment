import json

from redis.asyncio import Redis

from app.config import settings


class ChatMemory:
    """Store bounded chat history and booking drafts under separate Redis session keys."""

    def __init__(self, client: Redis, history_limit: int | None = None) -> None:
        self.client = client
        self.history_limit = history_limit or settings.chat_history_limit

    @staticmethod
    def _history_key(session_id: str) -> str:
        return f"chat:{session_id}:history"

    @staticmethod
    def _booking_key(session_id: str) -> str:
        return f"chat:{session_id}:booking"

    async def get_history(self, session_id: str) -> list[dict[str, str]]:
        entries = await self.client.lrange(self._history_key(session_id), 0, self.history_limit - 1)
        return [json.loads(entry) for entry in reversed(entries)]

    async def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        key = self._history_key(session_id)
        await self.client.lpush(
            key,
            json.dumps({"role": "assistant", "content": assistant_message}),
            json.dumps({"role": "user", "content": user_message}),
        )
        await self.client.ltrim(key, 0, self.history_limit - 1)

    async def get_booking(self, session_id: str) -> dict | None:
        value = await self.client.get(self._booking_key(session_id))
        return json.loads(value) if value else None

    async def set_booking(self, session_id: str, booking: dict) -> None:
        await self.client.set(self._booking_key(session_id), json.dumps(booking))

    async def clear_booking(self, session_id: str) -> None:
        await self.client.delete(self._booking_key(session_id))
