from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from redis.asyncio import Redis
from sqlalchemy.orm import Session

from app.config import settings
from app.services.booking_service import handle_booking_message
from app.services.memory_service import ChatMemory
from app.services.model_service import llm
from app.services.vector_service import retrieve_documents


NO_CONTEXT_ANSWER = "I could not find this information in the uploaded documents."


async def respond(
    message: str,
    session_id: str | None,
    redis_client: Redis,
    db: Session,
) -> dict:
    """Handle a booking turn or answer from manually retrieved document context."""
    session_id = session_id or str(uuid4())
    memory = ChatMemory(redis_client)
    history = await memory.get_history(session_id)

    booking_response = await handle_booking_message(session_id, message, memory, db)
    if booking_response:
        await memory.append_turn(session_id, message, booking_response["answer"])
        return {"session_id": session_id, **booking_response, "sources": []}

    retrieval_context = [
        item["content"]
        for item in history
        if item["role"] == "user"
    ][-max(settings.chat_history_limit // 2, 1):]
    retrieval_query = "\n".join([*retrieval_context, message])
    matches = await retrieve_documents(retrieval_query)

    if not matches:
        answer = NO_CONTEXT_ANSWER
    else:
        context = "\n\n".join(
            f"[Source {index + 1}: {match['filename'] or 'unknown file'}, "
            f"page {match['page'] if match['page'] is not None else 'unknown'}]\n"
            f"{match['page_content']}"
            for index, match in enumerate(matches)
        )
        prompt = [
            SystemMessage(
                content=(
                    "Answer the user using only the supplied document context. Do not invent facts. "
                    "If the answer is not present in the context, say: "
                    f"'{NO_CONTEXT_ANSWER}' Include source filenames and page numbers when relevant.\n\n"
                    f"Retrieved document context:\n{context}"
                )
            )
        ]
        prompt.extend(
            HumanMessage(content=item["content"]) if item["role"] == "user"
            else AIMessage(content=item["content"])
            for item in history
        )
        prompt.append(HumanMessage(content=message))
        llm_response = await llm.ainvoke(prompt)
        answer = llm_response.content
        if not isinstance(answer, str):
            answer = str(answer)

    sources = [
        {
            "document_id": match["document_id"],
            "filename": match["filename"],
            "page": match["page"],
            "chunk_index": match["chunk_index"],
            "score": match["score"],
        }
        for match in matches
    ]
    await memory.append_turn(session_id, message, answer)
    return {
        "session_id": session_id,
        "answer": answer,
        "sources": sources,
        "booking_status": None,
        "booking": None,
    }
