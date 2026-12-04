from langchain_openai import OpenAIEmbeddings, ChatOpenAI

from app.config import settings

embed = OpenAIEmbeddings(
    model=settings.embed_model,
    base_url=settings.base_url,
    api_key=settings.api_key,
    check_embedding_ctx_length=False,
)

llm = ChatOpenAI(
    model=settings.chat_model,
    base_url=settings.base_url,
    api_key=settings.api_key,
)