from langchain_openai import OpenAIEmbeddings, ChatOpenAI

BASE_URL = "http://127.0.0.1:1234/v1"
API_KEY = "lm-studio"

EMBED_MODEL = "text-embedding-nomic-embed-text-v1.5"
CHAT_MODEL = "qwen3-vl-8b-instruct"


embed = OpenAIEmbeddings(
    model=EMBED_MODEL,
    base_url=BASE_URL,
    api_key=API_KEY,
    check_embedding_ctx_length=False,
)

llm = ChatOpenAI(
    model=CHAT_MODEL,
    base_url=BASE_URL,
    api_key=API_KEY,
)