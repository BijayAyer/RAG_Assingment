from fastapi import FastAPI
from pydantic import BaseModel , Field , field_validator
from app.api.ingestion import router as ingestion_router



class ChatRequest(BaseModel):
    message: str = Field(min_length =1 , max_length = 1000)\

    @field_validator("message")
    @classmethod
    def validate_message(cls, value:str) -> str:
         

        if not value.strip():
            raise ValueError("Message cannot be empty or whitespace.")
        return value

class chatResponse(BaseModel):
    message: str
    status: str


app = FastAPI() #Create an instance of FastAPI app.

@app.get("/") 

def home():
    return {"message": "hello palm mind"} 

@app.post("/chat", response_model = chatResponse) 


def chat(request: ChatRequest):
    return {
        "message": request.message,
        "status": "success"
    }

app.include_router(
    ingestion_router,
    prefix = "/document",
    tags = ["Document Ingestion"]
)
