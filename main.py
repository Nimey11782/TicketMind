from fastapi import FastAPI
from pydantic import BaseModel

from src.inference import generate_response


app = FastAPI(
    title="TicketMind API",
    description="Fine-tuned customer support assistant",
    version="1.0"
)


class TicketRequest(BaseModel):
    query: str


class TicketResponse(BaseModel):
    category: str
    intent: str
    support_response: str


@app.get("/")
def home():
    return {
        "message": "TicketMind API is running"
    }


@app.post("/predict", response_model=TicketResponse)
def predict(ticket: TicketRequest):

    return generate_response(ticket.query)