from fastapi import FastAPI
from pydantic import BaseModel
from app.rag import query_rag

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask_question(query: Query):
    answer = query_rag(query.question)
    return {"answer": answer}
